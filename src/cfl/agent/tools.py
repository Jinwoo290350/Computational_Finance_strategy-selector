"""Tools ที่ agent เรียกได้ — ทุกตัวคืน JSON string สั้นๆ (ประหยัด context)

แบ่งสองกลุ่ม:
- อ่าน/วิเคราะห์ (ไม่เปลี่ยนอะไร): market_overview, price_action, leaderboard, strategies,
  backtest, position_size, paper_account, read_journal
- เปลี่ยนสถานะ (ผ่าน RiskGuard + ต้องให้คนกดยืนยัน): place_paper_order, close_paper_position
- journal_note เขียนบันทึก (ไม่กระทบเงิน)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from cfl.backtest.metrics import expected_max_sharpe
from cfl.config import PROJECT_ROOT
from cfl.fx import advisor, data, engine, instruments, news, regime, research, robustness, sessions
from cfl.fx import profile as fx_profile
from cfl.fx.instruments import FxConfig, Instrument
from cfl.fx.strategies import STRATEGIES, atr, ema, rsi
from cfl.agent import rules
from cfl.agent.mt5_broker import BrokerError, MT5Broker
from cfl.agent.paper import PaperBroker, Position

OHLC = ["open", "high", "low", "close"]
SIDES = {"buy": 1, "sell": -1}


# ------------------------------------------------------------------ config
@dataclass
class AgentConfig:
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    show_thinking: bool = True
    max_tool_rounds: int = 25
    paper: dict = field(default_factory=lambda: {"start_balance": 10_000,
                                                 "state_file": "data/agent/paper.json"})
    journal_file: str = "data/agent/journal.jsonl"
    risk: dict = field(default_factory=dict)
    critic: dict = field(default_factory=lambda: {"enabled": True, "effort": "low",
                                                  "block_on_reject": False})
    focus: dict = field(default_factory=lambda: {"primary": [], "holdout": []})
    broker: str = "paper"                      # paper | mt5 (demo เท่านั้น)
    mt5: dict = field(default_factory=lambda: {"state_file": "data/agent/mt5_positions.json"})
    bot: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | None = None) -> "AgentConfig":
        p = path or PROJECT_ROOT / "config/agent.yaml"
        raw = yaml.safe_load(Path(p).read_text()) if Path(p).exists() else {}
        return cls(**raw)

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p


def _clean(o: Any) -> Any:
    """ทำให้ JSON-serializable + ปัดทศนิยม"""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) else ("inf" if math.isinf(f) else round(f, 5))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


def dumps(o: Any) -> str:
    return json.dumps(_clean(o), ensure_ascii=False, separators=(",", ":"))


# ------------------------------------------------------------------ market data cache
class Market:
    """โหลดข้อมูลครั้งเดียวต่อ ttl วินาที — load_bars(live) ไปดึง Yahoo ช้า"""

    def __init__(self, cfg: FxConfig, ttl: float = 90.0):
        self.cfg, self.ttl = cfg, ttl
        self._live: dict[str, tuple[float, data.Bars | None]] = {}
        self._hist: dict[str, pd.DataFrame | None] = {}
        self._lb: tuple[float, Any] | None = None

    def now(self) -> pd.Timestamp:
        return pd.Timestamp.now(tz="UTC")

    def inst(self, symbol: str) -> Instrument:
        s = symbol.upper().replace("/", "")
        if s not in self.cfg.instruments:
            raise ToolError(f"ไม่รู้จัก {symbol} — มี {', '.join(self.cfg.instruments)}")
        return self.cfg.instruments[s]

    def live(self, inst: Instrument) -> data.Bars:
        hit = self._live.get(inst.symbol)
        if hit and time.time() - hit[0] < self.ttl and hit[1] is not None:
            return hit[1]
        b = data.load_bars(self.cfg, inst, live=True)
        self._live[inst.symbol] = (time.time(), b)
        if b is None:
            raise ToolError(f"{inst.symbol}: ไม่มีข้อมูล — รัน python -m cfl.scripts.fx_download")
        return b

    def live_prices(self, inst: Instrument) -> pd.DataFrame:
        """OHLC ที่ระดับราคาของแหล่งสด (ใช้กับ paper account)"""
        b = self.live(inst)
        return b.df[OHLC] + b.live_offset

    def hist(self, inst: Instrument) -> pd.DataFrame:
        if inst.symbol not in self._hist:
            self._hist[inst.symbol] = data.load_history(self.cfg, inst.symbol)
        h = self._hist[inst.symbol]
        if h is None or h.empty:
            raise ToolError(f"{inst.symbol}: ไม่มี history ({data.history_source(self.cfg)}) — รัน fx_download/duka_download ก่อน")
        return h

    def quote(self, inst: Instrument) -> tuple[float, float, str]:
        """(mid, spread หน่วยราคา, แหล่ง)"""
        q = data.load_mt5_quotes(self.cfg).get(inst.symbol)
        if q is not None and self.now() - pd.Timestamp(q.ts_utc) < pd.Timedelta(minutes=10):
            return (q.bid + q.ask) / 2, q.ask - q.bid, "mt5"
        b = self.live(inst)
        return float(b.df["close"].iloc[-1] + b.live_offset), inst.spread, b.source

    def leaderboard(self):
        if self._lb is None or time.time() - self._lb[0] > 600:
            self._lb = (time.time(), research.load(self.cfg)[0])
        return self._lb[1]

    def news(self) -> pd.DataFrame:
        return news.load(self.cfg.data_dir / "news_thisweek.json")

    def verdict(self, inst: Instrument) -> advisor.Verdict:
        q = data.load_mt5_quotes(self.cfg).get(inst.symbol)
        return advisor.assess(self.cfg, inst, self.live(inst), self.leaderboard(),
                              self.news(), self.now(), q)


class ToolError(Exception):
    pass


# ------------------------------------------------------------------ risk guard
class RiskGuard:
    def __init__(self, risk: dict):
        self.r = {"max_risk_pct": 1.0, "default_risk_pct": 0.5, "max_open_positions": 3,
                  "max_daily_loss_pct": 3.0, "min_rr": 1.0, "block_on_no_verdict": True,
                  "require_approval": True, "max_usd_direction_risk_pct": 1.0,
                  "allow_same_symbol": False, **(risk or {})}

    def check_order(self, *, side: int, entry: float, sl: float, tp: float | None,
                    risk_pct: float, equity: float, day_pnl: float, n_open: int,
                    verdict_level: str | None, override_reason: str | None,
                    market_open: bool = True, holdout: bool = False, symbol: str = "",
                    open_exposure: list[tuple[str, int, float]] | None = None) -> list[str]:
        """คืนรายการเหตุผลที่ห้าม (ว่าง = ผ่าน); open_exposure = [(symbol, side, risk_pct), ...]"""
        bad = []
        ex = open_exposure or []
        if symbol and not self.r["allow_same_symbol"] and any(s == symbol for s, _, _ in ex):
            bad.append(f"มีไม้ {symbol} เปิดอยู่แล้ว — ไม่ซ้อน/ไม่สวนในคู่เดียวกัน (allow_same_symbol)")
        if symbol and fx_profile.usd_sign(symbol):
            d = fx_profile.usd_sign(symbol) * side
            same = sum(rp for s, sd, rp in ex if fx_profile.usd_sign(s) * sd == d)
            if same > 0 and same + risk_pct > self.r["max_usd_direction_risk_pct"] + 1e-9:
                word = "long" if d > 0 else "short"
                bad.append(f"เดิมพัน {word} USD รวม {same + risk_pct:.2f}% (เปิดอยู่ {same:.2f}% + ไม้นี้ {risk_pct:.2f}%) "
                           f"เกินเพดาน {self.r['max_usd_direction_risk_pct']}% — ไม้ USD ทิศเดียวกันคือความเสี่ยงก้อนเดียว")
        if holdout:
            bad.append("คู่นี้เป็น holdout (เก็บไว้ทดสอบไอเดียอย่างเดียว) — ไม่เทรด เพื่อให้ผลทดสอบยังสะอาด")
        if not market_open:
            bad.append("ตลาด FX ปิดอยู่ (ศุกร์ 17:00 – อาทิตย์ 17:00 NY) — ส่ง order ไม่ได้ ฝืนไม่ได้")
        if (entry - sl) * side <= 0:
            bad.append("SL ต้องอยู่ฝั่งขาดทุนของราคาเข้า (buy: SL < entry, sell: SL > entry)")
        if tp is not None:
            if (tp - entry) * side <= 0:
                bad.append("TP ต้องอยู่ฝั่งกำไร")
            elif abs(entry - sl) > 0 and abs(tp - entry) / abs(entry - sl) < self.r["min_rr"] - 1e-9:
                bad.append(f"RR {abs(tp - entry) / abs(entry - sl):.2f} ต่ำกว่าขั้นต่ำ {self.r['min_rr']}")
        if risk_pct > self.r["max_risk_pct"] + 1e-9:
            bad.append(f"เสี่ยง {risk_pct:.2f}% เกินเพดาน {self.r['max_risk_pct']}% ต่อไม้")
        if n_open >= self.r["max_open_positions"]:
            bad.append(f"เปิดอยู่แล้ว {n_open} ไม้ (เพดาน {self.r['max_open_positions']})")
        if equity > 0 and -day_pnl / equity * 100 >= self.r["max_daily_loss_pct"]:
            bad.append(f"ขาดทุนวันนี้ {day_pnl:,.2f} USD ถึงเพดาน {self.r['max_daily_loss_pct']}% แล้ว — พักวันนี้")
        if verdict_level == advisor.NO and self.r["block_on_no_verdict"] and not override_reason:
            bad.append("advisor ตัดสิน 'ไม่เล่น' — ถ้าจะฝืนต้องใส่ override_reason ให้คนอนุมัติ")
        return bad


# ------------------------------------------------------------------ tool schemas
def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or [],
            "additionalProperties": False}


SYMBOL = {"type": "string", "description": "เช่น XAUUSD, EURUSD, GBPUSD, USDJPY, AUDUSD"}

TOOL_SPECS: list[dict] = [
    {"name": "market_overview",
     "description": "ภาพรวมตอนนี้: เวลา/session ที่เปิด, และต่อคู่: ราคา, คำตัดสินของ advisor "
                    "(GO/CAUTION/NO + เหตุผลทุกข้อ: session, ข่าว, ความผันผวน, spread), "
                    "กลยุทธ์ที่ได้ผลช่วงนี้พร้อม setup ปัจจุบัน (entry/SL/TP). เรียกตัวนี้ก่อนพูดถึงตลาดเสมอ",
     "input_schema": _obj({"symbols": {"type": "array", "items": SYMBOL,
                                       "description": "ไม่ใส่ = ทุกคู่"}})},
    {"name": "price_action",
     "description": "แท่งเทียนล่าสุดของคู่หนึ่ง + indicator (EMA20/50/200, RSI14, ATR14) + "
                    "high/low สำคัญ ใช้อ่านโครงสร้างราคาก่อนเสนอจุดเข้า",
     "input_schema": _obj({"symbol": SYMBOL,
                           "timeframe": {"type": "string", "enum": ["15m", "1h", "4h", "1d"]},
                           "bars": {"type": "integer", "description": "จำนวนแท่งที่แสดง 5–60 (default 24)"}},
                          ["symbol"])},
    {"name": "leaderboard",
     "description": "ผล walk-forward ของกลยุทธ์ในคลัง (OOS expectancy R, t-stat, ช่วงล่าสุด, "
                    "session ที่ดีสุด, ผ่านเกณฑ์สถิติหรือไม่)",
     "input_schema": _obj({"symbol": SYMBOL})},
    {"name": "strategies",
     "description": "รายชื่อกลยุทธ์ในคลัง + param grid และคู่มือภาษากฎ (ฟีเจอร์/ฟังก์ชัน) "
                    "สำหรับ backtest ไอเดียใหม่ของผู้ใช้",
     "input_schema": _obj({})},
    {"name": "backtest",
     "description": "Backtest บน M15 history (Massive ~2 ปี) ด้วย engine เดียวกับ research "
                    "(เข้า open แท่งถัดไป, SL ก่อน TP, หัก spread). ส่ง strategy (key ในคลัง + params) "
                    "หรือ rule (ไอเดียใหม่ในภาษากฎ) อย่างใดอย่างหนึ่ง. ผลมีแยกครึ่งแรก/ครึ่งหลัง + ช่วงล่าสุด "
                    "+ ตามชั่วโมง เพื่อดูว่าคงเส้นคงวาไหม, บอกเกณฑ์ t ที่ต้องผ่านตามจำนวนไอเดียที่ลองไปแล้ว "
                    "และ kill_tests (เข้าช้า 1–2 แท่ง, ต้นทุน×2, ตัดไม้กำไรสูงสุด 5%, sign-flip, ครึ่ง/ช่วงเวลา, "
                    "ชั่วโมงเดียวกินกำไร, exit grid) + correlation รายวันกับกฎที่บอทใช้อยู่",
     "input_schema": _obj({
         "symbol": SYMBOL,
         "strategy": {"type": "string", "description": "key จาก tool strategies"},
         "params": {"type": "object", "description": "param ของกลยุทธ์ในคลัง (ไม่ใส่ = ค่าแรกของ grid)"},
         "rule": {"type": "object", "description": (
             "ไอเดียใหม่: {long: expr, short: expr, sl_atr: 1.5, tp_r: 2.0, max_bars: 48, "
             "edge: true, one_per_day: false, exit_on_reverse: false} — expr เช่น "
             "'crossover(ema20, ema50) and rsi > 50 and hour_ldn >= 8'")},
         "holdout_check": {"type": "boolean", "description": (
             "true = ทดสอบกฎที่ลองบนคู่หลักแล้ว กับคู่ holdout (ใช้ครั้งเดียวต่อไอเดีย ห้ามใช้หาไอเดีย)")},
         "hypothesis": {"type": "string", "description": (
             "บังคับเมื่อใช้ rule: ทำไมไอเดียนี้ควรได้เปรียบ (ใครผิดพลาด/พฤติกรรมตลาดแบบไหน) 1–2 ประโยค")},
         "days": {"type": "integer", "description": "ย้อนหลังกี่วัน (default ทั้งหมด)"},
     }, ["symbol"])},
    {"name": "position_size",
     "description": "คำนวณ lot จากความเสี่ยง % ของ equity บัญชี paper (หรือ balance ที่ระบุ) และระยะ SL",
     "input_schema": _obj({"symbol": SYMBOL,
                           "entry": {"type": "number", "description": "ไม่ใส่ = ราคาปัจจุบัน"},
                           "sl": {"type": "number"},
                           "risk_pct": {"type": "number"},
                           "balance": {"type": "number"}}, ["symbol", "sl"])},
    {"name": "paper_account",
     "description": "สถานะบัญชี paper: balance, equity, ไม้ที่เปิด (กำไร/ขาดทุน USD และ R), "
                    "ไม้ที่ปิดวันนี้, ขาดทุนวันนี้เทียบเพดาน. อัปเดต SL/TP ที่โดนแล้วให้อัตโนมัติ",
     "input_schema": _obj({})},
    {"name": "place_paper_order",
     "description": "ส่ง market order เข้าบัญชี paper (ไม่ใช่เงินจริง). ระบบจะตรวจ RiskGuard "
                    "(เพดานเสี่ยง/จำนวนไม้/ขาดทุนวัน/RR/คำตัดสิน advisor) → critic อิสระ (risk manager อีกตัว "
                    "ที่ไม่เห็นแชท) ตรวจแผน → ผู้ใช้กดยืนยันใน terminal → เปิดไม้. ถ้าถูกปฏิเสธจะได้เหตุผลกลับมา. "
                    "ใส่ lots หรือ risk_pct (แนะนำ risk_pct)",
     "input_schema": _obj({
         "symbol": SYMBOL, "side": {"type": "string", "enum": ["buy", "sell"]},
         "sl": {"type": "number", "description": "ราคา stop loss (บังคับ)"},
         "tp": {"type": "number", "description": "ราคา take profit"},
         "risk_pct": {"type": "number"}, "lots": {"type": "number"},
         "reason": {"type": "string", "description": "เหตุผลสั้นๆ ที่เข้า (เก็บลง journal)"},
         "bull_case": {"type": "string", "description": "เหตุผลฝั่งที่เข้า: edge มาจากไหน (กลยุทธ์/กฎที่ backtest แล้ว/โครงสร้างราคา)"},
         "bear_case": {"type": "string", "description": "เหตุผลที่แข็งแรงที่สุดที่ไม้นี้จะผิด — เขียนให้จริงจัง"},
         "invalidation": {"type": "string", "description": "เหตุการณ์/ระดับราคาที่แปลว่าไอเดียผิด (ควรตรงกับ SL)"},
         "strategy": {"type": "string", "description": "key กลยุทธ์ในคลัง หรือ 'rule' หรือ 'discretionary'"},
         "override_reason": {"type": "string",
                             "description": "ใส่เฉพาะเมื่อผู้ใช้สั่งชัดเจนให้ฝืนคำตัดสิน NO ของ advisor"},
     }, ["symbol", "side", "sl", "reason", "bull_case", "bear_case", "invalidation"])},
    {"name": "close_paper_position",
     "description": "ปิดไม้ในบัญชี paper ที่ราคาตลาด (ต้องให้ผู้ใช้ยืนยัน)",
     "input_schema": _obj({"position_id": {"type": "string"},
                           "reason": {"type": "string"}}, ["position_id", "reason"])},
    {"name": "journal_note",
     "description": "บันทึกลง journal ถาวร (ข้าม session). tags: 'lesson' = บทเรียน, "
                    "'rule' = กฎส่วนตัวที่ผู้ใช้ยืนยันแล้ว (อ่านทุกครั้งที่เริ่ม), 'idea' = ไอเดียรอทดสอบ. "
                    "ใส่ trade_id เมื่อเป็นการทบทวนไม้ที่ปิดแล้ว (จะถูกนับว่าทบทวนแล้ว)",
     "input_schema": _obj({"text": {"type": "string"},
                           "tags": {"type": "array", "items": {"type": "string"}},
                           "trade_id": {"type": "string"}}, ["text"])},
    {"name": "trade_reviews",
     "description": "ไม้ที่ปิดแล้ว: แผนตอนเข้า (bull/bear/invalidation/critic/advisor) เทียบผลจริง + scorecard "
                    "(R เฉลี่ย, t, เทียบ baseline สุ่มทิศที่เสียแค่ spread) — ใช้ทบทวนแล้วเขียนบทเรียน",
     "input_schema": _obj({"only_unreviewed": {"type": "boolean"},
                           "n": {"type": "integer"}})},
    {"name": "read_journal",
     "description": "อ่าน journal ล่าสุด (บันทึก, order, ผลไม้ที่ปิด) — เรียกตอนเริ่มคุยเพื่อรู้บริบทเดิม",
     "input_schema": _obj({"n": {"type": "integer", "description": "กี่รายการล่าสุด (default 20)"},
                           "tag": {"type": "string"}})},
    {"name": "regime_now",
     "description": "regime รายวันตอนนี้ของคู่หนึ่ง (trend_up/trend_down/range × vol low/normal/high, "
                    "จากแท่งวันที่ปิดแล้วเท่านั้น) + ผล OOS walk-forward ของแต่ละกลยุทธ์ใน regime เดียวกันในอดีต "
                    "พร้อมเกณฑ์ t ที่ต้องผ่าน (การแบ่งย่อยตาม regime = ทดสอบเพิ่มอีกหลายร้อยช่อง)",
     "input_schema": _obj({"symbol": SYMBOL}, ["symbol"])},
    {"name": "instrument_profile",
     "description": "โปรไฟล์ของคู่จากข้อมูลจริง 1 ปี: range/spread/ต้นทุนรายชั่วโมง (เวลาไทย) → ชั่วโมงที่ถูก/แพง, "
                    "range ตามวัน, ADR, ATR M15, correlation H1 กับคู่อื่น, exposure ต่อ USD, บทบาทใน focus",
     "input_schema": _obj({"symbol": SYMBOL}, ["symbol"])},
]

MUTATING = {"place_paper_order", "close_paper_position"}


# ------------------------------------------------------------------ validation (กัน input เพี้ยนจาก eager streaming)
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
          "array": list, "object": dict}


def validate(schema: dict, value: Any, path: str = "input") -> list[str]:
    errs = []
    t = schema.get("type")
    if t:
        ok = isinstance(value, _TYPES[t]) and not (t in ("integer", "number") and isinstance(value, bool))
        if t == "integer" and isinstance(value, float) and value.is_integer():
            ok = True
        if not ok:
            return [f"{path}: ต้องเป็น {t}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: ต้องเป็นหนึ่งใน {schema['enum']}")
    if t == "object" and "properties" in schema:
        for k in schema.get("required", []):
            if k not in value:
                errs.append(f"{path}.{k}: จำเป็น")
        for k, v in value.items():
            sub = schema["properties"].get(k)
            if sub is None:
                if schema.get("additionalProperties") is False:
                    errs.append(f"{path}.{k}: ไม่รู้จัก field นี้")
                continue
            errs += validate(sub, v, f"{path}.{k}")
    if t == "array" and "items" in schema:
        for i, v in enumerate(value):
            errs += validate(schema["items"], v, f"{path}[{i}]")
    return errs


# ------------------------------------------------------------------ toolbox
ApproveFn = Callable[[str, dict], bool]


class Toolbox:
    def __init__(self, acfg: AgentConfig, fx: FxConfig | None = None,
                 market: Market | None = None, approve: ApproveFn | None = None,
                 critic: Callable[[dict, dict], dict] | None = None):
        self.acfg = acfg
        self.fx = fx or instruments.load()
        self.m = market or Market(self.fx)
        self.guard = RiskGuard(acfg.risk)
        if acfg.broker == "mt5":
            self.broker = MT5Broker(self.fx.mt5_files_dir, acfg.path(acfg.mt5["state_file"]))
        else:
            self.broker = PaperBroker(acfg.path(acfg.paper["state_file"]),
                                      acfg.paper.get("start_balance", 10_000))
        self.journal_path = acfg.path(acfg.journal_file)
        self.approve = approve or (lambda *_: False)
        self.critic = critic if acfg.critic.get("enabled", True) else None
        self.n_backtests = 0            # จำนวนไอเดียที่ลองใน session
        self._regime_perf: pd.DataFrame | None = None
        self.specs = {s["name"]: s for s in TOOL_SPECS}

    def api_tools(self, eager: bool = True) -> list[dict]:
        out = []
        for s in TOOL_SPECS:
            d = dict(s)
            if eager:
                d["eager_input_streaming"] = True
            out.append(d)
        return out

    # ------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict) -> tuple[str, bool]:
        """คืน (ผล JSON, is_error)"""
        spec = self.specs.get(name)
        if spec is None:
            return dumps({"error": f"ไม่มี tool {name}"}), True
        errs = validate(spec["input_schema"], args)
        if errs:
            return dumps({"error": "input ไม่ถูกต้อง", "details": errs}), True
        try:
            return dumps(getattr(self, f"t_{name}")(**args)), False
        except (ToolError, rules.RuleError, BrokerError) as e:
            return dumps({"error": str(e)}), True
        except Exception as e:  # noqa: BLE001 — ส่งกลับให้ agent แก้เอง ไม่ให้ REPL ตาย
            return dumps({"error": f"{type(e).__name__}: {e}"}), True

    # ------------------------------------------------------------ journal
    def log(self, kind: str, **kw) -> None:
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": self.m.now().isoformat(timespec="seconds"), "kind": kind, **_clean(kw)}
        with self.journal_path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def journal(self) -> list[dict]:
        if not self.journal_path.exists():
            return []
        return [json.loads(x) for x in self.journal_path.read_text().splitlines() if x.strip()]

    def t_journal_note(self, text: str, tags: list[str] | None = None,
                       trade_id: str | None = None) -> dict:
        if trade_id:
            pos = self.broker.get(trade_id)
            if pos is None:
                raise ToolError(f"ไม่พบไม้ {trade_id}")
            pos.reviewed = True
            self.broker.save()
        self.log("note", text=text, tags=tags or [], trade_id=trade_id)
        return {"saved": True, **({"reviewed": trade_id} if trade_id else {})}

    def t_read_journal(self, n: int = 20, tag: str | None = None) -> dict:
        rows = self.journal()
        if not rows:
            return {"entries": [], "note": "journal ยังว่าง"}
        if tag:
            rows = [r for r in rows if tag in r.get("tags", []) or r.get("kind") == tag]
        return {"entries": rows[-max(1, min(n, 100)):]}

    # ------------------------------------------------------------ market
    def role(self, symbol: str) -> str:
        f = self.acfg.focus or {}
        if symbol in (f.get("holdout") or []):
            return "holdout"
        if symbol in (f.get("primary") or []):
            return "primary"
        return "secondary"

    def t_market_overview(self, symbols: list[str] | None = None) -> dict:
        now = self.m.now()
        tz = self.fx.display_tz
        ph, desc = sessions.phase(now)
        out = {"now_local": now.tz_convert(tz).strftime("%a %Y-%m-%d %H:%M ") + tz,
               "ny_time": now.tz_convert("America/New_York").strftime("%a %H:%M"),
               "phase": ph, "phase_desc": desc,
               "sessions_open": [s.label for s in sessions.active_sessions(now)],
               "upcoming": [f"{t:%H:%M} {lb}" for t, lb in sessions.upcoming(now, tz, hours=12)[:5]],
               "symbols": []}
        risk = self.guard.r["default_risk_pct"]
        eq = self._equity()
        default = [s for s in self.fx.instruments if self.role(s) != "holdout"]
        default.sort(key=lambda s: self.role(s) != "primary")
        for s in symbols or default:
            inst = self.m.inst(s)
            try:
                v = self.m.verdict(inst)
            except ToolError as e:
                out["symbols"].append({"symbol": inst.symbol, "error": str(e)})
                continue
            d = inst.digits()
            strat = []
            for st in v.strategies[:3]:
                row = {"strategy": st.key, "label": st.label, "params": st.params,
                       "oos_exp_r": st.oos.get("exp_r"), "oos_n": st.oos.get("n"),
                       "oos_t": st.oos.get("t_stat"), "recent_exp_r": st.recent.get("exp_r"),
                       "best_session": st.best_session}
                if st.state:
                    x = st.state
                    row["setup"] = {"status": x["status"], "side": "buy" if x["side"] > 0 else "sell",
                                    "entry": round(x["entry"], d), "sl": round(x["sl"], d),
                                    "tp": round(x["tp"], d),
                                    "lots_at_default_risk": round(advisor.lot_for_risk(
                                        inst, v.price, x["sl_dist"], eq, risk), 2)}
                strat.append(row)
            news_next = []
            if v.news_next is not None and len(v.news_next):
                news_next = [f"{r.time.tz_convert(tz):%a %H:%M} {r.currency} {r.title}"
                             for r in v.news_next.head(3).itertuples()]
            out["symbols"].append({
                "symbol": inst.symbol, "name": inst.name, "price": round(v.price, d),
                "data_source": v.source, "verdict": v.level, "verdict_th": v.label,
                "reasons": [f"[{lvl}] {t}" for lvl, t in v.reasons],
                "spread_pips": v.spread_pips,
                "atr_h1_pips": v.vol.get("atr_h1_pips"), "atr_percentile": v.vol.get("atr_pct"),
                "today_range_pips": v.vol.get("today_range_pips"), "adr20_pips": v.vol.get("adr20_pips"),
                "strategies_now": strat, "next_high_impact_news": news_next,
                "focus_role": self.role(inst.symbol)})
        return out

    def t_price_action(self, symbol: str, timeframe: str = "15m", bars: int = 24) -> dict:
        inst = self.m.inst(symbol)
        df = self.m.live_prices(inst)
        rule = {"15m": None, "1h": "1h", "4h": "4h", "1d": "1D"}[timeframe]
        if rule:
            # วัน FX เริ่ม 17:00 NY — resample ตามนั้นสำหรับ 1d/4h
            off = pd.Timedelta(hours=7) if timeframe in ("1d", "4h") else pd.Timedelta(0)
            ny = df.tz_convert("America/New_York")
            ny.index = ny.index + off
            df = ny.resample(rule).agg({"open": "first", "high": "max", "low": "min",
                                        "close": "last"}).dropna()
            df.index = (df.index - off).tz_convert("UTC")
        c = df["close"]
        ind = pd.DataFrame({"ema20": ema(c, 20), "ema50": ema(c, 50), "ema200": ema(c, 200),
                            "rsi": rsi(c, 14), "atr": atr(df, 14)})
        n = max(5, min(int(bars), 60))
        d = inst.digits()
        tz = self.fx.display_tz
        tail = df.tail(n).join(ind)
        rows = [[f"{t.tz_convert(tz):%m-%d %H:%M}", *[round(r[k], d) for k in OHLC],
                 round(r["rsi"], 1) if pd.notna(r["rsi"]) else None]
                for t, r in tail.iterrows()]
        last = ind.iloc[-1]
        px = float(c.iloc[-1])
        look = df.tail(100)
        trend = ("up" if last["ema50"] > last["ema200"] and px > last["ema50"] else
                 "down" if last["ema50"] < last["ema200"] and px < last["ema50"] else "mixed")
        return {"symbol": inst.symbol, "timeframe": timeframe, "tz": tz,
                "columns": ["time", "open", "high", "low", "close", "rsi"], "bars": rows,
                "last": {"close": round(px, d), "ema20": round(last["ema20"], d),
                         "ema50": round(last["ema50"], d), "ema200": round(last["ema200"], d),
                         "rsi": round(last["rsi"], 1), "atr_pips": round(last["atr"] / inst.pip, 1),
                         "trend_ema": trend},
                "swing_100bars": {"high": round(look["high"].max(), d), "low": round(look["low"].min(), d)},
                "pip": inst.pip}

    def t_leaderboard(self, symbol: str | None = None) -> dict:
        lb = self.m.leaderboard()
        if lb is None:
            return {"error": "ยังไม่ได้รัน research — python -m cfl.scripts.fx_research"}
        if symbol:
            lb = lb[lb["symbol"] == self.m.inst(symbol).symbol]
        cols = ["symbol", "strategy", "oos_n", "oos_exp_r", "oos_t_stat", "oos_pf", "oos_win_rate",
                "recent_n", "recent_exp_r", "best_session", "live_params", "edge_ok", "t_null_max"]
        return {"rows": lb[cols].to_dict("records"),
                "note": "exp_r = R เฉลี่ยต่อไม้หลังหัก spread; edge_ok = ผ่าน t > t_null_max (multiple testing)"}

    def t_strategies(self) -> dict:
        return {"library": [{"key": s.key, "label": s.label, "style": s.style,
                             "how_to": s.how_to, "param_grid": s.param_grid,
                             "session": s.sessions_hint}
                            for s in STRATEGIES.values()],
                "rule_language": {"features": rules.FEATURE_DOC, "functions": rules.FUNC_DOC,
                                  "operators": "and, or, not, < <= > >= == !=, + - * /",
                                  "fields": {"long/short": "expr (อย่างน้อยหนึ่ง)",
                                             "sl_atr": "SL = ATR(14) × ค่านี้ (default 1.5)",
                                             "tp_r": "TP = R เท่าของ SL (default 2)",
                                             "max_bars": "ถือสูงสุดกี่แท่ง M15 (default 48 = 12 ชม.)",
                                             "edge": "เข้าเฉพาะแท่งแรกที่เงื่อนไขเพิ่งเป็นจริง (default true)",
                                             "one_per_day": "วันละไม้เดียว", "exit_on_reverse": "สัญญาณกลับฝั่ง = ปิด"}}}

    # ------------------------------------------------------------ backtest
    def t_backtest(self, symbol: str, strategy: str | None = None, params: dict | None = None,
                   rule: dict | None = None, days: int | None = None,
                   hypothesis: str | None = None, holdout_check: bool = False) -> dict:
        inst = self.m.inst(symbol)
        if bool(strategy) == bool(rule):
            raise ToolError("ใส่ strategy หรือ rule อย่างใดอย่างหนึ่ง")
        discipline = {}
        holdout_info = None
        if rule and self.role(inst.symbol) == "holdout":
            if not holdout_check:
                raise ToolError(f"{inst.symbol} เป็น holdout — ห้ามใช้หาไอเดีย; ทดสอบบนคู่หลักก่อน "
                                "แล้วค่อยเรียกซ้ำด้วย holdout_check=true เพื่อยืนยัน")
            tested = [r for r in self.journal() if r.get("kind") == "backtest"
                      and isinstance(r.get("tested"), dict) and self.role(r.get("symbol", "")) != "holdout"]
            if not any(rules.similarity(rule, r["tested"]) >= 0.95 for r in tested):
                raise ToolError("กฎนี้ยังไม่เคยทดสอบบนคู่หลัก/รอง — holdout ใช้ยืนยันไอเดียที่ทดสอบแล้วเท่านั้น")
            prev = [r for r in self.journal() if r.get("kind") == "holdout_check"
                    and r.get("symbol") == inst.symbol and isinstance(r.get("rule"), dict)
                    and rules.similarity(rule, r["rule"]) >= 0.7]
            holdout_info = {"previous_checks_of_similar_rules": len(prev)}
            if prev:
                holdout_info["warning"] = ("เคยเอาไอเดียคล้ายๆ นี้มาเช็ก holdout แล้ว — ยิ่งเช็กซ้ำ holdout ยิ่งไม่สะอาด "
                                           "(เท่ากับใช้มันจูนไอเดีย)")
        if rule:
            if not (hypothesis and len(hypothesis.strip()) >= 10):
                raise ToolError("rule ต้องมี hypothesis: ทำไมไอเดียนี้ควรได้เปรียบ — ไอเดียที่ไม่มีเหตุผลรองรับมักเป็นแค่ noise")
            cx = rules.complexity(rule)
            if cx > rules.MAX_COMPLEXITY:
                raise ToolError(f"กฎซับซ้อนเกินไป ({cx} > {rules.MAX_COMPLEXITY} nodes) — "
                                "เงื่อนไขเยอะ = fit อดีตได้ง่าย ลองตัดเหลือแก่นของไอเดีย")
            prev = [r["tested"] for r in self.journal()
                    if r.get("kind") == "backtest" and isinstance(r.get("tested"), dict)
                    and r.get("symbol") == inst.symbol]
            sims = sorted(((rules.similarity(rule, q), q) for q in prev), key=lambda x: -x[0])
            discipline = {"complexity": cx, "max_complexity": rules.MAX_COMPLEXITY,
                          "similar_tested_before": len([x for x in sims if x[0] >= 0.7])}
            if sims and sims[0][0] >= 0.7:
                discipline["nearest_previous"] = {"similarity": round(sims[0][0], 2), "rule": sims[0][1]}
                discipline["warning"] = ("เป็นการจูนไอเดียเดิม — ผลที่ดีขึ้นจากการจูนมักไม่อยู่รอด out-of-sample; "
                                         "ถ้าจะใช้ ต้องผ่านเกณฑ์ t ที่นับรวมทุกเวอร์ชันแล้ว")
        df = self.m.hist(inst)
        if days:
            df = df[df.index >= df.index.max() - pd.Timedelta(days=int(days))]
        if len(df) < 500:
            raise ToolError("ข้อมูลน้อยเกินไป (<500 แท่ง)")
        if strategy:
            if strategy not in STRATEGIES:
                raise ToolError(f"ไม่มีกลยุทธ์ {strategy} — มี {', '.join(STRATEGIES)}")
            st = STRATEGIES[strategy]
            p = {**st.grid[0], **(params or {})}
            unknown = set(p) - set(st.grid[0])
            if unknown:
                raise ToolError(f"param ไม่รู้จัก {sorted(unknown)} — ใช้ได้ {list(st.grid[0])}")
            setup, label = st.setup(df, **p), f"{st.label} {p}"
        else:
            r = rules.Rule.from_dict(rule)
            setup, label = rules.build_setup(df, r), "rule"
        self.n_backtests += 1
        trades, pos = engine.run(df, setup, inst.spread)

        def st_(t):
            s = engine.stats(t)
            return {k: s[k] for k in ("n", "win_rate", "pf", "exp_r", "total_r", "t_stat",
                                      "max_dd_r", "per_week")}

        mid = df.index[len(df) // 2]
        recent = df.index.max() - pd.Timedelta(days=120)
        res = {"symbol": inst.symbol, "tested": label,
               "period": f"{df.index.min():%Y-%m-%d} → {df.index.max():%Y-%m-%d}",
               "all": st_(trades),
               "first_half": st_(trades[trades["entry_time"] < mid]),
               "second_half": st_(trades[trades["entry_time"] >= mid]),
               "last_120d": st_(trades[trades["entry_time"] >= recent])}
        if len(trades):
            h = trades["entry_time"].dt.tz_convert(self.fx.display_tz).dt.hour
            g = trades.groupby(h)["r"].agg(["mean", "count"])
            res["by_entry_hour_local"] = {int(k): [round(v["mean"], 2), int(v["count"])]
                                          for k, v in g.iterrows() if v["count"] >= 5}
            res["exit_reasons"] = trades["reason"].value_counts().to_dict()
            res["last_trades"] = [
                {"entry_time": f"{r.entry_time.tz_convert(self.fx.display_tz):%Y-%m-%d %H:%M}",
                 "side": "buy" if r.side > 0 else "sell", "r": round(r.r, 2), "reason": r.reason}
                for r in trades.tail(5).itertuples()]
        kt = robustness.kill_tests(df, setup, inst.spread, trades)
        res["kill_tests"] = {
            "survives": kt["survives"], "passed": f"{kt['passed']}/{kt['total']}", "failed": kt.get("failed"),
            "t_day": kt.get("t_day"), "note": kt.get("note"),
            "tests": {t["test"]: [t["value"], t["ok"], t["need"], t.get("note", "")] for t in kt["tests"]}}
        corr = self._corr_with_bot(df, trades, inst)
        if corr:
            res["daily_corr_with_bot_strategies"] = corr
        if pos:
            res["state_at_end_of_history"] = {"status": pos["status"],
                                              "side": "buy" if pos["side"] > 0 else "sell"}
        # การยืนยันบน holdout ไม่ใช่ไอเดียใหม่ — ไม่นับเข้าเกณฑ์ multiple testing
        total = sum(1 for r in self.journal() if r.get("kind") == "backtest"
                    and self.role(r.get("symbol", "")) != "holdout") + (holdout_info is None)
        t_need = max(2.0, expected_max_sharpe(1.0, max(total, 2)))
        res["discipline"] = discipline or None
        if holdout_info is not None:
            res["holdout"] = holdout_info
            self.log("holdout_check", symbol=inst.symbol, rule=rule, n=res["all"]["n"],
                     exp_r=res["all"]["exp_r"], t=res["all"]["t_stat"])
        res["honesty"] = {
            "ideas_tested_this_session": self.n_backtests,
            "ideas_tested_all_time": total,
            "t_stat_needed": round(float(t_need), 2),
            "passes": bool(res["all"]["n"] >= 50 and pd.notna(res["all"]["t_stat"])
                           and res["all"]["t_stat"] > t_need),
            "survives_kill_tests": kt["survives"],
            "note": "ยิ่งลองหลายไอเดีย ยิ่งต้องการ t สูงขึ้น (กันเจอโชคดีจาก data mining); "
                    "ผลเป็น in-sample ของ rule นี้ — ต้องผ่านทั้งเกณฑ์ t และ kill_tests (เข้าช้า/ต้นทุน×2/"
                    "ตัดไม้ฟลุก/สุ่มเครื่องหมาย/กระจุกตัว/exit รอบๆ) ถึงจะนับว่าน่าเชื่อ; "
                    "correlation กับกลยุทธ์ที่บอทใช้อยู่ > 0.4 = ไอเดียซ้ำ ไม่ได้กระจายความเสี่ยง"}
        self.log("backtest", symbol=inst.symbol, tested=label if strategy else rule,
                 hypothesis=hypothesis, n=res["all"]["n"], exp_r=res["all"]["exp_r"],
                 t=res["all"]["t_stat"])
        return res

    def _corr_with_bot(self, df: pd.DataFrame, trades: pd.DataFrame, inst: Instrument) -> dict:
        """correlation ผลรายวันกับกฎที่บอทเทรดอยู่ (config bot.strategies ที่เป็นภาษากฎ)"""
        out = {}
        for it in (self.acfg.bot or {}).get("strategies") or []:
            if not (isinstance(it, dict) and "rule" in it):
                continue
            try:
                other, _ = engine.run(df, rules.build_setup(df, rules.Rule.from_dict(it["rule"])), inst.spread)
            except rules.RuleError:
                continue
            c = robustness.daily_corr(trades, other)
            if pd.notna(c):
                out[it["name"]] = round(c, 2)
        return out

    # ------------------------------------------------------------ sizing / account
    def _quote(self, inst: Instrument) -> tuple[float, float, str]:
        if hasattr(self.broker, "quote"):
            mid, spr = self.broker.quote(inst)
            return mid, spr, "mt5-ea"
        return self.m.quote(inst)

    def _risk_per_lot(self, inst: Instrument, entry: float, dist: float) -> float:
        if hasattr(self.broker, "risk_per_lot"):
            return self.broker.risk_per_lot(inst, entry, dist)
        return dist / inst.pip * advisor.pip_value_usd(inst, entry)

    def _equity(self) -> float:
        if hasattr(self.broker, "equity"):
            return self.broker.equity()
        eq = self.broker.balance
        for p in self.broker.open_positions():
            try:
                inst = self.m.inst(p.symbol)
                mid, _, _ = self.m.quote(inst)
                eq += p.pnl_at(inst, mid)
            except ToolError:
                pass
        return eq

    def _exposure(self, eq: float) -> list[tuple[str, int, float]]:
        out = []
        for q in self.broker.open_positions():
            try:
                out.append((q.symbol, q.side, q.risk_usd(self.m.inst(q.symbol)) / eq * 100 if eq > 0 else 0.0))
            except ToolError:
                pass
        return out

    def _day_start(self) -> pd.Timestamp:
        """วันเทรดเริ่ม 17:00 NY"""
        ny = self.m.now().tz_convert("America/New_York")
        start = ny.normalize() + pd.Timedelta(hours=17)
        if ny < start:
            start -= pd.Timedelta(days=1)
        return start.tz_convert("UTC")

    def _mark_all(self) -> list[Position]:
        closed = []
        if hasattr(self.broker, "sync"):
            batch = self.broker.sync()
        else:
            batch = []
            for sym in {p.symbol for p in self.broker.open_positions()}:
                inst = self.m.inst(sym)
                batch += self.broker.mark(inst, self.m.live_prices(inst))
        for p in batch:
            closed.append(p)
            self.log("closed", id=p.id, symbol=p.symbol, by=p.close_reason,
                     pnl_usd=p.pnl_usd, r=p.r_at(p.exit))
        return closed

    def _day_pnl(self) -> float:
        realized = sum(p.pnl_usd for p in self.broker.closed_since(self._day_start()))
        return realized + (self._equity() - self.broker.balance)

    def t_position_size(self, symbol: str, sl: float, entry: float | None = None,
                        risk_pct: float | None = None, balance: float | None = None) -> dict:
        inst = self.m.inst(symbol)
        if entry is None:
            entry = self._quote(inst)[0]
        risk_pct = risk_pct if risk_pct is not None else self.guard.r["default_risk_pct"]
        bal = balance if balance is not None else self._equity()
        dist = abs(entry - sl)
        if dist <= 0:
            raise ToolError("SL เท่ากับ entry")
        lots = bal * risk_pct / 100 / self._risk_per_lot(inst, entry, dist)
        if hasattr(self.broker, "normalize_lots"):
            lots = self.broker.normalize_lots(inst, lots)
        return {"symbol": inst.symbol, "entry": entry, "sl": sl, "sl_pips": round(dist / inst.pip, 1),
                "risk_pct": risk_pct, "balance": round(bal, 2),
                "risk_usd": round(bal * risk_pct / 100, 2), "lots": round(lots, 2),
                "pip_value_per_lot_usd": round(advisor.pip_value_usd(inst, entry), 3),
                "over_limit": risk_pct > self.guard.r["max_risk_pct"]}

    def t_paper_account(self) -> dict:
        just_closed = self._mark_all()
        rows = []
        for p in self.broker.open_positions():
            inst = self.m.inst(p.symbol)
            mid, spr, _ = self._quote(inst)
            exit_px = mid - p.side * spr / 2
            prof = self.broker.open_profit(p) if hasattr(self.broker, "open_profit") else None
            rows.append({"id": p.id, "symbol": p.symbol, "side": "buy" if p.side > 0 else "sell",
                         "lots": p.lots, "entry": p.entry, "sl": p.sl, "tp": p.tp, "now": round(exit_px, inst.digits()),
                         "pnl_usd": round(prof if prof is not None else p.pnl_at(inst, exit_px), 2),
                         "r_now": round(p.r_at(exit_px), 2),
                         "risk_usd": round(p.risk_usd(inst), 2), "opened": p.open_time[:16],
                         "reason": p.reason})
        eq = self._equity()
        today = self.broker.closed_since(self._day_start())
        day = self._day_pnl()
        allc = [p for p in self.broker.positions if not p.is_open]
        return {"balance": self.broker.balance, "equity": round(eq, 2),
                "start_balance": self.broker.start_balance, "open": rows,
                "just_closed_by_sl_tp": [{"id": p.id, "symbol": p.symbol, "by": p.close_reason,
                                          "pnl_usd": p.pnl_usd} for p in just_closed],
                "closed_today": [{"id": p.id, "symbol": p.symbol, "pnl_usd": p.pnl_usd,
                                  "by": p.close_reason} for p in today],
                "day_pnl_usd": round(day, 2),
                "daily_loss_limit_usd": round(eq * self.guard.r["max_daily_loss_pct"] / 100, 2),
                "all_time": {"trades": len(allc), "wins": sum(p.pnl_usd > 0 for p in allc),
                             "pnl_usd": round(sum(p.pnl_usd for p in allc), 2)},
                "limits": {k: self.guard.r[k] for k in ("max_risk_pct", "max_open_positions",
                                                        "max_daily_loss_pct", "min_rr")}}

    # ------------------------------------------------------------ orders (ต้องอนุมัติ)
    def _critic_facts(self, inst: Instrument, verdict, entry: float, sl: float, tp: float | None,
                      cost_r: float, strategy: str) -> dict:
        facts: dict = {"advisor_verdict": getattr(verdict, "level", None),
                       "advisor_reasons": [f"[{lv}] {t}" for lv, t in getattr(verdict, "reasons", [])],
                       "spread_cost_r": round(cost_r, 3),
                       "rr": round(abs(tp - entry) / abs(entry - sl), 2) if tp else None}
        try:
            pa = self.t_price_action(inst.symbol, "1h", 12)
            facts["price_1h"] = {"last": pa["last"], "swing_100bars": pa["swing_100bars"]}
        except Exception:  # noqa: BLE001 — facts เสริม ไม่มีก็ได้
            pass
        lb = self.m.leaderboard()
        if lb is not None and strategy in STRATEGIES:
            row = lb[(lb["symbol"] == inst.symbol) & (lb["strategy"] == strategy)]
            if len(row):
                r = row.iloc[0]
                facts["strategy_walkforward"] = {"oos_n": r["oos_n"], "oos_exp_r": r["oos_exp_r"],
                                                 "oos_t": r["oos_t_stat"], "recent_exp_r": r["recent_exp_r"],
                                                 "edge_ok": bool(r["edge_ok"])}
        try:
            rg = self.t_regime_now(inst.symbol)
            facts["regime_now"] = rg["regime"]
            if strategy in STRATEGIES:
                facts["strategy_in_this_regime"] = rg["strategies"].get(strategy)
                facts["regime_t_needed"] = rg["t_needed"]
        except Exception:  # noqa: BLE001
            pass
        try:
            prof = self.t_instrument_profile(inst.symbol)
            hr = int(self.m.now().tz_convert(self.fx.display_tz).hour)
            facts["this_hour_cost"] = prof["by_hour_local"].get(hr)
            facts["cheapest_hours_local"] = prof["cheapest_hours_local"]
            facts["corr_h1_90d"] = prof.get("corr_h1_90d")
        except Exception:  # noqa: BLE001
            pass
        facts["open_positions"] = [{"symbol": q.symbol, "side": "buy" if q.side > 0 else "sell"}
                                   for q in self.broker.open_positions()]
        facts["day_pnl_usd"] = round(self._day_pnl(), 2)
        notes = [r for r in self.journal() if r.get("kind") == "note"
                 and {"rule", "lesson"} & set(r.get("tags", []))]
        facts["my_rules_and_lessons"] = [r["text"] for r in notes[-8:]]
        return _clean(facts)

    def t_place_paper_order(self, symbol: str, side: str, sl: float, reason: str,
                            bull_case: str, bear_case: str, invalidation: str,
                            tp: float | None = None, risk_pct: float | None = None,
                            lots: float | None = None, strategy: str = "",
                            override_reason: str | None = None) -> dict:
        inst = self.m.inst(symbol)
        sd = SIDES[side]
        self._mark_all()
        mid, spr, src = self._quote(inst)
        entry = mid + sd * spr / 2
        eq = self._equity()
        dist = abs(entry - sl)
        if dist <= 0:
            raise ToolError("SL เท่ากับราคาเข้า")
        per_lot = self._risk_per_lot(inst, entry, dist)
        if lots is None:
            risk_pct = risk_pct if risk_pct is not None else self.guard.r["default_risk_pct"]
            lots = eq * risk_pct / 100 / per_lot
        if hasattr(self.broker, "normalize_lots"):
            lots = self.broker.normalize_lots(inst, lots)
        else:
            lots = math.floor(lots * 100) / 100       # ปัดลง 0.01 lot — ไม่เสี่ยงเกินที่ขอ
        if lots < 0.01:
            raise ToolError("lot ต่ำกว่าขั้นต่ำ — SL กว้างเกินไปสำหรับความเสี่ยงนี้")
        risk_usd = per_lot * lots
        real_risk_pct = risk_usd / eq * 100 if eq > 0 else float("inf")
        try:
            verdict = self.m.verdict(inst)
        except ToolError:
            verdict = None
        level = getattr(verdict, "level", None)

        # ด่าน 1: RiskGuard (โค้ด, ตัดสินเด็ดขาด)
        bad = self.guard.check_order(side=sd, entry=entry, sl=sl, tp=tp, risk_pct=real_risk_pct,
                                     equity=eq, day_pnl=self._day_pnl(),
                                     n_open=len(self.broker.open_positions()),
                                     verdict_level=level, override_reason=override_reason,
                                     market_open=sessions.fx_market_open(self.m.now()),
                                     holdout=self.role(inst.symbol) == "holdout",
                                     symbol=inst.symbol, open_exposure=self._exposure(eq))
        if bad:
            self.log("order_blocked", symbol=inst.symbol, side=side, sl=sl, tp=tp, why=bad)
            return {"status": "blocked_by_risk_guard", "reasons": bad}

        d = inst.digits()
        cost_r = spr / dist
        plan = {"symbol": inst.symbol, "side": side, "entry": round(entry, d), "sl": sl, "tp": tp,
                "risk_pct": round(real_risk_pct, 2), "strategy": strategy or "discretionary",
                "reason": reason, "bull_case": bull_case, "bear_case": bear_case,
                "invalidation": invalidation, "override_reason": override_reason}

        # ด่าน 2: critic อิสระ (Claude อีกตัว ไม่เห็นแชท)
        crit = None
        if self.critic is not None:
            crit = self.critic(plan, self._critic_facts(inst, verdict, entry, sl, tp, cost_r, strategy))
            if crit.get("stance") == "reject" and self.acfg.critic.get("block_on_reject"):
                self.log("order_blocked", symbol=inst.symbol, side=side, why=["critic reject"], critic=crit)
                return {"status": "blocked_by_critic", "critic": crit}

        # ด่าน 3: คน
        rr = f"{abs(tp - entry) / dist:.2f}R" if tp else "ไม่มี TP"
        warn = (f"\n   ⚠️ spread กิน {cost_r:.2f}R ต่อไม้ — SL แคบเกินไปเทียบต้นทุน" if cost_r > 0.2 else "")
        icon = {"approve": "✅", "reduce": "🟡", "reject": "⛔"}
        crit_txt = ""
        if crit:
            crit_txt = f"\n   critic: {icon.get(crit['stance'], '…')} {crit['stance']} — {crit.get('summary', '')}"
            if crit["stance"] == "reduce" and crit.get("suggested_risk_pct"):
                crit_txt += f" (แนะนำเสี่ยง {crit['suggested_risk_pct']}%)"
            crit_txt += "".join(f"\n     · {c}" for c in crit.get("concerns", []))
        card = (f"{side.upper()} {inst.symbol} {lots:.2f} lot @~{entry:.{d}f} ({src})\n"
                f"   SL {sl:.{d}f} ({dist / inst.pip:.0f} pips)  TP {tp if tp is None else f'{tp:.{d}f}'}  [{rr}]\n"
                f"   เสี่ยง ${risk_usd:,.2f} = {real_risk_pct:.2f}% ของ equity ${eq:,.0f}"
                f"   | advisor: {level}\n"
                f"   ฝั่งเข้า: {bull_case}\n   ฝั่งค้าน: {bear_case}\n   ผิดเมื่อ: {invalidation}"
                + (f"\n   ⚠️ ฝืน advisor: {override_reason}" if override_reason else "") + warn + crit_txt)
        ans = self.approve(card, {"kind": "open", "plan": plan, "critic": crit}) \
            if self.guard.r["require_approval"] else True
        if ans == "defer":                                     # MCP: ให้ผู้ใช้ยืนยันในแชทก่อน (confirm_order)
            self.log("order_pending", symbol=inst.symbol, side=side, reason=reason)
            return {"status": "needs_confirmation", "card": card, "critic": crit}
        if not ans:
            self.log("order_declined", symbol=inst.symbol, side=side, reason=reason, critic=crit)
            return {"status": "declined_by_user", "critic": crit,
                    "note": "ผู้ใช้ไม่อนุมัติ — ถามว่าอยากปรับอะไร อย่าส่งซ้ำเอง"}
        plan.update(critic=crit, advisor=level, spread_cost_r=round(cost_r, 3))
        try:
            p = self.broker.open(inst, sd, lots, mid, spr, sl, tp, self.m.now(), reason, strategy, plan)
        except BrokerError as e:
            self.log("order_error", symbol=inst.symbol, side=side, error=str(e))
            return {"status": "broker_error", "error": str(e)}
        self.log("order_filled", id=p.id, symbol=p.symbol, side=side, lots=p.lots, entry=p.entry,
                 sl=sl, tp=tp, risk_usd=risk_usd, verdict=level, reason=reason, strategy=strategy,
                 critic=(crit or {}).get("stance"), override=override_reason)
        return {"status": "filled", "id": p.id, "lots": p.lots, "entry": p.entry,
                "risk_usd": round(risk_usd, 2), "risk_pct": round(real_risk_pct, 2),
                "spread_cost_r": round(cost_r, 3), "critic": crit}

    def t_close_paper_position(self, position_id: str, reason: str) -> dict:
        self._mark_all()
        p = self.broker.get(position_id)
        if p is None:
            raise ToolError(f"ไม่พบไม้ {position_id}")
        if not p.is_open:
            return {"status": "already_closed", "by": p.close_reason, "pnl_usd": p.pnl_usd}
        inst = self.m.inst(p.symbol)
        mid, spr, src = self._quote(inst)
        px = mid - p.side * spr / 2
        card = (f"ปิด {p.symbol} {'BUY' if p.side > 0 else 'SELL'} {p.lots} lot (id {p.id}) @~{px:.{inst.digits()}f}\n"
                f"   กำไร/ขาดทุน ≈ ${p.pnl_at(inst, px):,.2f} ({p.r_at(px):+.2f}R)\n   เหตุผล: {reason}")
        ans = self.approve(card, {"kind": "close", "id": p.id}) if self.guard.r["require_approval"] else True
        if ans == "defer":
            return {"status": "needs_confirmation", "card": card}
        if not ans:
            return {"status": "declined_by_user"}
        by = reason.split(":", 1)[1].strip() if reason.startswith("bot exit:") else "manual"   # session/time/reverse
        self.broker.close_market(inst, p, mid, spr, self.m.now(), by)
        self.log("closed", id=p.id, symbol=p.symbol, by=by, pnl_usd=p.pnl_usd,
                 r=p.r_at(p.exit), reason=reason)
        return {"status": "closed", "exit": p.exit, "pnl_usd": p.pnl_usd,
                "r": round(p.r_at(p.exit), 2), "balance": self.broker.balance}

    # ------------------------------------------------------------ ทบทวน (แนว FinMem / FinAgent reflection)
    def t_trade_reviews(self, only_unreviewed: bool = False, n: int = 10) -> dict:
        self._mark_all()
        closed = [p for p in self.broker.positions if not p.is_open]
        rs = np.array([p.r_at(p.exit) for p in closed]) if closed else np.array([])
        costs = np.array([p.plan.get("spread_cost_r", 0.0) for p in closed]) if closed else np.array([])
        score = {"n": len(rs)}
        if len(rs):
            sd = rs.std(ddof=1) if len(rs) > 1 else 0.0
            base = -float(costs.mean())          # สุ่มทิศ = คาดหวังเสียแค่ spread
            score.update({"avg_r": float(rs.mean()), "total_r": float(rs.sum()),
                          "win_rate": float((rs > 0).mean()),
                          "t_stat": float(rs.mean() / sd * np.sqrt(len(rs))) if sd > 0 else None,
                          "random_baseline_r": base, "edge_vs_random_r": float(rs.mean() - base)})
            by = {}
            for p, r in zip(closed, rs):
                k = p.plan.get("critic", {}) or {}
                by.setdefault(k.get("stance", "none"), []).append(r)
            score["avg_r_by_critic_stance"] = {k: [round(float(np.mean(v)), 2), len(v)] for k, v in by.items()}
        bot = [(p, p.plan["auto_review"]) for p in closed if (p.plan.get("auto_review") or {}).get("expected_r") is not None]
        if bot:
            df = pd.DataFrame([{"strategy": p.strategy, "r": rv["r"], "exp": rv["expected_r"]} for p, rv in bot])
            df["diff"] = df["r"] - df["exp"]
            lv = {}
            for k, g in df.groupby("strategy"):
                sd = g["diff"].std(ddof=1) if len(g) > 1 else 0.0
                lv[k] = {"n": len(g), "live_avg_r": round(float(g["r"].mean()), 3),
                         "oos_expected_r": round(float(g["exp"].mean()), 3),
                         "live_minus_oos": round(float(g["diff"].mean()), 3),
                         "t": round(float(g["diff"].mean() / sd * np.sqrt(len(g))), 2) if sd > 0 else None}
            score["bot_live_vs_oos"] = lv
            score["bot_live_vs_oos_note"] = ("t < −2 ที่ n ≥ 30 = ของจริงแย่กว่า backtest อย่างมีนัย (ต้นทุน/slippage/regime เปลี่ยน) "
                                             "→ ทบทวนกลยุทธ์นั้น; n น้อย = ยังสรุปไม่ได้")
        score["note"] = ("ต้อง ≥30 ไม้ก่อนสรุปว่ามี edge; scorecard นี้คือหลักฐานเดียวที่วัดการตัดสินใจของ agent "
                         "ได้จริง (backtest วัดได้แค่กฎ)")
        pick = [p for p in closed if not (only_unreviewed and p.reviewed)][-max(1, min(n, 50)):]
        rows = [{"id": p.id, "symbol": p.symbol, "side": "buy" if p.side > 0 else "sell",
                 "opened": p.open_time[:16], "closed": (p.close_time or "")[:16], "by": p.close_reason,
                 "r": round(p.r_at(p.exit), 2), "pnl_usd": p.pnl_usd, "reviewed": p.reviewed,
                 "plan": {k: p.plan.get(k) for k in ("strategy", "bull_case", "bear_case", "invalidation",
                                                       "advisor", "override_reason")},
                 "critic": (p.plan.get("critic") or {}).get("stance"),
                 "critic_concerns": (p.plan.get("critic") or {}).get("concerns")} for p in pick]
        return {"scorecard": score, "trades": rows,
                "unreviewed": sum(1 for p in closed if not p.reviewed)}

    # ------------------------------------------------------------ regime / profile (ความรู้จากข้อมูลจริง)
    def regime_perf(self) -> pd.DataFrame:
        if self._regime_perf is None:
            _, trades = research.load(self.fx)
            if trades is None or trades.empty:
                self._regime_perf = pd.DataFrame()
            else:
                regs = {}
                for s in trades["symbol"].unique():
                    try:
                        regs[s] = regime.regimes(self.m.hist(self.m.inst(s)))
                    except ToolError:
                        pass
                self._regime_perf = regime.perf_by_regime(trades, regs)
        return self._regime_perf

    def t_regime_now(self, symbol: str) -> dict:
        inst = self.m.inst(symbol)
        cur = regime.current(self.m.live(inst).df, self.m.now())
        if not cur:
            raise ToolError("ข้อมูลรายวันไม่พอคำนวณ regime")
        perf = self.regime_perf()
        out = {"symbol": inst.symbol, "regime": cur, "focus_role": self.role(inst.symbol),
               "definition": {"trend": f"efficiency ratio {regime.ER_N} วัน ≥ {regime.ER_TREND} = เทรนด์",
                              "vol": f"ATR รายวันเทียบ percentile 250 วัน: <{regime.VOL_LO:.0f} low, "
                                     f">{regime.VOL_HI:.0f} high"}}
        if perf.empty:
            out["note"] = "ยังไม่มี oos_trades — รัน python -m cfl.scripts.fx_research"
            return out
        cells = int((perf["axis"] != "all").sum())
        out["t_needed"] = round(max(2.0, expected_max_sharpe(1.0, max(cells, 2))), 2)
        p = perf[perf["symbol"] == inst.symbol]
        strat = {}
        for k, g in p.groupby("strategy"):
            def cell(axis, val):
                r = g[(g["axis"] == axis) & (g["value"] == val)]
                if r.empty:
                    return None
                r = r.iloc[0]
                return {"n": int(r["n"]), "avg_r": round(float(r["avg_r"]), 3),
                        "t": None if pd.isna(r["t"]) else round(float(r["t"]), 2)}
            strat[k] = {"all": cell("all", "all"), f"trend={cur['trend']}": cell("trend", cur["trend"]),
                        f"vol={cur['vol']}": cell("vol", cur["vol"])}
        out["strategies"] = strat
        out["note"] = (f"ผล OOS ของแต่ละกลยุทธ์แยกตาม regime — แบ่งย่อย {cells} ช่องทั่วทุกคู่ จึงต้อง t > {out['t_needed']} "
                       "ถึงจะเชื่อว่าต่างจริง; n < 30 = ข้อมูลน้อยเกินสรุป; ใช้ช่วยเลือกว่าจะ 'ไม่เล่น' อะไรได้ดีกว่าเลือกว่าจะเล่นอะไร")
        return out

    def t_instrument_profile(self, symbol: str) -> dict:
        inst = self.m.inst(symbol)
        others = {}
        for s in self.fx.instruments:
            if s != inst.symbol:
                try:
                    others[s] = self.m.hist(self.m.inst(s))
                except ToolError:
                    pass
        try:
            mt5 = data.load_mt5(self.fx, inst)
        except Exception:  # noqa: BLE001
            mt5 = None
        out = fx_profile.build(inst, self.m.hist(inst), self.fx.display_tz, others, mt5)
        out["focus_role"] = self.role(inst.symbol)
        lb = self.m.leaderboard()
        if lb is not None:
            l = lb[lb["symbol"] == inst.symbol]
            out["walkforward"] = {"strategies_positive_oos": int((l["oos_exp_r"] > 0).sum()),
                                  "strategies_total": len(l), "sum_oos_r": round(float(l["oos_total_r"].sum()), 1),
                                  "any_edge_ok": bool(l["edge_ok"].any())}
        return out
