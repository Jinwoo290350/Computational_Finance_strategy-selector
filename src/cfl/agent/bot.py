"""บอทกฎล้วน (ไม่ใช้ LLM) — เอาสัญญาณจากคลังกลยุทธ์ M7 ไปเทรดในบัญชีทดลอง

ทุกแท่ง M15 ที่ปิด:
1. sync บัญชี (ไม้ที่โดน SL/TP)
2. ดูแลไม้ที่บอทเปิด: ปิดตามกติกาของกลยุทธ์ (หมดเวลา max_bars / ปิดตาม session / สัญญาณกลับฝั่ง)
3. หาไม้ใหม่: กลยุทธ์ที่เลือก → สัญญาณบนแท่งที่เพิ่งปิด → กรอง regime → RiskGuard (ชุดเดียวกับ agent) → ส่ง order
   SL/TP วางที่โบรกตั้งแต่เปิด ดังนั้นถ้าบอท/คอมดับ ไม้ยังมี SL คุ้มครอง

ไม่มี LLM ในลูป → ฟรี, ผลซ้ำได้, วัดได้ว่ากฎทำงานจริงเหมือน backtest ไหม (เทียบ trade_reviews กับ OOS)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from cfl.agent.governor import GovernorConfig, RiskGovernor, trading_day
from cfl.agent.tools import Toolbox, ToolError, _clean
from cfl.agent import local_strategies, rules
from cfl.fx import data, engine, regime, research, selector, sessions
from cfl.fx.strategies import STRATEGIES

BAR = pd.Timedelta(minutes=15)


@dataclass
class BotConfig:
    symbols: list[str] = field(default_factory=lambda: ["XAUUSD"])
    strategies: str | list = "auto"
    regime_filter: bool = True
    min_regime_n: int = 30
    risk_pct: float = 0.5
    max_trades_per_day: int = 3
    poll_sec: int = 15
    data_max_age_min: int = 20
    delayed_feed_min: int = 12        # Yahoo GC=F ช้ากว่าจริง ~10 นาที — รอให้แท่งครบก่อนตัดสินใจ
    catchup_max_bars: int = 4         # แท่งมาเป็นก้อน (Yahoo กลางคืน): สัญญาณบนแท่งกลางก้อนที่ backtest ยังถืออยู่
                                      # → ตามเข้าที่ราคาตอนนี้ด้วย SL/TP เดิม ถ้าช้าไม่เกินกี่แท่ง (0 = ไม่ตาม)
    stop_file: str = "data/agent/STOP"
    local_strategies: str | None = None   # โฟลเดอร์กลยุทธ์ .py ในเครื่อง (gitignore) — เทรดเพิ่มจาก strategies
    governor: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict | None) -> "BotConfig":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class _Expected:
    """ผล backtest บน history (in-sample ของกลยุทธ์นี้) ใช้เป็นค่าคาดหวังเทียบผลจริง"""
    expected: dict[str, dict]

    def expected_for(self, symbol: str, hist: pd.DataFrame, spread: float) -> dict:
        if symbol not in self.expected:
            tr, _ = engine.run(hist, self.setup(hist), spread)
            st = engine.stats(tr)
            self.expected[symbol] = {"exp_r": st["exp_r"], "n": st["n"], "t": st["t_stat"]}
        return self.expected[symbol]


class LocalStrategy(_Expected):
    """ห่อกลยุทธ์จากไฟล์ในเครื่อง (local_strategies.py) ให้หน้าตาเหมือน RuleStrategy"""

    def __init__(self, obj):
        self.obj, self.key, self.label = obj, obj.key, obj.label
        self.hypothesis = getattr(obj, "hypothesis", "")
        self.rule = None
        self.expected = {}

    def setup(self, df: pd.DataFrame, **_):
        return self.obj.setup(df)


class RuleStrategy(_Expected):
    """กฎจากภาษากฎ (rules.py) ให้บอทใช้เหมือนกลยุทธ์ในคลัง — config: {name: ..., rule: {...}}"""

    def __init__(self, name: str, rule: dict, hypothesis: str = ""):
        r = rules.Rule.from_dict(rule)                       # validate ตั้งแต่เริ่ม
        if rules.complexity(rule) > rules.MAX_COMPLEXITY:
            raise ToolError(f"กฎ {name} ซับซ้อนเกิน {rules.MAX_COMPLEXITY} nodes")
        self.key, self.label, self.rule, self.hypothesis = name, f"กฎ {name}", rule, hypothesis
        self._r = r
        idx = pd.date_range("2024-01-01", periods=300, freq="15min", tz="UTC")
        x = pd.Series(range(300), index=idx, dtype=float) + 100
        rules.build_setup(pd.DataFrame({"open": x, "high": x + 1, "low": x - 1, "close": x}), r)  # ชื่อ/ฟังก์ชันผิด = พังตอนเริ่ม
        self.expected: dict[str, dict] = {}

    def setup(self, df: pd.DataFrame, **_):
        return rules.build_setup(df, self._r)


def closed_bars(df: pd.DataFrame, now: pd.Timestamp, delay: pd.Timedelta = pd.Timedelta(0)) -> pd.DataFrame:
    """ตัดแท่งที่ยังไม่ปิด (MT5 CopyRates รวมแท่งปัจจุบันมาด้วย)
    delay = ความช้าของแหล่งข้อมูล: แท่งนับว่า "ครบ" เมื่อข้อมูลเดินผ่านเวลาปิดแท่งแล้ว ไม่ใช่แค่นาฬิกาเดินผ่าน"""
    return df[df.index + BAR + delay <= now]


class RuleBot:
    def __init__(self, tb: Toolbox, cfg: BotConfig, say=print):
        self.tb, self.cfg, self.say = tb, cfg, say
        self.last_bar: dict[str, pd.Timestamp] = {}
        self.delay: dict[str, pd.Timedelta] = {}             # ความช้าของแหล่งข้อมูลล่าสุดต่อคู่
        self._sel: dict | None = None
        self._warned = False
        self.custom = {it["name"]: RuleStrategy(it["name"], it["rule"], it.get("hypothesis", ""))
                       for it in (cfg.strategies if isinstance(cfg.strategies, list) else [])
                       if isinstance(it, dict) and "rule" in it}
        self.local: list[str] = []
        if cfg.local_strategies:
            for obj in local_strategies.load(tb.acfg.path(cfg.local_strategies)):
                if obj.key in self.custom or obj.key in STRATEGIES:
                    raise ToolError(f"กลยุทธ์ในเครื่อง {obj.key} ชื่อซ้ำกับที่มีอยู่")
                self.custom[obj.key] = LocalStrategy(obj)
                self.local.append(obj.key)
        gc = GovernorConfig.from_dict(cfg.governor)
        self.gov = RiskGovernor(gc, cfg.risk_pct, tb.guard.r["max_risk_pct"], tb.acfg.path(gc.state_file))
        self.risk_now = self.gov.risk_pct if gc.enabled else cfg.risk_pct

    # ------------------------------------------------------------ ทบทวนอัตโนมัติ (ไม่ใช้ LLM)
    def auto_review(self, p) -> dict | None:
        if not p.plan.get("bot") or p.plan.get("auto_review") or p.exit is None:
            return None
        dist = abs(p.entry - p.sl)
        r = p.r_at(p.exit)
        exp = p.plan.get("expected_r")
        held = (pd.Timestamp(p.close_time) - pd.Timestamp(p.open_time)) / BAR if p.close_time else None
        q = p.plan.get("entry_quote")
        rev = {"r": round(r, 3), "expected_r": exp,
               "r_minus_expected": None if exp is None else round(r - exp, 3),
               "exit": p.close_reason, "bars_held": None if held is None else round(float(held), 1),
               "regime_at_entry": p.plan.get("regime"), "risk_pct_used": p.plan.get("risk_pct_used"),
               "slippage_r": None if q is None or not dist else round(p.side * (p.entry - q) / dist, 3),
               "pnl_usd": p.pnl_usd}
        p.plan["auto_review"] = rev
        self.tb.broker.save()
        self.tb.log("auto_review", id=p.id, symbol=p.symbol, strategy=p.strategy, **rev)
        return rev
    # ------------------------------------------------------------ selector (M10) — ใช้เมื่อผ่านด่าน walk-forward เท่านั้น
    def selector_state(self) -> dict:
        if self._sel is None:
            fx = self.tb.fx
            src = data.history_source(fx)
            path = fx.data_dir / f"selector{research._suffix(src)}.json"
            rep = json.loads(path.read_text()) if path.exists() else None
            st = {"ok": bool(rep and rep.get("passes_gate")), "why": None, "lab": None, "cfg": None}
            if rep is None:
                st["why"] = "ยังไม่ได้รัน python -m cfl.scripts.fx_selector"
            elif not st["ok"]:
                st["why"] = "selector ไม่ผ่านด่าน: " + "; ".join(rep.get("gate_fail", []))
            else:
                _, trades = research.load(fx, src)
                regs = {sy: regime.regimes(self.tb.m.hist(self.tb.m.inst(sy))) for sy in trades["symbol"].unique()}
                st["lab"] = selector.label_trades(trades, regs)
                st["cfg"] = selector.SelectorConfig(**rep["config"])
            self._sel = st
        return self._sel

    # ------------------------------------------------------------ เลือกกลยุทธ์
    def strategy(self, key: str):
        return self.custom.get(key) or STRATEGIES.get(key)

    def chosen(self, symbol: str) -> list[tuple[str, dict, str]]:
        """[(key, params, เหตุผลที่เลือก)] — ตาม config ก่อน แล้วต่อด้วยกลยุทธ์ในเครื่อง"""
        out = self._chosen_cfg(symbol)
        inst = self.tb.m.inst(symbol)
        for key in self.local:
            e = self.custom[key].expected_for(symbol, self.tb.m.hist(inst), inst.spread)
            out.append((key, {}, f"กลยุทธ์ในเครื่อง — backtest {e['exp_r']:+.3f}R/ไม้ n={e['n']} t={e['t']:.2f} "
                                 "(ยังไม่ผ่านเกณฑ์สถิติ = ทดสอบ forward)"))
        return out

    def _chosen_cfg(self, symbol: str) -> list[tuple[str, dict, str]]:
        if isinstance(self.cfg.strategies, list):
            out = []
            for item in self.cfg.strategies:
                if isinstance(item, dict) and "rule" in item:
                    rs = self.custom[item["name"]]
                    inst = self.tb.m.inst(symbol)
                    e = rs.expected_for(symbol, self.tb.m.hist(inst), inst.spread)
                    out.append((rs.key, {}, f"กฎที่ตั้งเอง — backtest in-sample {e['exp_r']:+.3f}R/ไม้ "
                                            f"n={e['n']} t={e['t']:.2f} (ยังไม่ผ่านเกณฑ์สถิติ = ทดสอบ forward)"))
                    continue
                key, params = (item, {}) if isinstance(item, str) else (item["key"], item.get("params", {}))
                if key not in STRATEGIES:
                    raise ToolError(f"ไม่มีกลยุทธ์ {key}")
                out.append((key, params, "ตั้งเองใน config"))
            return out
        lb = self.tb.m.leaderboard()
        if lb is None:
            raise ToolError("ยังไม่มี leaderboard — รัน python -m cfl.scripts.fx_research")
        if self.cfg.strategies == "selector":
            st = self.selector_state()
            if st["ok"]:
                cur = regime.current(self.tb.m.live(self.tb.m.inst(symbol)).df, self.tb.m.now())
                now = selector.decide_now(st["lab"], st["cfg"], symbol, cur)
                out = []
                for r in now[now["play"]].itertuples() if len(now) else []:
                    row = lb[(lb["symbol"] == symbol) & (lb["strategy"] == r.strategy) & lb["live_params"].notna()]
                    if len(row):
                        out.append((r.strategy, json.loads(row.iloc[0]["live_params"]),
                                    f"selector score {r.score:+.3f}R ใน {cur.get('trend')}/{cur.get('vol')}"))
                return out
            if not self._warned:
                self.say(f"  ⚠ {st['why']} — ใช้เกณฑ์ auto แทน")
                self._warned = True
        rows = lb[(lb["symbol"] == symbol) & lb["live_params"].notna()
                  & (lb["oos_exp_r"] > 0) & (lb["recent_exp_r"] > 0)]
        return [(r.strategy, json.loads(r.live_params),
                 f"OOS {r.oos_exp_r:+.2f}R t={r.oos_t_stat:.1f}, ล่าสุด {r.recent_exp_r:+.2f}R")
                for r in rows.sort_values("score_now", ascending=False).itertuples()]

    def regime_block(self, symbol: str, key: str, df: pd.DataFrame, now: pd.Timestamp) -> str | None:
        if not self.cfg.regime_filter:
            return None
        cur = regime.current(df, now)
        perf = self.tb.regime_perf()
        if not cur or perf.empty:
            return None
        p = perf[(perf["symbol"] == symbol) & (perf["strategy"] == key)]
        for axis in ("trend", "vol"):
            r = p[(p["axis"] == axis) & (p["value"] == cur[axis])]
            if len(r) and r.iloc[0]["n"] >= self.cfg.min_regime_n and r.iloc[0]["avg_r"] < 0:
                return (f"regime {axis}={cur[axis]}: OOS ของ {key} ใน regime นี้ "
                        f"{r.iloc[0]['avg_r']:+.2f}R (n={int(r.iloc[0]['n'])})")
        return None

    # ------------------------------------------------------------ หนึ่งรอบ
    def trades_today(self) -> int:
        t0 = self.tb._day_start()
        return sum(1 for p in self.tb.broker.positions
                   if p.plan.get("bot") and pd.Timestamp(p.open_time) >= t0)

    def manage_exits(self, symbol: str, df: pd.DataFrame, now: pd.Timestamp,
                     since: pd.Timestamp | None = None) -> None:
        """since = แท่งล่าสุดที่เคยเห็นก่อนรอบนี้ — ตรวจกติกาออกทุกแท่งใหม่ (แท่งอาจมาพร้อมกันหลายแท่ง)"""
        for p in [q for q in self.tb.broker.open_positions() if q.symbol == symbol and q.plan.get("bot")]:
            st = self.strategy(p.strategy)
            if st is None:
                continue
            setup = st.setup(df, **p.plan.get("params", {}))
            t0 = pd.Timestamp(p.plan.get("entry_bar", p.open_time))
            new = df.index[(df.index > since) if since is not None else (df.index == df.index[-1])]
            new = new[new >= t0 - BAR]                       # ไม่นับแท่งก่อนสัญญาณของไม้นี้
            held = int((df.index >= t0).sum())
            why = None
            if setup.exit_mask is not None and len(new) and bool(setup.exit_mask.reindex(new).fillna(False).any()):
                why = "session"
            elif held >= setup.max_bars:
                why = "time"
            elif setup.exit_on_reverse and len(new) and bool((setup.signal.reindex(new).fillna(0) == -p.side).any()):
                why = "reverse"
            if why:
                res = json.loads(self.tb.call("close_paper_position",
                                              {"position_id": p.id, "reason": f"bot exit: {why}"})[0])
                self.say(f"  ↩ ปิด {symbol} {p.id} ({why}): {res.get('status')} {res.get('pnl_usd', '')}")
                self.tb.log("bot", action="exit", id=p.id, why=why, result=res)
                q = self.tb.broker.get(p.id)
                if q is not None and not q.is_open:
                    self.auto_review(q)

    def find_entry(self, symbol: str, df: pd.DataFrame, now: pd.Timestamp,
                   since: pd.Timestamp | None = None) -> None:
        """แต่ละกลยุทธ์เข้าอิสระต่อกัน (ซ้อนคู่เดียวกันได้) แต่กลยุทธ์เดียวกันถือได้ทีละไม้ เหมือน backtest

        since = แท่งล่าสุดที่เคยเห็นก่อนรอบนี้: ถ้าแท่งใหม่มาเป็นก้อนแล้วสัญญาณเกิดบนแท่งกลางก้อน
        backtest จะเข้าไปแล้วและยังถืออยู่ → ตามเข้าที่ราคาตอนนี้ ใช้ SL/TP ระดับเดียวกับ backtest
        """
        inst = self.tb.m.inst(symbol)
        last = df.index[-1]
        bot_pos = [p for p in self.tb.broker.positions if p.plan.get("bot")]
        taken = {(p.plan.get("strategy"), p.plan.get("signal_bar")) for p in bot_pos}
        holding = {p.plan.get("strategy") for p in bot_pos if p.is_open and p.symbol == symbol}
        for key, params, why_chosen in self.chosen(symbol):
            if key in holding:
                continue                                      # กลยุทธ์นี้ถือไม้คู่นี้อยู่แล้ว
            setup = self.strategy(key).setup(df, **params)
            _, state = engine.run(df, setup, inst.spread)
            if not state:
                continue
            late = None
            if state["status"] == "signal" and pd.Timestamp(state["time"]) == last:
                sig_bar = last
            elif (state["status"] == "open" and since is not None and self.cfg.catchup_max_bars > 0
                  and pd.Timestamp(state["time"]) - BAR > since
                  and last - (pd.Timestamp(state["time"]) - BAR) <= self.cfg.catchup_max_bars * BAR):
                sig_bar = pd.Timestamp(state["time"]) - BAR
                late = state
            else:
                continue
            if (key, sig_bar.isoformat()) in taken:
                continue                                      # รีสตาร์ทกลางแท่ง — ไม่เข้าซ้ำ
            blk = self.regime_block(symbol, key, df, now)
            if blk:
                self.say(f"  ⏭ {symbol} {key}: ข้าม — {blk}")
                self.tb.log("bot", action="skip", symbol=symbol, strategy=key, why=blk)
                continue
            if self.trades_today() >= self.cfg.max_trades_per_day:
                self.say(f"  ⏭ {symbol} {key}: ครบ {self.cfg.max_trades_per_day} ไม้วันนี้แล้ว")
                return
            side = int(state["side"])
            mid, spr, _ = self.tb._quote(inst)
            entry = mid + side * spr / 2
            if late is None:
                dist = float(state["sl_dist"])
                sl = entry - side * dist
                tp = entry + side * float(state["tp_r"]) * dist
            else:                                             # ระดับ backtest (history) → ระดับราคาแหล่งสด
                off = self.tb.m.live(inst).live_offset
                sl = float(late["sl"]) + off
                tp = float(late["tp"]) + off if late.get("tp") is not None else None
                if (entry - sl) * side <= 0 or (tp is not None and (tp - entry) * side <= 0):
                    self.say(f"  ⏭ {symbol} {key}: สัญญาณแท่ง {sig_bar.tz_convert(self.tb.fx.display_tz):%H:%M} "
                             f"มาช้า ราคาเลย SL/TP ไปแล้ว — ไม่ตาม")
                    continue
            d = inst.digits()
            args = {
                "symbol": symbol, "side": "buy" if side > 0 else "sell",
                "sl": round(sl, d), "tp": round(tp, d) if tp is not None else None, "risk_pct": self.risk_now,
                "strategy": key,
                "reason": f"bot: สัญญาณ {self.strategy(key).label} แท่ง {sig_bar.tz_convert(self.tb.fx.display_tz):%H:%M}"
                          + (f" (ตามเข้าช้า {int((last - sig_bar) / BAR)} แท่ง — แท่งมาเป็นก้อน)" if late else ""),
                "bull_case": f"กฎ {key} {params} — {why_chosen}",
                "bear_case": "ยังไม่ผ่านเกณฑ์สถิติ (edge_ok=false) — อาจเป็น noise; ไม้เดี่ยวมีความแปรปรวนสูง",
                "invalidation": f"แตะ SL {sl:.{d}f} หรือกติกาปิดของกลยุทธ์ (max {setup.max_bars} แท่ง/session)",
            }
            res = json.loads(self.tb.call("place_paper_order", args)[0])
            status = res.get("status") or res.get("error")
            if res.get("status") == "filled":
                p = self.tb.broker.get(res["id"])
                lb = self.tb.m.leaderboard()
                row = lb[(lb["symbol"] == symbol) & (lb["strategy"] == key)] if lb is not None else []
                exp_r = round(float(row.iloc[0]["oos_exp_r"]), 4) if len(row) else None
                if key in self.custom:
                    exp_r = self.custom[key].expected.get(symbol, {}).get("exp_r")
                    p.plan["rule"] = self.custom[key].rule
                    p.plan["expected_is_in_sample"] = True
                    if key in self.local:
                        p.plan["local_strategy"] = True
                p.plan.update(bot=True, params=params, signal_bar=sig_bar.isoformat(),
                              entry_bar=(sig_bar + BAR).isoformat(), entry_quote=round(entry, d + 1),
                              late_bars=int((last - sig_bar) / BAR) if late else 0,
                              risk_pct_used=self.risk_now, expected_r=exp_r,
                              regime=regime.current(df, now) or None)
                self.tb.broker.save()
                self.say(f"  ✅ เปิด {args['side'].upper()} {symbol} {res['lots']} lot @{res['entry']} "
                         f"SL {args['sl']} TP {args['tp']} [{key}]")
            else:
                self.say(f"  ✗ {symbol} {key}: {status} {res.get('reasons') or res.get('error') or ''}")
            self.tb.log("bot", action="entry", symbol=symbol, strategy=key, result=_clean(res))

    def run_once(self, now: pd.Timestamp | None = None) -> dict:
        now = now or self.tb.m.now()
        due = sessions.fx_market_open(now) and any(
            s not in self.last_bar or now >= self._next_due(s) for s in self.cfg.symbols)
        if not due and getattr(self.tb.broker, "kind", "") == "paper":
            return {"processed": [], "stopped": False, "risk_pct": self.risk_now, "dd_pct": None, "bars": {}}
        for p in self.tb._mark_all():
            self.say(f"  ■ ไม้ {p.symbol} {p.id} ปิดแล้ว ({p.close_reason}) {p.pnl_usd:+.2f}")
            rev = self.auto_review(p)
            if rev:
                self.say(f"    ทบทวน: {rev['r']:+.2f}R (คาด {rev['expected_r']}) ออกด้วย {rev['exit']}")
        g = self.gov.update(self.tb._equity(), trading_day(now))
        self.risk_now = g["risk_pct"]
        if g.get("changed"):
            self.say(f"  ⚖ governor: เสี่ยง {g['risk_pct']}%/ไม้ — {g['why']}")
            self.tb.log("governor", **g)
        stopped = Path(self.tb.acfg.path(self.cfg.stop_file)).exists() or self.risk_now <= 0
        acted = []
        for sym in self.cfg.symbols:
            if self.tb.role(sym) == "holdout":
                continue
            if not sessions.fx_market_open(now):
                continue                                      # ตลาดปิด — ไม่ดึงราคา (ไม้ถูกปิดก่อนสุดสัปดาห์แล้ว)
            if sym in self.last_bar and now < self._next_due(sym):
                continue                                      # แท่งถัดไปยังไม่ปิด — ไม่ต้องดึงราคา
            inst = self.tb.m.inst(sym)
            bars = self.tb.m.live(inst)
            delay = self.feed_delay(bars.source)
            self.delay[sym] = delay
            df = closed_bars(bars.df, now, delay)
            if df.empty:
                continue
            last = df.index[-1]
            if self.last_bar.get(sym) == last:
                continue                                      # ยังไม่มีแท่งใหม่
            age = now - (last + BAR + delay)
            if age > pd.Timedelta(minutes=self.cfg.data_max_age_min):
                if self.last_bar.get(sym) != last:
                    self.say(f"  ⚠ {sym}: ราคาล่าสุดเก่า {age} (แหล่ง {bars.source}) — ไม่ตัดสินใจรอบนี้")
                self.last_bar[sym] = last
                continue
            prev = self.last_bar.get(sym)
            self.last_bar[sym] = last
            if prev is not None and last - prev > BAR:
                self.say(f"  ℹ {sym}: ได้ {int((last - prev) / BAR)} แท่งพร้อมกัน — ตรวจสัญญาณ/กติกาออกทุกแท่ง")
            self.manage_exits(sym, df, now, since=prev)
            if not stopped:
                self.find_entry(sym, df, now, since=prev)
            acted.append(sym)
        return {"processed": acted, "stopped": stopped, "risk_pct": self.risk_now,
                "dd_pct": g.get("dd_pct"), "bars": {s: self.last_bar[s] for s in acted}}

    def feed_delay(self, source: str) -> pd.Timedelta:
        """Yahoo (ทอง GC=F) เป็นข้อมูลล่าช้า ~10 นาที — MT5 สด"""
        return pd.Timedelta(minutes=self.cfg.delayed_feed_min) if "yahoo" in (source or "") else pd.Timedelta(0)

    def _next_due(self, sym: str) -> pd.Timestamp:
        return self.last_bar[sym] + 2 * BAR + self.delay.get(sym, pd.Timedelta(0))
