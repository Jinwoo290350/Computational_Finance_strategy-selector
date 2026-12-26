"""รวมทุกชั้นเป็นคำตัดสินต่อคู่: เล่นได้ / ระวัง / ไม่เล่น + เหตุผล + setup ปัจจุบันของกลยุทธ์ที่ดีสุด

เป็น "กฎของระบบ" ที่ตรวจสอบได้ทุกข้อ (ไม่ใช่คำแนะนำการลงทุน) — เกณฑ์ปรับได้ใน config/fx.yaml → advisor
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cfl.fx import engine, news as news_mod, sessions, volatility
from cfl.fx.data import Bars, Quote
from cfl.fx.instruments import FxConfig, Instrument
from cfl.fx.strategies import STRATEGIES

GO, CAUTION, NO = "GO", "CAUTION", "NO"
LEVEL_TH = {GO: "เล่นได้", CAUTION: "ระวัง / ลด lot", NO: "ไม่เล่น"}
LIVE_BARS = 20_000


@dataclass
class StratNow:
    key: str
    label: str
    params: dict
    oos: dict
    recent: dict
    state: dict | None          # engine open_position (ราคาแสดงเป็นระดับของแหล่งสด)
    best_session: str | None


@dataclass
class Verdict:
    symbol: str
    name: str
    level: str
    price: float
    source: str
    note: str
    reasons: list[tuple[str, str]] = field(default_factory=list)   # (level, ข้อความ)
    vol: dict = field(default_factory=dict)
    strategies: list[StratNow] = field(default_factory=list)
    news_next: pd.DataFrame | None = None
    spread_pips: float = np.nan

    @property
    def label(self) -> str:
        return LEVEL_TH[self.level]


def contract_size(inst: Instrument) -> float:
    return 100.0 if inst.symbol.startswith("XAU") else 100_000.0


def pip_value_usd(inst: Instrument, price: float) -> float:
    """มูลค่า 1 pip ต่อ 1 standard lot (USD)"""
    v = contract_size(inst) * inst.pip
    return v if inst.symbol.endswith("USD") else v / price


def lot_for_risk(inst: Instrument, price: float, sl_dist: float, balance: float, risk_pct: float) -> float:
    pips = sl_dist / inst.pip
    return balance * risk_pct / 100 / (pips * pip_value_usd(inst, price)) if pips > 0 else 0.0


def strategy_states(inst: Instrument, bars: Bars, lb_sym: pd.DataFrame, top: int = 3) -> list[StratNow]:
    df = bars.df.tail(LIVE_BARS)
    out = []
    for r in lb_sym.head(top).itertuples():
        strat = STRATEGIES[r.strategy]
        params = json.loads(r.live_params) if r.live_params else {}
        state = None
        if params:
            _, pos = engine.run(df, strat.setup(df, **params), inst.spread)
            if pos:
                state = dict(pos)
                off = bars.live_offset
                if state["status"] == "open":
                    for k in ("entry", "sl", "tp"):
                        state[k] += off
                else:
                    ref = state["ref"] + off
                    state["entry"] = ref
                    state["sl"] = ref - state["side"] * state["sl_dist"]
                    state["tp"] = ref + state["side"] * state["tp_r"] * state["sl_dist"]
        oos = {k[4:]: getattr(r, k) for k in r._fields if k.startswith("oos_") and k != "oos_start"}
        rec = {k[7:]: getattr(r, k) for k in r._fields if k.startswith("recent_")}
        out.append(StratNow(r.strategy, strat.label, params, oos, rec, state, r.best_session))
    return out


def assess(cfg: FxConfig, inst: Instrument, bars: Bars, lb: pd.DataFrame | None,
           news: pd.DataFrame, now: pd.Timestamp, quote: Quote | None = None) -> Verdict:
    adv = cfg.advisor
    price = float(bars.df["close"].iloc[-1] + bars.live_offset)
    spread = inst.spread_pips
    if quote is not None and (now - pd.Timestamp(quote.ts_utc)) < pd.Timedelta(minutes=10):
        price, spread = (quote.bid + quote.ask) / 2, quote.spread_pips
    v = Verdict(inst.symbol, inst.name, GO, price, bars.source, bars.note, spread_pips=spread)
    add = v.reasons.append

    # ---- ตลาด/เวลา
    if not sessions.fx_market_open(now):
        add((NO, "ตลาดปิด (เสาร์-อาทิตย์)"))
    elif sessions.is_rollover(now):
        add((NO, "ช่วง rollover 17:00 NY — spread ถ่าง"))
    act = {s.key for s in sessions.active_sessions(now)}
    mine = [sessions.BY_KEY[k].label for k in inst.sessions if k in act]
    if mine:
        add((GO, f"อยู่ใน session หลักของคู่นี้: {', '.join(mine)}"))
    elif sessions.fx_market_open(now):
        want = ", ".join(sessions.BY_KEY[k].label for k in inst.sessions)
        add((CAUTION, f"นอก session หลักของคู่นี้ (ควรเป็น {want}) — สภาพคล่องบาง"))

    # ---- ข่าว
    if news.empty:
        add((CAUTION, "ไม่มีข้อมูลปฏิทินข่าว — เช็กเองก่อนเข้า"))
    else:
        blk = news_mod.blocking(news, inst.currencies, now, adv.get("news_block_before_min", 30),
                                adv.get("news_block_after_min", 15))
        for e in blk.itertuples():
            add((NO, f"ข่าวแรง {e.currency} {e.title} เวลา {e.time.tz_convert(cfg.display_tz):%H:%M}"))
        nxt = news_mod.for_currencies(news, inst.currencies)
        v.news_next = nxt[nxt["time"] > now].head(5)
        if blk.empty and len(v.news_next):
            e = v.news_next.iloc[0]
            mins = (e["time"] - now).total_seconds() / 60
            if mins < 180:
                add((CAUTION, f"ข่าวแรงอีก {mins:.0f} นาที: {e['currency']} {e['title']} — ปิด/ลดไม้ก่อน"))

    # ---- ความผันผวน
    vol = volatility.current(bars.df, inst, cfg.display_tz, now)
    v.vol = vol
    exp = vol["expected_hour_pips"]
    if pd.notna(exp) and spread > 0:
        ratio = exp / spread
        vol["range_to_spread"] = ratio
        if ratio < adv.get("min_range_to_spread", 4.0):
            add((NO, f"ชั่วโมงนี้ปกติวิ่งแค่ ~{exp:.0f} pips = {ratio:.1f}× spread — ต้นทุนกินกำไร"))
        else:
            add((GO, f"ชั่วโมงนี้ปกติวิ่ง ~{exp:.0f} pips ({ratio:.0f}× spread)"))
    p = vol["atr_pct"]
    if pd.notna(p):
        if p >= adv.get("vol_pct_hot", 90):
            add((CAUTION, f"ผันผวนจัด: ATR(H1) สูงกว่า {p:.0f}% ของปีที่ผ่านมา — ลด lot / ถ่าง SL"))
        elif p <= adv.get("vol_pct_dead", 10):
            add((CAUTION, f"ตลาดนิ่งผิดปกติ: ATR(H1) ต่ำกว่า {100 - p:.0f}% ของปี — breakout มักหลอก"))
    if pd.notna(vol.get("adr_used")) and vol["adr_used"] > 1.2:
        add((CAUTION, f"วันนี้วิ่งไป {vol['adr_used'] * 100:.0f}% ของ ADR แล้ว — ระวังไล่ราคา"))

    # ---- ความสดของข้อมูล
    age = now - bars.last_ts
    if sessions.fx_market_open(now) and age > pd.Timedelta(minutes=60):
        add((CAUTION, f"ข้อมูลล่าสุดเมื่อ {age.total_seconds() / 3600:.1f} ชม.ก่อน — เปิด MT5 เพื่อราคาสด"))

    # ---- กลยุทธ์
    if lb is not None:
        lb_sym = lb[(lb["symbol"] == inst.symbol) & lb["live_params"].notna()]
        good = lb_sym[(lb_sym["oos_exp_r"] > 0) & (lb_sym["recent_exp_r"] > 0)]
        v.strategies = strategy_states(inst, bars, good)
        if good.empty:
            add((CAUTION, "ไม่มีกลยุทธ์ไหนทำกำไรทั้งผลรวม OOS และช่วงล่าสุด — นั่งดูดีกว่า"))
        else:
            b = good.iloc[0]
            txt = (f"กลยุทธ์ที่เด่นสุดตอนนี้: {STRATEGIES[b.strategy].label} "
                   f"(OOS {b.oos_exp_r:+.2f}R/ไม้ t={b.oos_t_stat:.1f}, ช่วงล่าสุด {b.recent_exp_r:+.2f}R)")
            if bool(b.edge_ok):
                add((GO, txt + " — ผ่านเกณฑ์สถิติ"))
            else:
                add((CAUTION, txt + f" — แต่ยังไม่ผ่านเกณฑ์สถิติ (t ต้อง > {b.t_null_max:.1f}): "
                                    "เล่นบน demo หรือ lot ครึ่งเดียว"))
    else:
        add((CAUTION, "ยังไม่ได้รัน research — python -m cfl.scripts.fx_research"))

    levels = [lvl for lvl, _ in v.reasons]
    v.level = NO if NO in levels else CAUTION if CAUTION in levels else GO
    return v
