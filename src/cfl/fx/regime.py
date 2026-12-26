"""Regime รายวันของ FX/ทอง — กฎโปร่งใส ไม่มี look-ahead

ทำไมไม่ใช้ HMM แบบ M6: history M15 มีแค่ ~2 ปี = ~500 วันเทรด, fit HMM แยก train window แล้วเหลือข้อมูลน้อย
และตีความ state ยาก — ใช้สองแกนที่อธิบายได้แทน:

- trend (ทิศ/ความเป็นเทรนด์): efficiency ratio ของ close รายวัน N วัน
    ER = |close_t − close_{t−N}| / Σ|Δclose|   (1 = วิ่งทางเดียว, 0 = แกว่งไปมา)
    ER ≥ er_trend และขึ้น → trend_up, ลง → trend_down, ไม่งั้น range
- vol: ATR(14) รายวัน เทียบ percentile ของตัวเองย้อนหลัง 250 วัน (trailing, causal) → low / normal / high

วันเทรด FX เริ่ม 17:00 NY; regime ของวัน d "ใช้ได้" ตั้งแต่ปิดแท่งสุดท้ายของวัน d เท่านั้น
(available_at) — ไม้ที่เข้าระหว่างวัน d+1 จึงเห็นแค่ regime ของวัน d (merge_asof ย้อนหลัง)
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
ER_N = 10
ER_TREND = 0.30
VOL_LOOKBACK = 250
VOL_LO, VOL_HI = 33.0, 67.0


def daily_bars(df: pd.DataFrame) -> pd.DataFrame:
    """M15 → แท่งรายวันแบบ FX (17:00 NY) + เวลาที่แท่งนั้นปิดจริง (UTC)"""
    shifted = df.index.tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=7)
    day = shifted.floor("D")
    g = df.assign(_d=day, _t=df.index).groupby("_d")
    d = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
              close=("close", "last"), last_bar=("_t", "max"), bars=("close", "size"))
    d = d[d["bars"] >= 40]                         # ตัดวันที่ข้อมูลไม่ครบ (วันหยุด/ต้นข้อมูล)
    # วัน D (นาฬิกา NY+7) ปิดที่ 17:00 NY ของวัน D — วันที่ยังไม่จบจะ available ในอนาคต (ไม่ถูกใช้)
    close_ny = pd.DatetimeIndex(d.index + pd.Timedelta(hours=17)).tz_localize(NY)
    d["available_at"] = np.maximum(close_ny.tz_convert("UTC").to_numpy(),
                                   (d["last_bar"] + pd.Timedelta(minutes=15)).to_numpy())
    d["available_at"] = pd.to_datetime(d["available_at"], utc=True)
    return d.drop(columns=["last_bar", "bars"])


def regimes(df: pd.DataFrame) -> pd.DataFrame:
    d = daily_bars(df)
    c = d["close"]
    move = c - c.shift(ER_N)
    path = c.diff().abs().rolling(ER_N).sum()
    er = (move.abs() / path).where(path > 0)
    pc = c.shift(1)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()],
                   axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    # percentile ของวันนี้เทียบ 250 วันก่อนหน้า (รวมวันนี้) — ไม่ใช้วันในอนาคต
    pct = atr.rolling(VOL_LOOKBACK, min_periods=60).apply(
        lambda x: (x[:-1] < x[-1]).mean() * 100 if len(x) > 1 else np.nan, raw=True)

    trend = np.where(er >= ER_TREND, np.where(move > 0, "trend_up", "trend_down"), "range")
    trend = pd.Series(trend, index=d.index).where(er.notna())
    vol = pd.Series(np.select([pct < VOL_LO, pct > VOL_HI], ["low", "high"], "normal"),
                    index=d.index).where(pct.notna())
    out = pd.DataFrame({"available_at": d["available_at"], "er": er, "atr_pct": pct,
                        "trend": trend, "vol": vol})
    return out.dropna(subset=["trend", "vol"])


def label_at(times: pd.Series | pd.DatetimeIndex, reg: pd.DataFrame) -> pd.DataFrame:
    """regime ที่ "รู้แล้ว" ณ แต่ละเวลา (แท่งรายวันล่าสุดที่ปิดก่อนเวลานั้น)"""
    ti = pd.DatetimeIndex(times)
    ti = ti.tz_localize("UTC") if ti.tz is None else ti.tz_convert("UTC")
    t = pd.DataFrame({"t": ti.as_unit("ns")}).reset_index()
    r = reg.assign(available_at=pd.DatetimeIndex(reg["available_at"]).tz_convert("UTC").as_unit("ns"))
    r = r.sort_values("available_at")
    m = pd.merge_asof(t.sort_values("t"), r, left_on="t", right_on="available_at",
                      direction="backward", allow_exact_matches=True)
    return m.sort_values("index").set_index("index")[["trend", "vol", "er", "atr_pct"]]


def current(df: pd.DataFrame, now: pd.Timestamp) -> dict:
    reg = regimes(df)
    known = reg[reg["available_at"] <= now]
    if known.empty:
        return {}
    r = known.iloc[-1]
    return {"trend": r["trend"], "vol": r["vol"], "er": float(r["er"]),
            "atr_pct": float(r["atr_pct"]), "as_of_day": str(known.index[-1].date()),
            "days_in_trend_state": int((known["trend"][::-1] == r["trend"]).cumprod().sum())}


def _t(r: pd.Series) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(len(r))) if len(r) > 1 and sd > 0 else np.nan


def perf_by_regime(trades: pd.DataFrame, reg_by_symbol: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """ผล OOS walk-forward ต่อ (symbol, strategy, แกน regime, ค่า) — n, R เฉลี่ย, t"""
    rows = []
    for sym, tr in trades.groupby("symbol"):
        reg = reg_by_symbol.get(sym)
        if reg is None or reg.empty:
            continue
        lab = label_at(tr["entry_time"], reg)
        tr = tr.assign(trend=lab["trend"].values, vol=lab["vol"].values).dropna(subset=["trend"])
        for strat, g in tr.groupby("strategy"):
            rows.append({"symbol": sym, "strategy": strat, "axis": "all", "value": "all",
                         "n": len(g), "avg_r": g["r"].mean(), "t": _t(g["r"])})
            for axis in ("trend", "vol"):
                for val, h in g.groupby(axis):
                    rows.append({"symbol": sym, "strategy": strat, "axis": axis, "value": val,
                                 "n": len(h), "avg_r": h["r"].mean(), "t": _t(h["r"])})
    return pd.DataFrame(rows)
