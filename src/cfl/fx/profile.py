"""โปรไฟล์ของแต่ละคู่จากข้อมูลจริง — ให้ agent/critic ใช้ตัวเลขนี้แทนความจำของ LLM

- range รายชั่วโมง (เวลาไทย) ย้อนหลัง 1 ปี + ต้นทุน spread เทียบ range → ชั่วโมงที่ต้นทุนถูก/แพง
- spread: ถ้ามี MT5 CSV ใช้ spread จริงของโบรกรายชั่วโมง ไม่งั้นใช้ค่าใน config/fx.yaml
- range ตามวันในสัปดาห์, ADR, ATR M15
- correlation ของผลตอบแทน H1 กับคู่อื่น (90 วัน) + ทิศ exposure ต่อ USD
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cfl.fx.instruments import Instrument
from cfl.fx.strategies import atr
from cfl.fx.volatility import WEEKDAYS_TH, hourly, trading_day


def usd_sign(symbol: str) -> int:
    """buy คู่นี้ = long USD (+1) หรือ short USD (−1)"""
    return 1 if symbol.startswith("USD") else -1 if symbol.endswith("USD") else 0


def build(inst: Instrument, df: pd.DataFrame, tz: str, others: dict[str, pd.DataFrame] | None = None,
          mt5: pd.DataFrame | None = None, lookback_days: int = 365) -> dict:
    df = df[df.index >= df.index.max() - pd.Timedelta(days=lookback_days)]
    h = hourly(df, inst)
    loc = h.index.tz_convert(tz)
    rng = h.groupby(loc.hour)["range_pips"].median()

    spread_src = "config"
    spread = pd.Series(inst.spread_pips, index=rng.index)
    if mt5 is not None and "spread_pips" in mt5 and len(mt5) > 1000:
        m = mt5[mt5.index >= mt5.index.max() - pd.Timedelta(days=90)]
        sp = m.groupby(m.index.tz_convert(tz).hour)["spread_pips"].median()
        spread = sp.reindex(rng.index).fillna(inst.spread_pips)
        spread_src = "mt5 (median 90 วัน)"
    cost = (spread / rng).replace([np.inf], np.nan)

    by_hour = {int(k): {"range_pips": round(float(rng[k]), 1), "spread_pips": round(float(spread[k]), 2),
                        "cost_pct_of_range": round(float(cost[k]) * 100, 1)} for k in rng.index}
    ok = cost.dropna()
    cheap = ok.nsmallest(6).index.tolist()
    dear = ok.nlargest(4).index.tolist()

    day = trading_day(df.index)
    d = df.assign(_d=day).groupby("_d").agg(high=("high", "max"), low=("low", "min"))
    d["range"] = (d["high"] - d["low"]) / inst.pip
    wd = pd.to_datetime(pd.Series(d.index)).dt.weekday.values
    by_wd = pd.Series(d["range"].values, index=wd).groupby(level=0).median()

    a15 = (atr(df) / inst.pip).dropna()
    out = {
        "symbol": inst.symbol, "name": inst.name, "pip": inst.pip, "tz": tz,
        "spread_source": spread_src,
        "atr_m15_median_pips": round(float(a15.median()), 1),
        "spread_vs_atr_m15": round(float(inst.spread_pips / a15.median()), 3),
        "adr20_pips": round(float(d["range"].tail(20).median()), 1),
        "adr_1y_median_pips": round(float(d["range"].median()), 1),
        "range_by_weekday_pips": {WEEKDAYS_TH[int(k)]: round(float(v), 1) for k, v in by_wd.items()},
        "by_hour_local": by_hour,
        "cheapest_hours_local": sorted(int(x) for x in cheap),
        "most_expensive_hours_local": sorted(int(x) for x in dear),
        "usd_exposure_if_buy": {1: "long USD", -1: "short USD", 0: "ไม่มี USD"}[usd_sign(inst.symbol)],
    }
    if others:
        r0 = np.log(h["close"]).diff()
        r0 = r0[r0.index >= r0.index.max() - pd.Timedelta(days=90)]
        corr = {}
        for s, odf in others.items():
            if s == inst.symbol or odf is None or odf.empty:
                continue
            oh = odf.resample("1h").agg({"close": "last"}).dropna()
            r1 = np.log(oh["close"]).diff()
            j = pd.concat([r0, r1], axis=1, join="inner").dropna()
            if len(j) > 200:
                corr[s] = round(float(j.corr().iloc[0, 1]), 2)
        out["corr_h1_90d"] = corr
    return out
