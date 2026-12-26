"""ความผันผวนตามเวลา — "ชั่วโมงนี้ของวันนี้ปกติวิ่งกี่ pips" + ตอนนี้ร้อนแค่ไหนเทียบอดีต"""

from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from cfl.fx.instruments import Instrument
from cfl.fx.strategies import atr

NY = ZoneInfo("America/New_York")
WEEKDAYS_TH = ["จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา."]


def hourly(df: pd.DataFrame, inst: Instrument) -> pd.DataFrame:
    h = df.resample("1h").agg({"open": "first", "high": "max", "low": "min",
                               "close": "last"}).dropna()
    h["range_pips"] = (h["high"] - h["low"]) / inst.pip
    return h


def trading_day(idx: pd.DatetimeIndex) -> np.ndarray:
    """วันเทรด FX เริ่ม 17:00 NY (NY+7h = เที่ยงคืน)"""
    return np.asarray((idx.tz_convert(NY) + pd.Timedelta(hours=7)).date)


def profile(df: pd.DataFrame, inst: Instrument, tz: str, lookback_days: int = 365) -> pd.DataFrame:
    """median range (pips) ต่อชั่วโมง: index = วันในสัปดาห์ (เวลา tz), columns = ชั่วโมง 0–23"""
    h = hourly(df, inst)
    h = h[h.index >= h.index.max() - pd.Timedelta(days=lookback_days)]
    loc = h.index.tz_convert(tz)
    t = h.groupby([loc.weekday, loc.hour])["range_pips"].median().unstack()
    return t.reindex(index=range(7), columns=range(24))


def current(df: pd.DataFrame, inst: Instrument, tz: str, now: pd.Timestamp) -> dict:
    h = hourly(df, inst)
    a = atr(h, 14) / inst.pip
    last_year = a[a.index >= a.index.max() - pd.Timedelta(days=365)].dropna()
    atr_now = float(a.iloc[-1])
    pct = float((last_year < atr_now).mean() * 100) if len(last_year) else np.nan

    prof = profile(df, inst, tz)
    loc = now.tz_convert(tz)
    expected = prof.loc[loc.weekday(), loc.hour] if loc.weekday() in prof.index else np.nan

    day = trading_day(df.index)
    d = df.assign(_d=day).groupby("_d").agg(high=("high", "max"), low=("low", "min"))
    d["range"] = (d["high"] - d["low"]) / inst.pip
    today_key = trading_day(pd.DatetimeIndex([now]))[0]
    today = float(d.loc[today_key, "range"]) if today_key in d.index else np.nan
    adr = float(d.loc[d.index < today_key, "range"].tail(20).median())
    return {
        "atr_h1_pips": atr_now,
        "atr_pct": pct,
        "expected_hour_pips": float(expected) if pd.notna(expected) else np.nan,
        "today_range_pips": today,
        "adr20_pips": adr,
        "adr_used": today / adr if adr and pd.notna(today) else np.nan,
    }
