"""กลยุทธ์ระยะสั้น M15 สำหรับ FX/ทอง — แต่ละตัวคืน engine.Setup

ทุกตัวใช้ข้อมูลถึง close ของ bar t เท่านั้น (tests/test_fx.py มี mutation test กัน look-ahead)
param_grid เล็กโดยตั้งใจ (≤4 combos) — ลองเยอะ = overfit; ค่าแรกของแต่ละ list = default
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from cfl.fx.engine import Setup

LDN, NYC = "Europe/London", "America/New_York"


# ------------------------------------------------------------------ indicators
def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
                   axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def local_clock(idx: pd.DatetimeIndex, tz: str) -> tuple[np.ndarray, np.ndarray]:
    """(วันที่ท้องถิ่น, นาทีของวัน) ของแต่ละ bar"""
    t = idx.tz_convert(tz)
    return np.asarray(t.date), np.asarray(t.hour * 60 + t.minute)


def weekend_exit(idx: pd.DatetimeIndex) -> pd.Series:
    """ปิดทุกไม้ก่อนตลาดปิดศุกร์ (16:00 NY เป็นต้นไป) — กัน gap วันจันทร์"""
    ny = idx.tz_convert(NYC)
    return pd.Series((ny.weekday == 4) & (ny.hour >= 16), index=idx)


def first_per_day(raw: pd.Series, day: np.ndarray) -> pd.Series:
    trig = raw != 0
    cnt = trig.astype(int).groupby(day).cumsum()
    return raw.where(trig & (cnt == 1), 0)


def range_breakout(df: pd.DataFrame, tz: str, range_start: int, range_end: int,
                   trade_end: int, flat_at: int, buffer_atr: float) -> tuple[pd.Series, pd.Series, pd.Series]:
    """กรอบ [range_start, range_end) นาทีท้องถิ่น → เบรกใน [range_end, trade_end) → ปิดที่ flat_at"""
    day, m = local_clock(df.index, tz)
    a = atr(df)
    in_rng = (m >= range_start) & (m < range_end)
    hi = df["high"].where(in_rng).groupby(day).cummax().groupby(day).ffill()
    lo = df["low"].where(in_rng).groupby(day).cummin().groupby(day).ffill()
    window = pd.Series((m >= range_end) & (m < trade_end), index=df.index)
    long = window & (df["close"] > hi + buffer_atr * a)
    short = window & (df["close"] < lo - buffer_atr * a)
    raw = long.astype(int) - short.astype(int)
    sig = first_per_day(raw, day)
    mid = (hi + lo) / 2
    sl = (df["close"] - mid).abs().clip(lower=0.5 * a, upper=3 * a)   # SL ที่กลางกรอบ
    exit_mask = pd.Series(m >= flat_at, index=df.index)
    return sig, sl, exit_mask


# ------------------------------------------------------------------ strategies
@dataclass
class FxStrategy:
    key: str
    label: str
    style: str
    how_to: str                      # อธิบายวิธีเล่นแบบคน
    param_grid: dict[str, list]
    build: Callable[..., Setup]
    sessions_hint: str = ""
    grid: list[dict] = field(init=False)

    def __post_init__(self):
        keys = list(self.param_grid)
        combos = [{}]
        for k in keys:
            combos = [{**c, k: v} for c in combos for v in self.param_grid[k]]
        self.grid = combos

    def setup(self, df: pd.DataFrame, **params) -> Setup:
        p = {k: v[0] for k, v in self.param_grid.items()} | params
        s = self.build(df, **p)
        we = weekend_exit(df.index)
        s.exit_mask = we if s.exit_mask is None else (s.exit_mask | we)
        return s


def _asian_breakout(df, tp_r, buffer_atr):
    sig, sl, ex = range_breakout(df, LDN, 0, 7 * 60, 11 * 60, 16 * 60, buffer_atr)
    return Setup(sig, sl, tp_r=tp_r, max_bars=40, exit_mask=ex)


def _ny_orb(df, tp_r, range_min):
    sig, sl, ex = range_breakout(df, NYC, 8 * 60, 8 * 60 + range_min, 12 * 60, 16 * 60, 0.0)
    return Setup(sig, sl, tp_r=tp_r, max_bars=32, exit_mask=ex)


def _active_hours(idx) -> pd.Series:
    _, m = local_clock(idx, LDN)
    return pd.Series((m >= 7 * 60) & (m < 20 * 60), index=idx)


def _ema_pullback(df, tp_r, sl_atr):
    c = df["close"]
    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
    r, a = rsi(c), atr(df)
    up = (e50 > e200) & (c > e200)
    dn = (e50 < e200) & (c < e200)
    long = up & (df["low"] <= e20) & (c > e20) & (c > df["open"]) & (r > 50)
    short = dn & (df["high"] >= e20) & (c < e20) & (c < df["open"]) & (r < 50)
    sig = (long.astype(int) - short.astype(int)).where(_active_hours(df.index), 0)
    return Setup(sig, sl_atr * a, tp_r=tp_r, max_bars=48)


def _bb_reversion(df, bb_std, asia_only):
    c = df["close"]
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    lo, hi = mid - bb_std * sd, mid + bb_std * sd
    r = rsi(c)
    long = (c.shift(1) < lo.shift(1)) & (c > lo) & (r < 40)
    short = (c.shift(1) > hi.shift(1)) & (c < hi) & (r > 60)
    sig = long.astype(int) - short.astype(int)
    if asia_only:
        _, m = local_clock(df.index, LDN)
        sig = sig.where(pd.Series(m < 7 * 60, index=df.index), 0)
    return Setup(sig, 1.5 * atr(df), tp_r=1.0, max_bars=16)


def _donchian(df, n, tp_r):
    hh = df["high"].rolling(n).max().shift(1)
    ll = df["low"].rolling(n).min().shift(1)
    c = df["close"]
    long = (c > hh) & (c.shift(1) <= hh.shift(1))
    short = (c < ll) & (c.shift(1) >= ll.shift(1))
    sig = (long.astype(int) - short.astype(int)).where(_active_hours(df.index), 0)
    return Setup(sig, 1.5 * atr(df), tp_r=tp_r, max_bars=32)


def supertrend_dir(df: pd.DataFrame, period: int, mult: float) -> tuple[pd.Series, pd.Series]:
    a = atr(df, period).to_numpy()
    h, lo, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    hl2 = (h + lo) / 2
    ub, lb = hl2 + mult * a, hl2 - mult * a
    n = len(c)
    fu, fl, d, line = ub.copy(), lb.copy(), np.ones(n), np.full(n, np.nan)
    for i in range(1, n):
        if np.isnan(a[i]):
            continue
        fu[i] = ub[i] if (np.isnan(fu[i - 1]) or ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (np.isnan(fl[i - 1]) or lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if d[i - 1] == 1:
            d[i] = -1 if c[i] < fl[i] else 1
        else:
            d[i] = 1 if c[i] > fu[i] else -1
        line[i] = fl[i] if d[i] == 1 else fu[i]
    return pd.Series(d, index=df.index), pd.Series(line, index=df.index)


def _supertrend(df, mult, tp_r):
    d, line = supertrend_dir(df, 10, mult)
    flip = d.diff().fillna(0) != 0
    sig = d.where(flip, 0).astype(int).where(_active_hours(df.index), 0)
    a = atr(df)
    sl = (df["close"] - line).abs().clip(lower=0.5 * a, upper=3 * a)
    return Setup(sig, sl, tp_r=tp_r, max_bars=96, exit_on_reverse=True)


STRATEGIES: dict[str, FxStrategy] = {s.key: s for s in [
    FxStrategy(
        "asian_breakout", "Asian Range Breakout", "breakout",
        "ตีกรอบสูง-ต่ำช่วงเอเชีย (07:00–14:00 ไทยหน้าหนาว) → ลอนดอนเปิดแล้วแท่ง M15 ปิดหลุดกรอบ "
        "ให้เข้าตามทาง 1 ไม้/วัน, SL กลางกรอบ, TP = R เท่าของ SL, ไม่โดนอะไรปิดก่อนลอนดอน 16:00",
        {"tp_r": [1.5, 2.0], "buffer_atr": [0.0, 0.2]}, _asian_breakout, "London open"),
    FxStrategy(
        "ny_orb", "NY Opening Range Breakout", "breakout",
        "ใช้กรอบ 08:00 NY + 30/60 นาทีแรก (ครอบข่าว 08:30) → เบรกกรอบแล้วเข้าตามทาง 1 ไม้/วัน "
        "ถึงเที่ยง NY, SL กลางกรอบ, ปิดก่อน 16:00 NY",
        {"tp_r": [1.5, 2.0], "range_min": [60, 30]}, _ny_orb, "New York open"),
    FxStrategy(
        "ema_pullback", "EMA Trend Pullback", "trend",
        "เทรนด์ขึ้น = EMA50 > EMA200 → รอราคาย่อลงแตะ EMA20 แล้วปิดแท่งเขียวกลับเหนือ EMA20 (RSI>50) "
        "ค่อยเข้า Buy; ขาลงกลับด้าน, SL = ATR × k",
        {"tp_r": [2.0, 1.5], "sl_atr": [1.5, 2.0]}, _ema_pullback, "London/NY"),
    FxStrategy(
        "bb_reversion", "Bollinger Mean Reversion", "mean_reversion",
        "ราคาหลุดขอบ Bollinger แล้วปิดกลับเข้ามาใน band + RSI สุดโต่ง → สวนกลับหาค่าเฉลี่ย "
        "TP 1R สั้นๆ ถือไม่เกิน 4 ชม. เหมาะตลาดแกว่งในกรอบ",
        {"bb_std": [2.0, 2.5], "asia_only": [True, False]}, _bb_reversion, "Asia (กรอบแคบ)"),
    FxStrategy(
        "donchian", "Donchian Breakout", "breakout",
        "ราคาปิดทะลุจุดสูงสุด/ต่ำสุดของ N แท่งล่าสุด → เข้าตามโมเมนตัม, SL 1.5 ATR",
        {"n": [48, 20], "tp_r": [2.0, 3.0]}, _donchian, "London/NY"),
    FxStrategy(
        "supertrend", "Supertrend Flip", "trend",
        "Supertrend(10, mult) กลับสี → เข้าตามสีใหม่, SL ที่เส้น Supertrend, "
        "กลับสีอีกครั้งก็ปิด/กลับฝั่ง",
        {"mult": [3.0, 2.0], "tp_r": [2.0, 3.0]}, _supertrend, "London/NY"),
]}
