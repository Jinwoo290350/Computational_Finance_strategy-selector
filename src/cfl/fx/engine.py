"""Backtest ระยะสั้นแบบ trade-by-trade: long/short + SL/TP + time exit + บังคับปิดตาม session

กติกา (เหมือน adapter เดิม — strategy ห้าม shift เอง):
- signal ณ close ของ bar t → เข้าที่ open ของ bar t+1
- SL/TP เช็กด้วย high/low ของทุก bar ตั้งแต่ bar ที่เข้า; ถ้าแตะทั้งคู่ใน bar เดียว = นับว่าโดน SL (conservative)
- gap ข้าม SL/TP → ปิดที่ open ของ bar นั้น
- exit_mask[t] = True → ปิดที่ close ของ t (ใช้ปิดสิ้น session / ก่อนวันหยุด)
- ต้นทุน = spread round-trip (หน่วยราคา) หักเป็น R: cost_R = spread / sl_dist

ผลเป็น R-multiple (1R = ระยะ SL) → ไม่ขึ้นกับขนาดบัญชี; แปลงเป็น % ด้วย risk_per_trade ทีหลัง
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Setup:
    """สิ่งที่ strategy ส่งให้ engine (ทุก Series ต้อง index เดียวกับ ohlc)"""
    signal: pd.Series                 # -1 / 0 / +1 ณ close ของ bar
    sl_dist: pd.Series                # ระยะ SL (หน่วยราคา, > 0)
    tp_r: float = 2.0                 # TP = tp_r × sl_dist
    max_bars: int = 96                # ถือไม่เกินกี่ bar
    exit_mask: pd.Series | None = None
    exit_on_reverse: bool = False     # signal ฝั่งตรงข้าม → ปิดที่ open bar ถัดไป


TRADE_COLS = ["entry_time", "exit_time", "side", "entry", "exit", "sl", "tp",
              "sl_dist", "r_gross", "cost_r", "r", "bars", "reason"]


def run(ohlc: pd.DataFrame, setup: Setup, spread: float) -> tuple[pd.DataFrame, dict | None]:
    """คืน (trades, open_position) — open_position = ไม้ที่ยังถืออยู่ตอนข้อมูลจบ (หรือ None)"""
    o = ohlc["open"].to_numpy(float)
    h = ohlc["high"].to_numpy(float)
    lo = ohlc["low"].to_numpy(float)
    c = ohlc["close"].to_numpy(float)
    idx = ohlc.index
    sig = setup.signal.reindex(idx).fillna(0).to_numpy(float)
    sld = setup.sl_dist.reindex(idx).to_numpy(float)
    xm = (setup.exit_mask.reindex(idx).fillna(False).to_numpy(bool)
          if setup.exit_mask is not None else np.zeros(len(idx), bool))
    n = len(idx)

    trades = []
    side = 0
    entry = stop = target = dist = 0.0
    ei = 0
    pending = 0          # ทิศที่จะเข้าที่ open ของ bar นี้
    pend_dist = 0.0
    exit_next = False    # ปิดที่ open ของ bar นี้ (จาก reverse signal)

    def close_trade(j: int, px: float, reason: str) -> None:
        g = side * (px - entry) / dist
        cr = spread / dist
        trades.append((idx[ei], idx[j], side, entry, px, stop, target, dist,
                       g, cr, g - cr, j - ei + 1, reason))

    for j in range(n):
        if side != 0 and exit_next:
            close_trade(j, o[j], "reverse")
            side, exit_next = 0, False
        if side == 0 and pending != 0:
            side, dist, ei = pending, pend_dist, j
            entry = o[j]
            stop = entry - side * dist
            target = entry + side * setup.tp_r * dist
        pending = 0

        if side != 0:
            if side > 0:
                hit_sl, hit_tp = lo[j] <= stop, h[j] >= target
                gap_sl, gap_tp = o[j] <= stop, o[j] >= target
            else:
                hit_sl, hit_tp = h[j] >= stop, lo[j] <= target
                gap_sl, gap_tp = o[j] >= stop, o[j] <= target
            if gap_sl or gap_tp:
                close_trade(j, o[j], "gap_sl" if gap_sl else "gap_tp")
                side = 0
            elif hit_sl:
                close_trade(j, stop, "sl")
                side = 0
            elif hit_tp:
                close_trade(j, target, "tp")
                side = 0
            elif xm[j]:
                close_trade(j, c[j], "session")
                side = 0
            elif j - ei + 1 >= setup.max_bars:
                close_trade(j, c[j], "time")
                side = 0
            elif setup.exit_on_reverse and sig[j] == -side:
                exit_next = True

        if side == 0 and sig[j] != 0 and not xm[j] and sld[j] > 0 and j + 1 < n:
            pending, pend_dist = int(np.sign(sig[j])), sld[j]
        elif side == 0 and sig[j] != 0 and j + 1 == n and sld[j] > 0:
            # signal บน bar สุดท้าย = setup ที่ "รอเข้า" ตอนนี้
            return _frame(trades), {"status": "signal", "side": int(np.sign(sig[j])),
                                    "time": idx[j], "ref": c[j], "sl_dist": sld[j],
                                    "tp_r": setup.tp_r}

    open_pos = None
    if side != 0:
        open_pos = {"status": "open", "side": side, "time": idx[ei], "entry": entry,
                    "sl": stop, "tp": target, "sl_dist": dist,
                    "r_now": side * (c[-1] - entry) / dist}
    return _frame(trades), open_pos


def _frame(trades: list) -> pd.DataFrame:
    return pd.DataFrame(trades, columns=TRADE_COLS)


def stats(trades: pd.DataFrame) -> dict:
    """สถิติจาก R-multiple สุทธิ"""
    n = len(trades)
    if n == 0:
        return {"n": 0, "win_rate": np.nan, "pf": np.nan, "exp_r": np.nan, "total_r": 0.0,
                "t_stat": np.nan, "max_dd_r": 0.0, "avg_bars": np.nan, "per_week": 0.0}
    r = trades["r"].to_numpy()
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    eq = np.cumsum(r)
    dd = float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min())
    sd = r.std(ddof=1) if n > 1 else 0.0
    span_w = max((trades["exit_time"].max() - trades["entry_time"].min()).days / 7, 1)
    return {
        "n": n,
        "win_rate": float((r > 0).mean()),
        "pf": float(wins / losses) if losses > 0 else np.inf,
        "exp_r": float(r.mean()),
        "total_r": float(r.sum()),
        "t_stat": float(r.mean() / sd * np.sqrt(n)) if sd > 0 else np.nan,
        "max_dd_r": min(dd, 0.0),
        "avg_bars": float(trades["bars"].mean()),
        "per_week": n / span_w,
    }
