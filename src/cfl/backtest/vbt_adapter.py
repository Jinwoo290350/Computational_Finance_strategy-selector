"""signal Series → vectorbt Portfolio

Execution convention (checklist ข้อ 2): signal ณ close ของ t → shift 1 bar →
เข้า/ออกที่ open ของ t+1 — adapter จัดการเอง strategy ห้าม shift
"""

from __future__ import annotations

import logging

import pandas as pd
import vectorbt as vbt

from cfl.backtest.costs import CostModel
from cfl.strategies.base import Strategy

log = logging.getLogger(__name__)


def run(strategy: Strategy, ohlcv: pd.DataFrame,
        features: pd.DataFrame | None = None,
        costs: CostModel | None = None,
        init_cash: float = 100_000) -> vbt.Portfolio:
    sig = strategy.generate_signals(ohlcv, features)
    if sig.abs().sum() == 0:
        log.warning("%s: signal ว่างทั้งเส้น (ไม่มี trade)", strategy)
    return run_signal(sig, ohlcv, costs=costs, init_cash=init_cash)


def run_signal(sig: pd.Series, ohlcv: pd.DataFrame,
               costs: CostModel | None = None,
               init_cash: float = 100_000) -> vbt.Portfolio:
    """รัน portfolio จาก signal สำเร็จรูป (ใช้โดย walkforward ที่ gen signal พร้อม warmup เอง)"""
    sig = sig.reindex(ohlcv.index).fillna(0.0)
    pos = sig.shift(1).fillna(0.0) > 0  # มีผลที่ bar ถัดไป
    entries = pos & ~pos.shift(1, fill_value=False)
    exits = ~pos & pos.shift(1, fill_value=False)

    fees = costs.commission_pct if costs else 0.0
    slippage = costs.slippage_pct if costs else 0.0
    return vbt.Portfolio.from_signals(
        close=ohlcv["close"],
        entries=entries,
        exits=exits,
        price=ohlcv["open"],  # fill ที่ open ของ bar ที่ position มีผล
        fees=fees,
        slippage=slippage,
        init_cash=init_cash,
        freq="1D",
    )
