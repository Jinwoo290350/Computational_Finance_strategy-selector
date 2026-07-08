"""Donchian breakout: เข้าเมื่อทะลุ high สูงสุด entry_window, ออกเมื่อหลุด low ต่ำสุด exit_window

rolling max/min shift(1) — ไม่นับ bar ปัจจุบันเข้า channel (กัน self-trigger)
"""

from __future__ import annotations

import pandas as pd

from cfl.strategies.base import Strategy, state_from_entries_exits


class Breakout(Strategy):
    name = "breakout"
    param_grid = {
        "entry_window": [55, 20, 100],
        "exit_window": [20, 10, 50],
    }

    def generate_signals(self, ohlcv: pd.DataFrame,
                         features: pd.DataFrame | None = None) -> pd.Series:
        upper = ohlcv["high"].rolling(self.params["entry_window"]).max().shift(1)
        lower = ohlcv["low"].rolling(self.params["exit_window"]).min().shift(1)
        entries = ohlcv["close"] > upper
        exits = ohlcv["close"] < lower
        return state_from_entries_exits(entries, exits)
