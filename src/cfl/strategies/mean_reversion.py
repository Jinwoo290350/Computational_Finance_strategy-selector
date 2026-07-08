"""Short-horizon mean reversion (Connors-style): RSI(2) ต่ำมาก → long, ออกเมื่อ close > SMA(5)"""

from __future__ import annotations

import pandas as pd

from cfl.features.technicals import rsi
from cfl.strategies.base import Strategy, state_from_entries_exits


class MeanReversion(Strategy):
    name = "mean_reversion"
    param_grid = {
        "rsi_period": [2, 3, 4],
        "entry_level": [10, 5, 15, 20],
        "exit_ma": [5, 3, 10],
    }

    def generate_signals(self, ohlcv: pd.DataFrame,
                         features: pd.DataFrame | None = None) -> pd.Series:
        close = ohlcv["close"]
        entries = rsi(close, self.params["rsi_period"]) < self.params["entry_level"]
        exits = close > close.rolling(self.params["exit_ma"]).mean()
        return state_from_entries_exits(entries, exits)
