"""Time-series momentum: long เมื่อ return ช่วง lookback เป็นบวก และ close > SMA"""

from __future__ import annotations

import pandas as pd

from cfl.strategies.base import Strategy


class Momentum(Strategy):
    name = "momentum"
    param_grid = {
        "lookback": [126, 63, 189, 252],
        "ma_window": [200, 100, 150],
    }

    def generate_signals(self, ohlcv: pd.DataFrame,
                         features: pd.DataFrame | None = None) -> pd.Series:
        close = ohlcv["close"]
        mom_ok = close.pct_change(self.params["lookback"]) > 0
        trend_ok = close > close.rolling(self.params["ma_window"]).mean()
        return (mom_ok & trend_ok).astype(float)
