"""Returns / momentum features — prefix mom_"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cfl.features.base import register

HORIZONS = [1, 5, 10, 21, 63, 126, 252]


@register("returns")
def compute(ohlcv: pd.DataFrame, aux: dict) -> pd.DataFrame:
    close = ohlcv["close"]
    logc = np.log(close)
    out = {}
    for h in HORIZONS:
        out[f"mom_ret_{h}d"] = logc.diff(h)
    # 12-1 momentum: return 252 วันโดยข้าม 21 วันล่าสุด (หนี short-term reversal)
    out["mom_12_1"] = logc.shift(21).diff(252 - 21)
    out["mom_dist_52w_high"] = close / close.rolling(252).max() - 1.0
    return pd.DataFrame(out, index=ohlcv.index)
