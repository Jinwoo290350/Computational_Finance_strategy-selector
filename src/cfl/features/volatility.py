"""Volatility features — prefix vol_ (annualized ด้วย sqrt(252))"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cfl.features.base import register

ANN = np.sqrt(252.0)


@register("volatility")
def compute(ohlcv: pd.DataFrame, aux: dict) -> pd.DataFrame:
    o, h, l, c = (ohlcv[k] for k in ["open", "high", "low", "close"])
    r = np.log(c).diff()
    out = {}
    out["vol_rv_20d"] = r.rolling(20).std() * ANN
    out["vol_rv_60d"] = r.rolling(60).std() * ANN
    # Parkinson: ใช้ range H/L — ประสิทธิภาพสูงกว่า close-to-close ที่ window เท่ากัน
    hl2 = np.log(h / l) ** 2
    out["vol_parkinson_20d"] = np.sqrt(hl2.rolling(20).mean() / (4 * np.log(2))) * ANN
    # Garman-Klass: ใช้ทั้ง OHLC
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    out["vol_gk_20d"] = np.sqrt(gk.rolling(20).mean().clip(lower=0)) * ANN
    # ATR(14) แบบ Wilder / ราคา — เทียบข้าม symbol ได้
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    out["vol_atr_pct"] = tr.ewm(alpha=1 / 14, adjust=False).mean() / c
    out["vol_of_vol"] = out["vol_rv_20d"].rolling(60).std()
    return pd.DataFrame(out, index=ohlcv.index)
