"""Technical indicators — prefix tech_ (pandas ล้วน ไม่พึ่ง talib)

ชุด indicator เดียวกับ QuantAgent_Myway/graph_util.py TechnicalTools
ค่าที่เป็นราคา (MACD) normalize ด้วย close เพื่อเทียบข้าม symbol ได้
"""

from __future__ import annotations

import pandas as pd

from cfl.features.base import register


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()   # Wilder smoothing
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss
    return 100 - 100 / (1 + rs)


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window).mean()


@register("technicals")
def compute(ohlcv: pd.DataFrame, aux: dict) -> pd.DataFrame:
    h, l, c = ohlcv["high"], ohlcv["low"], ohlcv["close"]
    out = {}
    out["tech_rsi_14"] = rsi(c, 14)
    out["tech_rsi_2"] = rsi(c, 2)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["tech_macd_pct"] = macd / c
    out["tech_macd_hist_pct"] = (macd - signal) / c

    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    k = 100 * (c - lo14) / (hi14 - lo14)
    out["tech_stoch_k"] = k
    out["tech_stoch_d"] = k.rolling(3).mean()
    out["tech_williams_r"] = -100 * (hi14 - c) / (hi14 - lo14)
    out["tech_roc_10"] = c.pct_change(10) * 100

    sma50, sma200 = sma(c, 50), sma(c, 200)
    out["tech_close_sma50"] = c / sma50
    out["tech_sma50_sma200"] = sma50 / sma200
    return pd.DataFrame(out, index=ohlcv.index)
