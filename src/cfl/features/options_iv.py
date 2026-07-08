"""Options-implied + market-wide vol features — prefix opt_ / mkt_

- ต่อ symbol: IV, IV rank/percentile (252d), IV−HV spread (จาก data/aux/iv/)
- ระดับตลาด: VIX, term structure, SKEW (จาก data/aux/vix.parquet — ค่าเดียวกันทุก symbol)
join ด้วย reindex + ffill เท่านั้น (อดีต → ปัจจุบัน, ไม่มี bfill)
คอลัมน์เหล่านี้เป็น optional: ถ้าไฟล์ aux ไม่มี จะไม่ใส่คอลัมน์ (checklist ข้อ 10)
"""

from __future__ import annotations

import pandas as pd

from cfl.features.base import register


def _align(series: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    s = series.copy()
    s.index = pd.to_datetime(s.index, utc=True).normalize()
    idx = index.normalize()
    return s.reindex(idx.union(s.index)).ffill().reindex(idx).set_axis(index)


@register("options_iv")
def compute(ohlcv: pd.DataFrame, aux: dict) -> pd.DataFrame:
    out = {}
    iv_df = aux.get("iv")
    if iv_df is not None and "iv" in iv_df.columns:
        iv = _align(iv_df["iv"], ohlcv.index)
        out["opt_iv"] = iv
        lo, hi = iv.rolling(252).min(), iv.rolling(252).max()
        out["opt_iv_rank"] = (iv - lo) / (hi - lo)
        out["opt_iv_pctile"] = iv.rolling(252).rank(pct=True)
        if "iv_hv_spread" in iv_df.columns:
            out["opt_iv_hv_spread"] = _align(iv_df["iv_hv_spread"], ohlcv.index)

    vol = aux.get("vol_indices")
    if vol is not None:
        for col, name in [("vix", "mkt_vix"), ("term_ratio", "mkt_term_ratio"),
                          ("skew", "mkt_skew")]:
            if col in vol.columns:
                out[name] = _align(vol[col], ohlcv.index)

    return pd.DataFrame(out, index=ohlcv.index)
