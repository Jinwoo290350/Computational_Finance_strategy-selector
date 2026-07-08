"""Vol-regime overlay: ปิด signal ของ strategy อื่นเมื่อตลาดอยู่ในภาวะ stress

เกณฑ์: VIX term structure backwardation (mkt_term_ratio < threshold)
นี่คือกลไก "regime เลือกว่า strategy ไหนได้รัน" ตัวแรก — สะพานไปสู่ meta-model
"""

from __future__ import annotations

import pandas as pd

from cfl.strategies.base import Strategy


class VolRegimeFilter(Strategy):
    name = "vol_regime_filter"
    param_grid = {
        "min_term_ratio": [1.0, 0.95, 1.05],
    }

    def __init__(self, base_strategy: Strategy, **params):
        super().__init__(**params)
        self.base_strategy = base_strategy
        self.name = f"vol_filter({base_strategy.name})"

    def generate_signals(self, ohlcv: pd.DataFrame,
                         features: pd.DataFrame | None = None) -> pd.Series:
        sig = self.base_strategy.generate_signals(ohlcv, features)
        if features is None or "mkt_term_ratio" not in features.columns:
            return sig  # ไม่มีข้อมูล regime → passthrough (อย่าเงียบ: log ที่ adapter)
        ok = features["mkt_term_ratio"].reindex(sig.index).ffill() >= self.params["min_term_ratio"]
        return sig * ok.astype(float)
