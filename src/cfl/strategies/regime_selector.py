"""RegimeSelector — meta-strategy ตัวแรก: regime ตัดสินว่าใช้ strategy ไหน

กติกา ณ วัน t:
1. ดู regime state ของวัน t (จาก features["regime_state"] — HMM แบบ filtered ไม่มีอนาคต)
2. คำนวณผลตอบแทนย้อนหลังของ base strategy แต่ละตัว เฉพาะวันที่อยู่ใน regime เดียวกัน
   ด้วย expanding mean ถึงวัน t-1 เท่านั้น (cumsum หักวันนี้ออก)
3. เลือก strategy ที่ mean สูงสุดและ > 0 แล้วใช้ signal ของมัน — ถ้าไม่มีตัวไหนเคย
   ทำเงินใน regime นี้ (หรือข้อมูลไม่พอ min_obs) → ถือเงินสด

base strategies ใช้ param default คงที่ — selector เรียนรู้แค่ "เลือกตัวไหน"
เพื่อให้ n_trials ต่ำและ DSR ซื่อสัตย์ (ไม่ sweep ทุกอย่างพร้อมกัน)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from cfl.strategies.base import Strategy
from cfl.strategies.breakout import Breakout
from cfl.strategies.mean_reversion import MeanReversion
from cfl.strategies.momentum import Momentum

log = logging.getLogger(__name__)


class RegimeSelector(Strategy):
    name = "regime_selector"
    param_grid = {
        "min_obs": [40, 80],   # จำนวนวันขั้นต่ำใน regime นั้นก่อนกล้าตัดสิน
    }

    def __init__(self, bases: list[Strategy] | None = None, **params):
        super().__init__(**params)
        self.bases = bases if bases is not None else [Momentum(), MeanReversion(), Breakout()]

    def generate_signals(self, ohlcv: pd.DataFrame,
                         features: pd.DataFrame | None = None) -> pd.Series:
        idx = ohlcv.index
        if features is None or "regime_state" not in features.columns:
            log.warning("%s: no regime_state in features — flat ทั้งเส้น "
                        "(รัน fit_regimes ก่อน และให้ script ผูก label เข้า features)", self.name)
            return pd.Series(0.0, index=idx)

        state = features["regime_state"].reindex(idx).ffill()
        close_ret = ohlcv["close"].pct_change().fillna(0.0)
        min_obs = self.params["min_obs"]

        scores: dict[str, pd.Series] = {}
        signals: dict[str, pd.Series] = {}
        for base in self.bases:
            sig = base.generate_signals(ohlcv, features)
            ret = sig.shift(1).fillna(0.0) * close_ret   # ผลตอบแทนรายวันของ base (gross)
            df = pd.DataFrame({"ret": ret, "st": state})
            mask = df["st"].notna()
            g = df.loc[mask].groupby("st")["ret"]
            cnt = g.cumcount()                            # obs ก่อนหน้าใน regime เดียวกัน
            prior_sum = g.cumsum() - df.loc[mask, "ret"]  # cumsum ไม่รวมวันนี้ → ถึง t-1
            mean_prior = (prior_sum / cnt).where(cnt >= min_obs)
            scores[base.name] = mean_prior.reindex(idx)
            signals[base.name] = sig

        score_df = pd.DataFrame(scores).fillna(-np.inf)
        best_name = score_df.idxmax(axis=1)
        best_score = score_df.max(axis=1)

        chosen = pd.Series(0.0, index=idx)
        usable = best_score > 0                           # ต้องเคยทำเงินจริงใน regime นี้
        sig_df = pd.DataFrame(signals)
        for name in sig_df.columns:
            m = usable & (best_name == name)
            chosen[m] = sig_df.loc[m, name]
        return chosen
