"""RegimeSelector v2 — meta-strategy: regime ตัดสินว่าใช้ strategy ไหน

กติกา ณ วัน t:
1. ดู regime state ของวัน t (HMM filtered — ไม่มีอนาคต)
2. คะแนนของ base แต่ละตัว = per-regime Sharpe (expanding ถึง t-1 เท่านั้น:
   cumsum/cumsum² หักวันนี้ออก) เฉพาะวันที่อยู่ใน regime เดียวกับวันนี้
3. เลือกตัวที่ Sharpe สูงสุดและ > 0 — ไม่มีตัวไหนผ่าน (หรือประวัติ < min_obs) → เงินสด
4. hysteresis: สลับ "ตัวที่ตาม" ได้ต่อเมื่อถือตัวเดิมมาแล้ว ≥ min_hold วัน
   (ลด churn รายวันของ v1 ที่โดน cost กัด) — signal ของตัวที่ถูกเลือกยังเข้า/ออก
   ตาม logic ของมันเองได้อิสระ

base strategies ใช้ param default คงที่ — selector เรียนรู้แค่ "เลือกตัวไหน"
เพื่อให้ n_trials ต่ำ (grid 4) และ DSR ซื่อสัตย์

v1 (expanding mean, ไม่มี hysteresis): OOS SPY 0.37 / QQQ 0.65 — ดู research/decisions.md
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from cfl.strategies.base import Strategy
from cfl.strategies.breakout import Breakout
from cfl.strategies.mean_reversion import MeanReversion
from cfl.strategies.momentum import Momentum
from cfl.strategies.vol_regime_filter import VolRegimeFilter

log = logging.getLogger(__name__)


def default_bases() -> list[Strategy]:
    """4 base ให้เลือก: 3 ตัวดิบ + vol_filter(momentum) ที่พิสูจน์แล้วว่าอึดใน turbulent

    ถ้า features ไม่มี mkt_term_ratio ตัว filter จะ passthrough = ซ้ำกับ momentum
    (tie → argmax เลือกตัวแรก = deterministic, ไม่มีผลข้างเคียง)
    """
    return [Momentum(), MeanReversion(), Breakout(), VolRegimeFilter(Momentum())]


class RegimeSelector(Strategy):
    name = "regime_selector"
    param_grid = {
        "min_obs": [40, 80],    # วันขั้นต่ำใน regime นั้นก่อนกล้าตัดสิน
        "min_hold": [5, 21],    # hysteresis: ถือตัวเดิมอย่างน้อยกี่วันก่อนสลับได้
    }

    def __init__(self, bases: list[Strategy] | None = None, **params):
        super().__init__(**params)
        self.bases = bases if bases is not None else default_bases()

    def _regime_sharpe(self, ret: pd.Series, state: pd.Series, min_obs: int) -> pd.Series:
        """per-regime Sharpe (per-period) ณ วัน t จากข้อมูลถึง t-1 — vectorized"""
        df = pd.DataFrame({"ret": ret, "ret2": ret**2, "st": state})
        mask = df["st"].notna()
        g = df.loc[mask].groupby("st")
        cnt = g.cumcount()
        s1 = g["ret"].cumsum() - df.loc[mask, "ret"]      # sum ถึง t-1
        s2 = g["ret2"].cumsum() - df.loc[mask, "ret2"]
        mean = s1 / cnt
        var = (s2 / cnt - mean**2).clip(lower=0.0)
        std = np.sqrt(var)
        # std=0 (returns คงที่ — เกิดได้ใน synthetic data): เครื่องหมายของ mean ตัดสิน
        score = np.where(std > 0, mean / std,
                         np.where(mean > 0, np.inf, -np.inf))
        return pd.Series(score, index=df.index[mask]).where(cnt >= min_obs).reindex(ret.index)

    def generate_signals(self, ohlcv: pd.DataFrame,
                         features: pd.DataFrame | None = None) -> pd.Series:
        return self._select(ohlcv, features)[0]

    def explain_last(self, ohlcv: pd.DataFrame,
                     features: pd.DataFrame | None = None) -> dict:
        """การตัดสินใจ ณ bar ล่าสุด — สำหรับ daily workflow (scripts.today)"""
        chosen, choice, score_df, sig_df, state = self._select(ohlcv, features)
        i = len(chosen) - 1
        names = list(score_df.columns) if score_df is not None else []
        picked = names[choice[i]] if choice is not None and choice[i] >= 0 else "cash"
        return {
            "date": chosen.index[i],
            "regime_state": None if state is None else state.iloc[i],
            "chosen_base": picked,
            "target_position": float(chosen.iloc[i]),
            "scores": {} if score_df is None else {
                n: (None if not np.isfinite(v) else round(float(v), 3))
                for n, v in score_df.iloc[i].items()},
            "base_signals": {} if sig_df is None else
                {n: float(v) for n, v in sig_df.iloc[i].items()},
        }

    def _select(self, ohlcv: pd.DataFrame, features: pd.DataFrame | None):
        idx = ohlcv.index
        if features is None or "regime_state" not in features.columns:
            log.warning("%s: no regime_state in features — flat ทั้งเส้น "
                        "(รัน fit_regimes ก่อน และให้ script ผูก label เข้า features)", self.name)
            return pd.Series(0.0, index=idx), None, None, None, None

        state = features["regime_state"].reindex(idx).ffill()
        close_ret = ohlcv["close"].pct_change().fillna(0.0)
        min_obs = self.params["min_obs"]
        min_hold = self.params["min_hold"]

        scores, signals = {}, {}
        for base in self.bases:
            sig = base.generate_signals(ohlcv, features)
            ret = sig.shift(1).fillna(0.0) * close_ret    # ผลตอบแทนรายวันของ base (gross)
            scores[base.name] = self._regime_sharpe(ret, state, min_obs)
            signals[base.name] = sig

        score_df = pd.DataFrame(scores).fillna(-np.inf)
        sig_df = pd.DataFrame(signals)
        score_arr = score_df.to_numpy()
        sig_arr = sig_df.to_numpy()
        best_idx = score_arr.argmax(axis=1)
        best_val = score_arr.max(axis=1)
        target = np.where(best_val > 0, best_idx, -1)     # -1 = เงินสด

        # hysteresis state machine: สลับได้ต่อเมื่อถือตัวเดิม ≥ min_hold วัน
        n = len(idx)
        choice = np.empty(n, dtype=int)
        current, hold = -1, min_hold                       # เริ่มจากเงินสด สลับได้ทันที
        for i in range(n):
            if target[i] != current and hold >= min_hold:
                current, hold = int(target[i]), 0
            else:
                hold += 1
            choice[i] = current

        rows = np.arange(n)
        chosen = np.where(choice >= 0, sig_arr[rows, np.clip(choice, 0, None)], 0.0)
        return pd.Series(chosen, index=idx), choice, score_df, sig_df, state
