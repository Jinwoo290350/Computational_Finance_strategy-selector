"""HMM market regime บน SPY (daily log return + realized vol 20d)

ไม่อยู่ใน default feature registry โดยตั้งใจ — ต้อง fit เฉพาะ train window
(fit ทั้ง sample = leakage, checklist ข้อ 2)

การ label ใช้ expanding-window predict: state ณ วัน t มาจาก Viterbi บนข้อมูลถึง t
เท่านั้น (การ predict ทั้ง sequence ทีเดียวคือ smoothing = แอบเห็นอนาคตใน window)
states ถูก relabel เรียงตาม vol: 0 = สงบสุด ... n-1 = ผันผวนสุด
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

log = logging.getLogger(__name__)

N_STATES = 3


def observations(ohlcv: pd.DataFrame) -> pd.DataFrame:
    ret = np.log(ohlcv["close"]).diff()
    rv = ret.rolling(20).std() * np.sqrt(252)
    return pd.DataFrame({"ret": ret, "rv": rv}).dropna()


def fit(obs: pd.DataFrame, n_states: int = N_STATES, seed: int = 42) -> tuple[GaussianHMM, dict]:
    model = GaussianHMM(n_components=n_states, covariance_type="full",
                        n_iter=200, random_state=seed)
    model.fit(obs.to_numpy())
    # relabel ตาม vol (มิติ rv) ให้ state ตีความได้เสถียรข้าม fold
    vol_means = model.means_[:, 1]
    order = np.argsort(vol_means)
    mapping = {int(raw): int(new) for new, raw in enumerate(order)}
    return model, mapping


def label_filtered(model: GaussianHMM, mapping: dict, obs: pd.DataFrame,
                   label_from: pd.Timestamp) -> pd.Series:
    """state รายวันตั้งแต่ label_from — expanding window, ไม่มี look-ahead"""
    X = obs.to_numpy()
    idx = obs.index
    start = int(idx.searchsorted(label_from))
    states = {}
    for i in range(start, len(idx)):
        raw = int(model.predict(X[: i + 1])[-1])
        states[idx[i]] = mapping[raw]
    return pd.Series(states, name="state")
