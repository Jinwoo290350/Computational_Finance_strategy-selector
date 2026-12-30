"""kill tests: ไอเดียที่มี edge จริงต้องรอด, noise ต้องตาย, edge ที่อยู่ได้แค่แท่งเดียวต้องตายเมื่อเข้าช้า"""

import numpy as np
import pandas as pd

from cfl.fx import engine, robustness
from cfl.fx.engine import Setup


def _market(n=40_000, seed=1, edge_bars=8, drift=0.0, every=60):
    """random walk M15 + จุดสัญญาณทุก ~every แท่ง ที่หลังจากนั้นราคามี drift ขึ้น edge_bars แท่ง"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-02", periods=n, freq="15min", tz="UTC")
    step = rng.normal(0, 1.0, n)
    sig = np.zeros(n)
    pos = np.arange(50, n - edge_bars - 2, every) + rng.integers(0, every // 2, size=len(range(50, n - edge_bars - 2, every)))
    pos = pos[pos < n - edge_bars - 2]
    sig[pos] = 1
    for p in pos:
        step[p + 1:p + 1 + edge_bars] += drift
    close = 2000 + np.cumsum(step)
    opn = np.r_[close[0], close[:-1]]
    high = np.maximum(opn, close) + rng.uniform(0, 0.5, n)
    low = np.minimum(opn, close) - rng.uniform(0, 0.5, n)
    df = pd.DataFrame({"open": opn, "high": high, "low": low, "close": close}, index=idx)
    return df, pd.Series(sig, index=idx)


def test_real_edge_survives():
    df, sig = _market(drift=0.15)          # edge เล็ก ~0.3R/ไม้
    setup = Setup(sig, pd.Series(4.0, index=df.index), tp_r=2.0, max_bars=16)
    rep = robustness.kill_tests(df, setup, spread=0.1)
    assert rep["n"] > 300
    assert rep["survives"], rep["failed"]


def test_noise_dies():
    df, sig = _market(drift=0.0, seed=3)
    setup = Setup(sig, pd.Series(4.0, index=df.index), tp_r=2.0, max_bars=16)
    rep = robustness.kill_tests(df, setup, spread=0.1)
    assert not rep["survives"]
    assert "sign_flip" in rep["failed"]


def test_one_bar_edge_dies_when_late():
    # edge อยู่แค่แท่งที่เข้า: ได้เมื่อเข้าตรงเวลา หายเมื่อเข้าช้า 1 แท่ง
    df, sig = _market(drift=1.5, edge_bars=1, seed=5)
    setup = Setup(sig, pd.Series(4.0, index=df.index), tp_r=3.0, max_bars=1)
    tr, _ = engine.run(df, setup, 0.05)
    assert tr["r"].mean() > 0.2
    rep = robustness.kill_tests(df, setup, spread=0.05, trades=tr)
    assert "late_1" in rep["failed"]


def test_helpers():
    idx = pd.date_range("2025-01-06 14:00", periods=30, freq="1D", tz="UTC")
    a = pd.DataFrame({"entry_time": idx, "r": np.r_[[1.0] * 15, [-0.5] * 15]})
    assert robustness.daily_corr(a, a) > 0.99
    big = a.assign(r=[20.0] + [0.0] * 29)
    assert robustness.daily_r(big).max() == robustness.CAP_R          # ไม้เดียว 20R ถูกตัดที่ 5R
    assert robustness.sign_flip_p(a.assign(r=1.0)) < 0.01
    assert robustness.sign_flip_p(a.assign(r=np.tile([1.0, -1.0], 15))) > 0.3
