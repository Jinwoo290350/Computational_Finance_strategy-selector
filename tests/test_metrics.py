"""metrics + Deflated Sharpe: ค่าที่รู้คำตอบ + คุณสมบัติที่ต้องเป็นจริงเสมอ"""

import numpy as np
import pandas as pd
import pytest

from cfl.backtest import metrics


def test_max_drawdown_known_value():
    # equity: 1.10 -> 0.55 => drawdown -50%
    r = pd.Series([0.10, -0.50])
    assert metrics.max_drawdown(r) == pytest.approx(-0.50)


def test_max_drawdown_no_loss_is_zero():
    r = pd.Series([0.01] * 10)
    assert metrics.max_drawdown(r) == pytest.approx(0.0)


def test_cagr_constant_returns():
    r = pd.Series([0.001] * 252)  # 1 ปีพอดี
    assert metrics.cagr(r) == pytest.approx(1.001**252 - 1, rel=1e-9)


def test_sharpe_zero_when_flat():
    assert metrics.sharpe(pd.Series([0.0] * 100)) == 0.0


def test_sharpe_sign_follows_mean():
    up = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 500))
    down = -up
    assert metrics.sharpe(up) > 0 > metrics.sharpe(down)


def test_turnover_and_exposure():
    pos = pd.Series([0, 1, 1, 0, 1, 1, 1, 0] * 63, dtype=float)  # 504 bars
    assert metrics.exposure(pos) == pytest.approx(5 / 8)
    # 4 การเปลี่ยน position ต่อ 8 bars => 0.5/bar => 126/ปี
    assert metrics.turnover_annual(pos) == pytest.approx(126.0, rel=0.02)


def test_dsr_high_for_real_edge_low_for_noise():
    rng = np.random.default_rng(42)
    edge = pd.Series(rng.normal(0.0015, 0.01, 1500))    # SR ต่อวัน ~0.15
    noise = pd.Series(rng.normal(0.0, 0.01, 1500))
    sr_var = 0.001
    assert metrics.deflated_sharpe(edge, n_trials=10, sr_var_trials=sr_var) > 0.99
    assert metrics.deflated_sharpe(noise, n_trials=10, sr_var_trials=sr_var) < 0.6


def test_dsr_decreases_with_more_trials():
    """ลองเยอะขึ้น = โอกาสฟลุ๊คสูงขึ้น = DSR ต้องลดลง — หัวใจของ Bailey/López de Prado"""
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.0006, 0.01, 750))
    sr_var = 0.002
    d2 = metrics.deflated_sharpe(r, n_trials=2, sr_var_trials=sr_var)
    d50 = metrics.deflated_sharpe(r, n_trials=50, sr_var_trials=sr_var)
    d500 = metrics.deflated_sharpe(r, n_trials=500, sr_var_trials=sr_var)
    assert d2 > d50 > d500


def test_expected_max_sharpe_grows_with_trials():
    e10 = metrics.expected_max_sharpe(0.001, 10)
    e100 = metrics.expected_max_sharpe(0.001, 100)
    assert 0 < e10 < e100
