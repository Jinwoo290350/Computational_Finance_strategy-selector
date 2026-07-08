"""Execution convention + walk-forward mechanics (import vectorbt — ช้าสุดใน suite)"""

import numpy as np
import pandas as pd
import pytest

from cfl.backtest import vbt_adapter, walkforward
from cfl.backtest.costs import CostModel
from cfl.strategies.base import Strategy
from tests.conftest import make_ohlcv


def test_positions_effective_lag_one_bar():
    """signal ที่ t ต้องมีผลที่ t+1 — กติกา look-ahead ข้อสำคัญสุดฝั่ง execution"""
    sig = pd.Series([0.0, 1.0, 1.0, 0.0, 0.0])
    pos = walkforward._positions_effective(sig)
    assert pos.tolist() == [0.0, 0.0, 1.0, 1.0, 0.0]


def test_param_combos_cartesian():
    combos = walkforward.param_combos({"a": [1, 2], "b": [10, 20, 30]})
    assert len(combos) == 6
    assert {"a": 2, "b": 30} in combos


def test_costs_reduce_final_value(ohlcv):
    sig = pd.Series(
        np.tile([1.0] * 10 + [0.0] * 10, len(ohlcv) // 20 + 1)[: len(ohlcv)],
        index=ohlcv.index)  # trade ถี่ให้ cost กัดชัดๆ
    free = vbt_adapter.run_signal(sig, ohlcv, costs=None)
    costed = vbt_adapter.run_signal(sig, ohlcv, costs=CostModel(0.001, 0.001))
    assert costed.value().iloc[-1] < free.value().iloc[-1]


class Dummy(Strategy):
    name = "dummy"
    param_grid = {"n": [5, 10]}

    def generate_signals(self, ohlcv, features=None):
        return (ohlcv["close"] > ohlcv["close"].rolling(self.params["n"]).mean()).astype(float)


def test_walkforward_folds_and_oos():
    ohlcv = make_ohlcv(600)
    result = walkforward.run(Dummy, ohlcv, None, CostModel(0.0005, 0.0002),
                             train_bars=200, test_bars=100, min_trades=1)
    # start ∈ {0,100,200,300} → 4 folds, OOS = bars 200..599 = 400 วัน
    assert len(result.folds) == 4
    assert len(result.oos_returns) == 400
    assert result.oos_returns.index.is_monotonic_increasing
    assert not result.oos_returns.index.duplicated().any()
    # OOS เริ่มหลังจบ train แรกพอดี — ไม่มีวัน train หลุดเข้ามา
    assert result.oos_returns.index.min() == ohlcv.index[200]
    assert result.n_trials == 2
    assert 0.0 <= result.dsr <= 1.0
    for f in result.folds:
        assert f.test_start > f.train_end  # test ต้องอยู่หลัง train เสมอ


def test_walkforward_insufficient_data_raises():
    with pytest.raises(ValueError):
        walkforward.run(Dummy, make_ohlcv(100), None, CostModel(0, 0),
                        train_bars=200, test_bars=100)
