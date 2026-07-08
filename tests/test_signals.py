"""Signal contract ของทุก strategy: index ตรง, ค่าใน {0,1}, ไม่มี NaN, logic ถูก"""

import numpy as np
import pandas as pd
import pytest

from cfl.strategies import Breakout, MeanReversion, Momentum, VolRegimeFilter
from cfl.strategies.base import state_from_entries_exits

ALL = [Momentum, MeanReversion, Breakout]


@pytest.mark.parametrize("cls", ALL)
def test_signal_contract(cls, ohlcv):
    sig = cls().generate_signals(ohlcv)
    assert sig.index.equals(ohlcv.index)
    assert not sig.isna().any()
    assert set(sig.unique()) <= {0.0, 1.0}


def test_state_from_entries_exits():
    idx = pd.RangeIndex(8)
    entries = pd.Series([0, 0, 1, 0, 0, 0, 0, 0], index=idx, dtype=bool)
    exits = pd.Series([0, 0, 0, 0, 0, 1, 0, 0], index=idx, dtype=bool)
    sig = state_from_entries_exits(entries, exits)
    assert sig.tolist() == [0, 0, 1, 1, 1, 0, 0, 0]


def test_entry_wins_when_same_bar():
    idx = pd.RangeIndex(4)
    both = pd.Series([0, 1, 0, 0], index=idx, dtype=bool)
    sig = state_from_entries_exits(both, both)
    assert sig.tolist() == [0, 1, 1, 1]


def test_breakout_no_self_trigger():
    """bar ปัจจุบันต้องไม่ถูกนับเข้า channel ของตัวเอง"""
    n = 60
    idx = pd.bdate_range("2021-01-01", periods=n, tz="UTC")
    flat = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0,
                         "close": 100.0, "volume": 1}, index=idx)
    spike = flat.copy()
    spike.iloc[-1, spike.columns.get_loc("close")] = 150.0
    b = Breakout(entry_window=20, exit_window=10)
    assert b.generate_signals(flat).sum() == 0          # ราคานิ่ง ห้ามมี signal
    assert b.generate_signals(spike).iloc[-1] == 1.0    # ทะลุ prior high → entry


def test_mean_reversion_enters_on_crash(ohlcv):
    crash = ohlcv.copy()
    # ทุบราคา 5 วันติด -3%/วัน → RSI(2) ต้องต่ำ → เข้า long
    for i in range(5, 0, -1):
        crash.iloc[-i, crash.columns.get_loc("close")] = (
            crash["close"].iloc[-i - 1] * 0.97)
    sig = MeanReversion(rsi_period=2, entry_level=10).generate_signals(crash)
    assert sig.iloc[-1] == 1.0


def test_vol_filter_zeroes_in_stress(ohlcv):
    base = Momentum()
    raw = base.generate_signals(ohlcv)
    assert raw.sum() > 0  # ต้องมี signal ให้กรอง
    stress = pd.DataFrame({"mkt_term_ratio": 0.8}, index=ohlcv.index)  # backwardation ตลอด
    filtered = VolRegimeFilter(base).generate_signals(ohlcv, stress)
    assert filtered.sum() == 0
    calm = pd.DataFrame({"mkt_term_ratio": 1.2}, index=ohlcv.index)
    assert VolRegimeFilter(base).generate_signals(ohlcv, calm).equals(raw)


def test_unknown_param_rejected():
    with pytest.raises(TypeError):
        Momentum(typo_param=1)
