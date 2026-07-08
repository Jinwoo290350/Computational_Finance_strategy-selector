"""RegimeSelector: เรียนรู้ถูก regime, ถือเงินสดเมื่อไม่มี edge, ไม่มี look-ahead"""

import numpy as np
import pandas as pd

from cfl.strategies.base import Strategy
from cfl.strategies.regime_selector import RegimeSelector


class AlwaysLong(Strategy):
    name = "always_long"
    param_grid = {}

    def generate_signals(self, ohlcv, features=None):
        return pd.Series(1.0, index=ohlcv.index)


def make_two_regime_market(n_up: int = 200, n_down: int = 200):
    """ครึ่งแรก regime 0 ขาขึ้นชัดๆ / ครึ่งหลัง regime 1 ขาลงชัดๆ"""
    n = n_up + n_down
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    rets = np.concatenate([np.full(n_up, 0.005), np.full(n_down, -0.005)])
    close = 100 * np.exp(np.cumsum(rets))
    ohlcv = pd.DataFrame({
        "open": close, "high": close * 1.001, "low": close * 0.999,
        "close": close, "volume": 1,
    }, index=idx)
    features = pd.DataFrame(
        {"regime_state": [0.0] * n_up + [1.0] * n_down}, index=idx)
    return ohlcv, features


def test_selector_learns_per_regime():
    ohlcv, features = make_two_regime_market()
    sel = RegimeSelector(bases=[AlwaysLong()], min_obs=40)
    sig = sel.generate_signals(ohlcv, features)

    assert (sig.iloc[:40] == 0).all()        # ครบ min_obs=40 ที่ bar 40 พอดี → ก่อนหน้าเงินสด
    assert (sig.iloc[60:200] == 1).all()     # regime 0: always_long เคยทำเงิน → long
    # regime 1: ไม่มีประวัติ (ช่วงแรก) แล้วประวัติติดลบ → เงินสดตลอด
    assert (sig.iloc[200:] == 0).all()


def test_hysteresis_blocks_switch():
    """min_hold ใหญ่ = ติดกับตัวเดิมแม้ regime เปลี่ยน / min_hold เล็ก = สลับได้ทัน"""
    ohlcv, features = make_two_regime_market()
    stuck = RegimeSelector(bases=[AlwaysLong()], min_obs=40, min_hold=10_000)
    sig_stuck = stuck.generate_signals(ohlcv, features)
    # เลือก always_long ที่ bar 40 แล้วสลับออกไม่ได้อีกเลย → long ยาวถึงจบ
    assert (sig_stuck.iloc[200:] == 1.0).all()

    fast = RegimeSelector(bases=[AlwaysLong()], min_obs=40, min_hold=5)
    sig_fast = fast.generate_signals(ohlcv, features)
    assert (sig_fast.iloc[200:] == 0.0).all()  # สลับเป็นเงินสดทันทีที่เข้า regime ใหม่


def test_selector_flat_without_regime_feature(ohlcv):
    sig = RegimeSelector().generate_signals(ohlcv, features=None)
    assert (sig == 0).all()


def test_default_bases_include_vol_filter():
    from cfl.strategies.regime_selector import default_bases
    names = [b.name for b in default_bases()]
    assert names == ["momentum", "mean_reversion", "breakout", "vol_filter(momentum)"]
    assert len(set(names)) == 4  # ชื่อไม่ชนกัน (ใช้เป็น dict key)


def test_selector_no_lookahead():
    ohlcv, features = make_two_regime_market()
    sel = RegimeSelector(bases=[AlwaysLong()], min_obs=40)
    base_sig = sel.generate_signals(ohlcv, features)

    mutated = ohlcv.copy()
    mutated.loc[mutated.index[-60]:, ["open", "high", "low", "close"]] *= 3.0
    alt_sig = sel.generate_signals(mutated, features)

    cutoff = ohlcv.index[-60]
    assert base_sig.loc[base_sig.index < cutoff].equals(
        alt_sig.loc[alt_sig.index < cutoff])


def test_selector_picks_the_profitable_base():
    """สอง base: ตัวหนึ่งกำไรใน regime 0 อีกตัวกำไรใน regime 1 — selector ต้องสลับถูก"""

    class LongInFirstHalf(Strategy):
        name = "long_first"
        param_grid = {}

        def generate_signals(self, ohlcv, features=None):
            half = len(ohlcv.index) // 2
            return pd.Series([1.0] * half + [0.0] * (len(ohlcv) - half),
                             index=ohlcv.index)

    # ตลาดขึ้นตลอด แต่ regime สลับ 0/1 เป็นบล็อก 100 วัน
    n = 400
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    close = 100 * np.exp(np.cumsum(np.full(n, 0.004)))
    ohlcv = pd.DataFrame({"open": close, "high": close, "low": close,
                          "close": close, "volume": 1}, index=idx)
    features = pd.DataFrame(
        {"regime_state": ([0.0] * 100 + [1.0] * 100) * 2}, index=idx)

    sel = RegimeSelector(bases=[AlwaysLong(), LongInFirstHalf()], min_obs=40)
    sig = sel.generate_signals(ohlcv, features)
    # หลังผ่านรอบแรกของทั้งสอง regime: ทั้งคู่มีประวัติบวก → เลือกตัวใดตัวหนึ่ง = long
    assert (sig.iloc[250:] == 1.0).all()
