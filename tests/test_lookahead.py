"""Look-ahead guard บน synthetic data: บิด 'อนาคต' แล้วอดีตต้องไม่ขยับ

ครอบทั้ง feature families (เรียกตรง ไม่ผ่าน settings) และ strategy signals
เสริม mutation test ใน features/base.py ที่รันกับข้อมูลจริง
"""

import pandas as pd
import pytest

from cfl.features import options_iv, returns, technicals, trendlines, volatility
from cfl.strategies import Breakout, MeanReversion, Momentum

TAIL = 40
FAMILIES = {
    "returns": returns.compute,
    "volatility": volatility.compute,
    "technicals": technicals.compute,
    "trendlines": trendlines.compute,
    "options_iv": options_iv.compute,
}


def _mutate_tail(ohlcv: pd.DataFrame) -> pd.DataFrame:
    m = ohlcv.copy()
    m.loc[m.index[-TAIL]:, ["open", "high", "low", "close"]] *= 1.5
    return m


@pytest.mark.parametrize("name", FAMILIES)
def test_feature_family_no_lookahead(name, ohlcv):
    fn = FAMILIES[name]
    aux = {}  # options_iv จะคืน DF ว่าง — ทดสอบ per-symbol families เป็นหลัก
    base = fn(ohlcv, aux)
    alt = fn(_mutate_tail(ohlcv), aux)
    cutoff = ohlcv.index[-TAIL]
    past_diff = (base.loc[base.index < cutoff] - alt.loc[alt.index < cutoff]).abs()
    if past_diff.empty:
        pytest.skip(f"{name}: no columns without aux data")
    assert past_diff.max().max() < 1e-9, f"{name} leaks future data"


@pytest.mark.parametrize("cls", [Momentum, MeanReversion, Breakout])
def test_strategy_no_lookahead(cls, ohlcv):
    base = cls().generate_signals(ohlcv)
    alt = cls().generate_signals(_mutate_tail(ohlcv))
    cutoff = ohlcv.index[-TAIL]
    assert base.loc[base.index < cutoff].equals(alt.loc[alt.index < cutoff]), \
        f"{cls.name} leaks future data"
