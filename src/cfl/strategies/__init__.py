from cfl.strategies.base import Strategy
from cfl.strategies.breakout import Breakout
from cfl.strategies.mean_reversion import MeanReversion
from cfl.strategies.momentum import Momentum
from cfl.strategies.regime_selector import RegimeSelector
from cfl.strategies.vol_regime_filter import VolRegimeFilter

# registry สำหรับ CLI — overlay (VolRegimeFilter) ไม่อยู่ในนี้เพราะต้องมี base strategy
STRATEGIES: dict[str, type[Strategy]] = {
    s.name: s for s in [Momentum, MeanReversion, Breakout, RegimeSelector]
}

__all__ = ["Strategy", "Momentum", "MeanReversion", "Breakout", "RegimeSelector",
           "VolRegimeFilter", "STRATEGIES"]
