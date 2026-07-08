"""Metric ครบชุด + Deflated Sharpe Ratio

DSR (Bailey & López de Prado 2014, J. Portfolio Mgmt): prob ที่ Sharpe จริง > 0
หลังหักผลจากการลองหลาย trial (selection bias) + non-normality ของ returns
DSR = Φ( (SR - SR0)·√(T-1) / √(1 - γ3·SR + (γ4-1)/4·SR²) )
โดย SR0 = expected max SR ของ N trials ภายใต้ null (SR ทั้งหมดเป็น per-period ไม่ annualize)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

ANN = 252
EULER_GAMMA = 0.5772156649015329


def sharpe(returns: pd.Series) -> float:
    sd = returns.std()
    return float(returns.mean() / sd * np.sqrt(ANN)) if sd > 0 else 0.0


def sortino(returns: pd.Series) -> float:
    downside = returns[returns < 0].std()
    return float(returns.mean() / downside * np.sqrt(ANN)) if downside and downside > 0 else 0.0


def max_drawdown(returns: pd.Series) -> float:
    equity = (1 + returns).cumprod()
    return float((equity / equity.cummax() - 1).min())


def cagr(returns: pd.Series) -> float:
    total = (1 + returns).prod()
    if total <= 0 or len(returns) == 0:
        return -1.0
    return float(total ** (ANN / len(returns)) - 1)


def calmar(returns: pd.Series) -> float:
    dd = abs(max_drawdown(returns))
    return cagr(returns) / dd if dd > 0 else 0.0


def turnover_annual(positions: pd.Series) -> float:
    """sum |Δposition| ต่อปี (round-trip = 2.0)"""
    if len(positions) == 0:
        return 0.0
    return float(positions.diff().abs().sum() * ANN / len(positions))


def exposure(positions: pd.Series) -> float:
    return float((positions != 0).mean()) if len(positions) else 0.0


def expected_max_sharpe(sr_var_trials: float, n_trials: int) -> float:
    """E[max SR] ของ N trials ที่ SR จริง = 0 (per-period)"""
    if n_trials <= 1 or sr_var_trials <= 0:
        return 0.0
    sd = np.sqrt(sr_var_trials)
    return float(sd * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
                       + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))))


def deflated_sharpe(returns: pd.Series, n_trials: int, sr_var_trials: float) -> float:
    """คืน prob(SR จริง > 0) — >0.95 ถึงเริ่มน่าเชื่อ"""
    T = len(returns)
    sd = returns.std()
    if T < 20 or sd == 0:
        return 0.0
    sr = float(returns.mean() / sd)                     # per-period
    sr0 = expected_max_sharpe(sr_var_trials, n_trials)
    g3 = float(returns.skew())
    g4 = float(returns.kurt()) + 3                      # pandas ให้ excess → บวก 3
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    return float(norm.cdf((sr - sr0) * np.sqrt(T - 1) / denom))


def summary(returns: pd.Series, positions: pd.Series | None = None) -> dict:
    out = {
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "max_dd": max_drawdown(returns),
        "calmar": calmar(returns),
        "cagr": cagr(returns),
    }
    if positions is not None:
        out["turnover"] = turnover_annual(positions)
        out["exposure"] = exposure(positions)
    return out
