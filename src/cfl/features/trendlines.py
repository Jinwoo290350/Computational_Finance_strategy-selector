"""Trendline features — prefix trend_

ฟังก์ชัน check_trend_line / optimize_slope / fit_trendlines_* คัดลอกจาก
QuantAgent_Myway/graph_util.py (บรรทัด 19–128) — pure numpy, ปรับเฉพาะ
ให้รับ np.ndarray ตรงๆ (ต้นฉบับเรียก y.iloc ซึ่งผูกกับ pd.Series)

slope ถูก normalize ด้วยราคา ณ ปลาย window → หน่วยเป็น %/bar เทียบข้าม symbol ได้
คำนวณทุก TREND_STEP bars แล้ว ffill (optimizer เป็น iterative — ทุก bar จะช้าเกิน)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cfl.features.base import register

TREND_WINDOW = 63   # ~1 ไตรมาส
TREND_STEP = 5      # คำนวณทุก 5 bars แล้ว forward-fill


def check_trend_line(support: bool, pivot: int, slope: float, y: np.ndarray) -> float:
    intercept = -slope * pivot + y[pivot]
    line_vals = slope * np.arange(len(y)) + intercept
    diffs = line_vals - y
    if support and diffs.max() > 1e-5:
        return -1.0
    elif not support and diffs.min() < -1e-5:
        return -1.0
    return (diffs**2.0).sum()


def optimize_slope(support: bool, pivot: int, init_slope: float, y: np.ndarray):
    slope_unit = (y.max() - y.min()) / len(y)
    opt_step, min_step = 1.0, 0.0001
    curr_step = opt_step
    best_slope = init_slope
    best_err = check_trend_line(support, pivot, init_slope, y)
    assert best_err >= 0.0
    get_derivative, derivative = True, None
    while curr_step > min_step:
        if get_derivative:
            slope_change = best_slope + slope_unit * min_step
            test_err = check_trend_line(support, pivot, slope_change, y)
            derivative = test_err - best_err
            if test_err < 0.0:
                slope_change = best_slope - slope_unit * min_step
                test_err = check_trend_line(support, pivot, slope_change, y)
                derivative = best_err - test_err
            if test_err < 0.0:
                raise RuntimeError("Derivative failed. Check your data.")
            get_derivative = False
        if derivative > 0.0:
            test_slope = best_slope - slope_unit * curr_step
        else:
            test_slope = best_slope + slope_unit * curr_step
        test_err = check_trend_line(support, pivot, test_slope, y)
        if test_err < 0 or test_err >= best_err:
            curr_step *= 0.5
        else:
            best_err, best_slope = test_err, test_slope
            get_derivative = True
    return (best_slope, -best_slope * pivot + y[pivot])


def fit_trendlines_high_low(high: np.ndarray, low: np.ndarray, close: np.ndarray):
    x = np.arange(len(close))
    coefs = np.polyfit(x, close, 1)
    line_points = coefs[0] * x + coefs[1]
    upper_pivot = (high - line_points).argmax()
    lower_pivot = (low - line_points).argmin()
    support_coefs = optimize_slope(True, lower_pivot, coefs[0], low)
    resist_coefs = optimize_slope(False, upper_pivot, coefs[0], high)
    return (support_coefs, resist_coefs)


@register("trendlines")
def compute(ohlcv: pd.DataFrame, aux: dict) -> pd.DataFrame:
    n = len(ohlcv)
    high, low, close = (ohlcv[k].to_numpy(float) for k in ["high", "low", "close"])
    sup = np.full(n, np.nan)
    res = np.full(n, np.nan)
    for i in range(TREND_WINDOW - 1, n, TREND_STEP):
        s = slice(i - TREND_WINDOW + 1, i + 1)
        try:
            (sup_coefs, res_coefs) = fit_trendlines_high_low(high[s], low[s], close[s])
        except RuntimeError:
            continue
        # normalize: slope (ราคา/bar) → สัดส่วนของราคา ณ bar สุดท้ายของ window
        sup[i] = sup_coefs[0] / close[i]
        res[i] = res_coefs[0] / close[i]
    out = pd.DataFrame(
        {"trend_support_slope": sup, "trend_resist_slope": res}, index=ohlcv.index
    )
    return out.ffill()  # ffill จากอดีตเท่านั้น — ไม่มี look-ahead
