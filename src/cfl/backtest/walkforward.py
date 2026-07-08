"""Walk-forward validation: rolling train → เลือก param → freeze → วัดบน test

- default: train 756 bars (~3 ปี) / test 252 bars (~1 ปี) / step 252
- signal ทุก window gen จากประวัติทั้งหมดถึงจุดนั้น (warmup จากอดีต — ไม่มี leak)
- ตัวเลข headline = OOS ต่อกันทุก fold + Deflated Sharpe (n_trials = ขนาด grid)
"""

from __future__ import annotations

import itertools
import json
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cfl.backtest import metrics, vbt_adapter
from cfl.backtest.costs import CostModel
from cfl.strategies.base import Strategy

log = logging.getLogger(__name__)


def param_combos(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]


@dataclass
class Fold:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    chosen_params: dict = field(default_factory=dict)
    train_sharpe: float = float("nan")
    test_sharpe: float = float("nan")
    n_trades: int = 0


@dataclass
class WalkforwardResult:
    strategy_name: str
    folds: list[Fold]
    oos_returns: pd.Series      # daily returns ต่อกันทุก test window
    oos_positions: pd.Series
    oos_signal: pd.Series       # signal ดิบ (สำหรับ backtrader replay)
    n_trials: int
    n_trades: int
    dsr: float
    win_rate: float
    profit_factor: float

    def metrics(self) -> dict:
        out = metrics.summary(self.oos_returns, self.oos_positions)
        out.update(dsr=self.dsr, n_trades=self.n_trades,
                   win_rate=self.win_rate, profit_factor=self.profit_factor)
        return out


def _positions_effective(sig: pd.Series) -> pd.Series:
    return (sig.shift(1).fillna(0.0) > 0).astype(float)


def run(strategy_cls: type[Strategy], ohlcv: pd.DataFrame,
        features: pd.DataFrame | None, costs: CostModel,
        train_bars: int = 756, test_bars: int = 252, step: int | None = None,
        min_trades: int = 3, anchored: bool = False) -> WalkforwardResult:
    step = step or test_bars
    combos = param_combos(strategy_cls.param_grid)
    n = len(ohlcv)
    idx = ohlcv.index

    folds: list[Fold] = []
    oos_ret, oos_pos, oos_sig = [], [], []
    trial_srs: list[float] = []          # per-period SR ของทุก (fold, combo) — สำหรับ DSR
    trade_pnls: list[np.ndarray] = []

    fold_no = 0
    start = 0
    while start + train_bars + test_bars <= n:
        tr0 = 0 if anchored else start
        tr1 = start + train_bars            # exclusive
        te1 = min(tr1 + test_bars, n)
        fold_no += 1
        fold = Fold(fold_no, idx[tr0], idx[tr1 - 1], idx[tr1], idx[te1 - 1])

        # --- เลือก param บน train ---
        best_sr, best_params = -np.inf, None
        hist_train = ohlcv.iloc[:tr1]       # ประวัติถึงปลาย train (warmup จากอดีตทั้งหมด)
        feat_train = features.iloc[:tr1] if features is not None else None
        for params in combos:
            strat = strategy_cls(**params)
            sig = strat.generate_signals(hist_train, feat_train).iloc[tr0:tr1]
            pf = vbt_adapter.run_signal(sig, ohlcv.iloc[tr0:tr1], costs=costs)
            r = pf.returns()
            sd = r.std()
            sr_pp = float(r.mean() / sd) if sd > 0 else 0.0
            trial_srs.append(sr_pp)
            if pf.trades.count() >= min_trades and sr_pp > best_sr:
                best_sr, best_params = sr_pp, params
        if best_params is None:
            log.warning("fold %d: ไม่มี combo ผ่าน min_trades=%d — ถือเงินสด", fold_no, min_trades)
            fold.chosen_params = {}
            empty = pd.Series(0.0, index=idx[tr1:te1])
            oos_ret.append(empty); oos_pos.append(empty); oos_sig.append(empty)
            folds.append(fold)
            start += step
            continue

        fold.chosen_params = best_params
        fold.train_sharpe = best_sr * np.sqrt(metrics.ANN)

        # --- วัดบน test ด้วย param ที่ freeze แล้ว ---
        strat = strategy_cls(**best_params)
        hist_test = ohlcv.iloc[:te1]
        feat_test = features.iloc[:te1] if features is not None else None
        sig_full = strat.generate_signals(hist_test, feat_test)
        sig_test = sig_full.iloc[tr1:te1]
        pf = vbt_adapter.run_signal(sig_test, ohlcv.iloc[tr1:te1], costs=costs)
        r_test = pf.returns()
        fold.test_sharpe = metrics.sharpe(r_test)
        fold.n_trades = int(pf.trades.count())
        if fold.n_trades:
            trade_pnls.append(np.asarray(pf.trades.pnl.values))

        oos_ret.append(r_test)
        oos_pos.append(_positions_effective(sig_test))
        oos_sig.append(sig_test)
        folds.append(fold)
        log.info("fold %d: %s train_SR=%.2f test_SR=%.2f trades=%d",
                 fold_no, best_params, fold.train_sharpe, fold.test_sharpe, fold.n_trades)
        start += step

    if not folds:
        raise ValueError(f"ข้อมูล {n} bars ไม่พอสำหรับ train {train_bars} + test {test_bars}")

    returns = pd.concat(oos_ret)
    positions = pd.concat(oos_pos)
    signal = pd.concat(oos_sig)
    pnls = np.concatenate(trade_pnls) if trade_pnls else np.array([])
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    dsr = metrics.deflated_sharpe(
        returns, n_trials=len(combos), sr_var_trials=float(np.var(trial_srs)))

    return WalkforwardResult(
        strategy_name=strategy_cls.name,
        folds=folds,
        oos_returns=returns,
        oos_positions=positions,
        oos_signal=signal,
        n_trials=len(combos),
        n_trades=int(len(pnls)),
        dsr=dsr,
        win_rate=float(len(wins) / len(pnls)) if len(pnls) else 0.0,
        profit_factor=float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf"),
    )


def folds_json(result: WalkforwardResult) -> str:
    return json.dumps([
        {"fold": f.fold, "train": [str(f.train_start.date()), str(f.train_end.date())],
         "test": [str(f.test_start.date()), str(f.test_end.date())],
         "params": f.chosen_params,
         "train_sharpe": round(f.train_sharpe, 3) if f.train_sharpe == f.train_sharpe else None,
         "test_sharpe": round(f.test_sharpe, 3) if f.test_sharpe == f.test_sharpe else None,
         "n_trades": f.n_trades}
        for f in result.folds
    ])
