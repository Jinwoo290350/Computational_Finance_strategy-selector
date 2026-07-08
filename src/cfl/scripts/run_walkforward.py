"""Walk-forward validation + บันทึกลง results.db:
python -m cfl.scripts.run_walkforward --strategy momentum --symbols SPY [--vol-filter]

output: ตารางต่อ fold + OOS metrics + DSR, เขียน runs table + parquet artifacts
"""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from datetime import datetime, timezone

import pandas as pd

from cfl import config
from cfl.backtest import walkforward
from cfl.backtest.costs import CostModel
from cfl.data import store
from cfl.features import base as feature_base
from cfl.results import db as results_db
from cfl.strategies import STRATEGIES, VolRegimeFilter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
    parser.add_argument("--symbols", default="SPY")
    parser.add_argument("--train-bars", type=int, default=756)
    parser.add_argument("--test-bars", type=int, default=252)
    parser.add_argument("--anchored", action="store_true")
    parser.add_argument("--vol-filter", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = config.load()
    costs = CostModel.from_settings(settings)
    matrix = feature_base.load_feature_matrix(settings)
    con = results_db.connect(settings)
    wf_dir = settings.paths.results_dir / "wf"
    wf_dir.mkdir(parents=True, exist_ok=True)

    strategy_cls = STRATEGIES[args.strategy]
    if args.vol_filter:
        # ห่อ class เดิมด้วย overlay — grid ของ base + threshold ของ filter
        base_cls = strategy_cls

        class Filtered(VolRegimeFilter):  # type: ignore[misc]
            name = f"vol_filter({base_cls.name})"
            param_grid = {**base_cls.param_grid, **VolRegimeFilter.param_grid}

            def __init__(self, **params):
                base_params = {k: v for k, v in params.items() if k in base_cls.param_grid}
                own = {k: v for k, v in params.items() if k in VolRegimeFilter.param_grid}
                super().__init__(base_cls(**base_params), **own)

        strategy_cls = Filtered

    for symbol in args.symbols.upper().split(","):
        ohlcv = store.load(settings.paths.parquet_dir, symbol, "1 day")
        if ohlcv is None:
            print(f"{symbol}: no data")
            continue
        features = None
        if matrix is not None and symbol in matrix.index.get_level_values("symbol"):
            features = matrix.xs(symbol, level="symbol")

        # ผูก regime label (filtered, ไม่มี look-ahead) เข้า features ให้ RegimeSelector/
        # VolRegimeFilter ใช้ — ว่างเปล่าถ้ายังไม่เคยรัน fit_regimes
        regimes = results_db.load_regime_labels(con)
        if not regimes.empty:
            if features is None:
                features = pd.DataFrame(index=ohlcv.index)
            features = features.copy()
            features["regime_state"] = regimes.reindex(features.index)

        result = walkforward.run(
            strategy_cls, ohlcv, features, costs,
            train_bars=args.train_bars, test_bars=args.test_bars, anchored=args.anchored)

        run_id = f"{result.strategy_name}_{symbol}_{uuid.uuid4().hex[:8]}"
        returns_path = wf_dir / f"{run_id}_returns.parquet"
        signal_path = wf_dir / f"{run_id}_signal.parquet"
        result.oos_returns.rename("ret").to_frame().to_parquet(returns_path)
        result.oos_signal.rename("signal").to_frame().to_parquet(signal_path)

        m = result.metrics()
        results_db.insert_run(con, {
            "run_id": run_id,
            "ts": datetime.now(timezone.utc).isoformat(),
            "strategy": result.strategy_name,
            "symbol": symbol,
            "timeframe": "1 day",
            "engine": "vectorbt",
            "mode": "walkforward",
            "params_json": walkforward.folds_json(result),
            "n_trials": result.n_trials,
            "train_bars": args.train_bars,
            "test_bars": args.test_bars,
            "oos_start": str(result.oos_returns.index.min().date()),
            "oos_end": str(result.oos_returns.index.max().date()),
            **{k: m[k] for k in ["sharpe", "sortino", "max_dd", "calmar", "cagr",
                                 "win_rate", "profit_factor", "turnover", "exposure",
                                 "n_trades", "dsr"]},
            "returns_path": str(returns_path),
            "signal_path": str(signal_path),
        })

        print(f"\n=== {result.strategy_name} on {symbol} — run_id: {run_id} ===")
        print(f"folds: {len(result.folds)}  grid size (n_trials): {result.n_trials}")
        for f in result.folds:
            print(f"  fold {f.fold}: test {f.test_start.date()}..{f.test_end.date()} "
                  f"params={f.chosen_params} train_SR={f.train_sharpe:.2f} "
                  f"test_SR={f.test_sharpe:.2f} trades={f.n_trades}")
        print(f"\nOOS ({result.oos_returns.index.min().date()} → "
              f"{result.oos_returns.index.max().date()}):")
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                          for k, v in m.items()}, indent=2))


if __name__ == "__main__":
    main()
