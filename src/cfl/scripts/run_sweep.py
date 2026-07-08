"""รัน strategy ผ่าน vectorbt:
python -m cfl.scripts.run_sweep --strategy momentum --symbols SPY --single [--vol-filter]

--single = param default ชุดเดียว end-to-end (M3 verification)
(full parameter sweep + results.db มาใน M4)
"""

from __future__ import annotations

import argparse
import logging

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cfl import config
from cfl.backtest import vbt_adapter
from cfl.backtest.costs import CostModel
from cfl.data import store
from cfl.features import base as feature_base
from cfl.strategies import STRATEGIES, VolRegimeFilter

KEY_STATS = [
    "Total Return [%]", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown [%]",
    "Calmar Ratio", "Win Rate [%]", "Profit Factor", "Total Trades",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
    parser.add_argument("--symbols", default="SPY", help="comma-separated")
    parser.add_argument("--single", action="store_true", help="param default ชุดเดียว")
    parser.add_argument("--vol-filter", action="store_true",
                        help="ครอบด้วย VolRegimeFilter (ปิด signal ช่วง VIX backwardation)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = config.load()
    costs = CostModel.from_settings(settings)
    matrix = feature_base.load_feature_matrix(settings)

    rows = {}
    for symbol in args.symbols.upper().split(","):
        ohlcv = store.load(settings.paths.parquet_dir, symbol, "1 day")
        if ohlcv is None:
            print(f"{symbol}: no data — run download_daily first")
            continue
        features = None
        if matrix is not None and symbol in matrix.index.get_level_values("symbol"):
            features = matrix.xs(symbol, level="symbol")

        strategy = STRATEGIES[args.strategy]()
        if args.vol_filter:
            strategy = VolRegimeFilter(strategy)

        pf = vbt_adapter.run(strategy, ohlcv, features=features, costs=costs)
        stats = pf.stats()
        rows[symbol] = {k: stats.get(k) for k in KEY_STATS}

        settings.paths.results_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 4))
        pf.value().plot(ax=ax, label=str(strategy))
        (ohlcv["close"] / ohlcv["close"].iloc[0] * pf.init_cash).plot(
            ax=ax, alpha=0.5, label=f"{symbol} buy&hold")
        ax.legend()
        ax.set_title(f"{strategy} on {symbol} (costs {costs.commission_pct + costs.slippage_pct:.2%}/side)")
        png = settings.paths.results_dir / f"{args.strategy}_{symbol}.png"
        fig.savefig(png, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"{symbol}: equity curve -> {png}")

    if rows:
        print()
        print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
