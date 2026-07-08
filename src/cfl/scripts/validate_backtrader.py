"""ยืนยันผล vectorbt ด้วย backtrader:
python -m cfl.scripts.validate_backtrader --run-id momentum_SPY_xxxxxxxx

เกณฑ์รับ (research/decisions.md): |ΔSharpe| ≤ 20% ของฝั่ง vectorbt
และ total return เครื่องหมายเดียวกัน — เกินกว่านั้นให้สอบสวน fill assumption
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone

import pandas as pd

from cfl import config
from cfl.backtest import bt_adapter, metrics
from cfl.backtest.costs import CostModel
from cfl.data import store
from cfl.results import db as results_db

SHARPE_TOLERANCE = 0.20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = config.load()
    costs = CostModel.from_settings(settings)
    con = results_db.connect(settings)

    run = results_db.get_run(con, args.run_id)
    if run is None:
        raise SystemExit(f"run_id {args.run_id!r} not found in results.db")

    signal = pd.read_parquet(run["signal_path"])["signal"]
    signal.index = pd.to_datetime(signal.index, utc=True)
    ohlcv = store.load(settings.paths.parquet_dir, run["symbol"], "1 day")

    bt_returns = bt_adapter.run_replay(signal, ohlcv, costs)
    vbt_returns = pd.read_parquet(run["returns_path"])["ret"]
    vbt_returns.index = pd.to_datetime(vbt_returns.index, utc=True)

    bt_m = metrics.summary(bt_returns)
    vbt_m = metrics.summary(vbt_returns)
    bt_total = float((1 + bt_returns).prod() - 1)
    vbt_total = float((1 + vbt_returns).prod() - 1)

    table = pd.DataFrame({"vectorbt": vbt_m, "backtrader": bt_m}).round(4)
    table.loc["total_return"] = [round(vbt_total, 4), round(bt_total, 4)]
    print(f"\n=== engine cross-check: {args.run_id} ({run['symbol']}) ===")
    print(table.to_string())

    sharpe_ok = (abs(bt_m["sharpe"] - vbt_m["sharpe"])
                 <= SHARPE_TOLERANCE * max(abs(vbt_m["sharpe"]), 1e-9))
    sign_ok = (bt_total >= 0) == (vbt_total >= 0)
    verdict = "ACCEPTED" if (sharpe_ok and sign_ok) else "DIVERGED — investigate fills"
    print(f"\nΔSharpe = {abs(bt_m['sharpe'] - vbt_m['sharpe']):.3f} "
          f"(tolerance {SHARPE_TOLERANCE:.0%} of {vbt_m['sharpe']:.3f}) | "
          f"return sign match: {sign_ok}")
    print(f"verdict: {verdict}")

    results_db.insert_run(con, {
        "run_id": f"{args.run_id}_bt",
        "ts": datetime.now(timezone.utc).isoformat(),
        "strategy": run["strategy"],
        "symbol": run["symbol"],
        "timeframe": run["timeframe"],
        "engine": "backtrader",
        "mode": "replay",
        "params_json": run["params_json"],
        "n_trials": run["n_trials"],
        "oos_start": run["oos_start"],
        "oos_end": run["oos_end"],
        **{k: bt_m[k] for k in ["sharpe", "sortino", "max_dd", "calmar", "cagr"]},
    })


if __name__ == "__main__":
    main()
