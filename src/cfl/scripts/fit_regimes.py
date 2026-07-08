"""Fit HMM regime แบบ walk-forward + สร้างตาราง strategy_regime_perf:
python -m cfl.scripts.fit_regimes

1. fit HMM(3) บน SPY ต่อ fold (train 756 / label 252 ถัดไป) → regime_labels
2. join OOS returns ของทุก walkforward run กับ label → strategy_regime_perf
   = training data ของ meta-model "regime ไหนควรใช้ strategy ไหน"
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from cfl import config
from cfl.backtest import metrics
from cfl.data import store
from cfl.features import regime
from cfl.results import db as results_db

MODEL_ID = f"hmm{regime.N_STATES}_spy_wf"
STATE_NAMES = {0: "calm", 1: "normal", 2: "turbulent"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-bars", type=int, default=756)
    parser.add_argument("--test-bars", type=int, default=252)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = config.load()
    con = results_db.connect(settings)

    spy = store.load(settings.paths.parquet_dir, "SPY", "1 day")
    obs = regime.observations(spy)

    # --- 1. walk-forward labeling ---
    labels = []
    start = 0
    fold = 0
    while start + args.train_bars < len(obs):
        fold += 1
        tr1 = start + args.train_bars
        te1 = min(tr1 + args.test_bars, len(obs))
        model, mapping = regime.fit(obs.iloc[start:tr1])
        s = regime.label_filtered(model, mapping, obs.iloc[:te1], obs.index[tr1])
        labels.append(s)
        logging.info("fold %d: labeled %s..%s (%d days)",
                     fold, s.index.min().date(), s.index.max().date(), len(s))
        start += args.test_bars

    states = pd.concat(labels)
    states = states[~states.index.duplicated(keep="first")].sort_index()
    results_db.insert_regime_labels(con, states.to_frame(), MODEL_ID)
    dist = states.value_counts(normalize=True).sort_index()
    print(f"\nregime_labels: {len(states)} days "
          f"({states.index.min().date()} → {states.index.max().date()})")
    print("state distribution:",
          {STATE_NAMES.get(k, k): round(v, 3) for k, v in dist.items()})

    # --- 2. strategy × regime performance ---
    runs = pd.read_sql(
        "SELECT run_id, strategy, symbol, returns_path FROM runs "
        "WHERE mode='walkforward' AND returns_path IS NOT NULL", con)
    rows = []
    for _, run in runs.iterrows():
        ret = pd.read_parquet(run["returns_path"])["ret"]
        ret.index = pd.to_datetime(ret.index, utc=True)
        joined = pd.DataFrame({"ret": ret, "state": states.reindex(ret.index)}).dropna()
        for state, grp in joined.groupby("state"):
            r = grp["ret"]
            rows.append({
                "run_id": run["run_id"], "model_id": MODEL_ID, "state": int(state),
                "n_days": len(r),
                "ann_return": float(r.mean() * metrics.ANN),
                "sharpe": metrics.sharpe(r),
                "max_dd": metrics.max_drawdown(r),
                "hit_rate": float((r > 0).mean()),
            })
    results_db.insert_regime_perf(con, rows)

    grid = pd.read_sql(
        "SELECT r.strategy || '/' || r.symbol AS strat, p.state, p.sharpe "
        "FROM strategy_regime_perf p JOIN runs r USING(run_id) "
        f"WHERE p.model_id='{MODEL_ID}' AND r.run_id IN ("
        "  SELECT run_id FROM runs WHERE mode='walkforward' "
        "  GROUP BY strategy, symbol HAVING ts = MAX(ts))", con)
    pivot = grid.pivot_table(index="strat", columns="state", values="sharpe").round(2)
    pivot.columns = [STATE_NAMES.get(c, c) for c in pivot.columns]
    print(f"\nstrategy x regime OOS Sharpe grid ({len(rows)} rows inserted):")
    print(pivot.to_string())


if __name__ == "__main__":
    main()
