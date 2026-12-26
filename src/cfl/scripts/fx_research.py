"""Walk-forward กลยุทธ์ระยะสั้นทุกตัว × ทุกคู่ → data/fx/leaderboard.parquet + oos_trades.parquet

python -m cfl.scripts.fx_research
python -m cfl.scripts.fx_research --symbols XAUUSD
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from cfl.fx import data, instruments, research


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols")
    ap.add_argument("--source", choices=["massive", "dukascopy", "mt5"], help="default = config research.source")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = instruments.load()
    src = a.source or data.history_source(cfg)
    syms = a.symbols.split(",") if a.symbols else list(cfg.instruments)
    bars = {}
    for s in syms:
        df = data.load_history(cfg, s, src)
        if df is None or len(df) < 10_000:
            print(f"{s}: ข้อมูล {src} ไม่พอ — รัน fx_download / duka_download ก่อน")
            continue
        bars[s] = df[["open", "high", "low", "close"]]
    lb, trades = research.run_all(cfg, bars)
    if a.symbols:   # รันบางคู่ → รวมกับผลเดิมของคู่อื่น
        old_lb, old_tr = research.load(cfg, src)
        if old_lb is not None:
            lb = pd.concat([old_lb[~old_lb["symbol"].isin(syms)], lb], ignore_index=True)
            trades = pd.concat([old_tr[~old_tr["symbol"].isin(syms)], trades], ignore_index=True)
    research.save(cfg, lb, trades, src)
    print(f"แหล่งข้อมูล: {src} ({', '.join(f'{k} {v.index.min():%Y-%m}→{v.index.max():%Y-%m}' for k, v in bars.items())})")

    cols = ["symbol", "strategy", "oos_n", "oos_win_rate", "oos_pf", "oos_exp_r", "oos_total_r",
            "oos_t_stat", "oos_max_dd_r", "recent_n", "recent_exp_r", "best_session", "edge_ok",
            "live_params"]
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.2f}".format):
        print(lb[cols].to_string(index=False))
    print(f"\nเกณฑ์ multiple-testing: t ต้อง > {lb['t_null_max'].iloc[0]:.2f} "
          f"(ค่าคาดหวังของ t สูงสุดจาก {len(lb)} การทดสอบที่ไม่มี edge)")


if __name__ == "__main__":
    main()
