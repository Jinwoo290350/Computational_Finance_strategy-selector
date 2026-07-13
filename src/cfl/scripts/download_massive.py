"""ดึง EOD จาก Massive.com (เดิม Polygon.io):
python -m cfl.scripts.download_massive --symbols SPY,QQQ [--years 10] [--check]

--check = เทียบ daily returns กับข้อมูล IB (จับ split/adjust เพี้ยน)
free tier 5 calls/นาที — script sleep 13 วิ ระหว่าง symbol อัตโนมัติ
"""

from __future__ import annotations

import argparse
import logging
import time

from cfl import config
from cfl.data import massive_source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", help="comma-separated, default = ทั้ง universe")
    parser.add_argument("--years", type=int, default=10)
    parser.add_argument("--check", action="store_true", help="เทียบกับข้อมูล IB")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = config.load()
    client = massive_source.make_client()

    symbols = (args.symbols.upper().split(",") if args.symbols
               else settings.universe_symbols())
    for i, symbol in enumerate(symbols):
        df = massive_source.download_daily(client, settings, symbol, years=args.years)
        print(f"{symbol}: {len(df)} bars -> data/parquet/massive/1d/{symbol}.parquet")
        if args.check:
            r = massive_source.cross_check_vs_ib(settings, symbol)
            if r:
                flag = "⚠" if r["suspect_days"] else "OK"
                print(f"  [{flag}] vs IB ({r['days_compared']}d): "
                      f"max Δreturn/วัน {r['max_daily_return_diff']:.4%}, "
                      f"วันน่าสงสัย(>0.5%): {r['suspect_days']}")
        if i < len(symbols) - 1:
            time.sleep(massive_source.FREE_TIER_SLEEP)  # free tier 5 calls/min


if __name__ == "__main__":
    main()
