"""ดึง intraday bars แบบ loop-back:
python -m cfl.scripts.download_intraday --symbols SPY --tf "1 hour" --years 2
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from cfl import config
from cfl.data import downloader, quality
from cfl.data.ib_client import IBClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", required=True, help="comma-separated")
    parser.add_argument("--tf", default="1 hour", choices=["1 hour", "5 mins"])
    parser.add_argument("--years", type=float, default=2.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = config.load()

    wanted = set(args.symbols.upper().split(","))
    entries = [e for e in settings.universe if e.symbol in wanted]
    unknown = wanted - {e.symbol for e in entries}
    if unknown:
        parser.error(f"symbols not in universe.yaml: {sorted(unknown)}")

    target_start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=int(args.years * 365))

    with IBClient(settings) as client:
        for entry in entries:
            df = downloader.download_intraday(
                client, settings, entry, bar_size=args.tf, target_start=target_start
            )
            print(quality.format_report(quality.check(df, entry.symbol, args.tf)))


if __name__ == "__main__":
    main()
