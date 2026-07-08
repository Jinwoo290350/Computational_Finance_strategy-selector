"""ดึง daily bars: python -m cfl.scripts.download_daily --symbols SPY,AAPL --check

ไม่ระบุ --symbols = ทั้ง universe; --update = incremental แทน full refresh
"""

from __future__ import annotations

import argparse
import logging

from cfl import config
from cfl.data import downloader, quality, store
from cfl.data.ib_client import IBClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", help="comma-separated, default = ทั้ง universe")
    parser.add_argument("--check", action="store_true", help="พิมพ์ quality report")
    parser.add_argument("--update", action="store_true", help="incremental update")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = config.load()

    wanted = set(args.symbols.upper().split(",")) if args.symbols else None
    entries = [e for e in settings.universe if wanted is None or e.symbol in wanted]
    if wanted:
        unknown = wanted - {e.symbol for e in entries}
        if unknown:
            parser.error(f"symbols not in universe.yaml: {sorted(unknown)}")

    reports = []
    with IBClient(settings) as client:
        for entry in entries:
            if args.update:
                df = downloader.update_incremental(client, settings, entry, "1 day")
            else:
                df = downloader.download_daily(client, settings, entry)
            reports.append(quality.check(df, entry.symbol, "1 day"))

    if args.check:
        print()
        for r in reports:
            print(quality.format_report(r))
    failed = [r["symbol"] for r in reports if not r.get("ok")]
    if failed:
        raise SystemExit(f"quality FAIL: {failed}")
    print(f"\ndone: {len(reports)} symbols OK -> {settings.paths.parquet_dir}/1d/")


if __name__ == "__main__":
    main()
