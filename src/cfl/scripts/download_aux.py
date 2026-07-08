"""ดึง aux data: python -m cfl.scripts.download_aux [--symbols SPY,AAPL]

ไม่ระบุ --symbols = VIX/VIX3M/SKEW อย่างเดียว; ระบุแล้วดึง IV/HV จาก IB ด้วย
"""

from __future__ import annotations

import argparse
import logging

from cfl import config
from cfl.data import aux_sources
from cfl.data.ib_client import IBClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", help="comma-separated — ดึง IV/HV จาก IB ให้ symbols เหล่านี้")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = config.load()

    vol = aux_sources.download_vol_indices(settings)
    print(f"vol indices: {len(vol)} rows [{', '.join(vol.columns)}]")

    if args.symbols:
        wanted = set(args.symbols.upper().split(","))
        entries = [e for e in settings.universe if e.symbol in wanted]
        unknown = wanted - {e.symbol for e in entries}
        if unknown:
            parser.error(f"symbols not in universe.yaml: {sorted(unknown)}")
        with IBClient(settings) as client:
            for entry in entries:
                df = aux_sources.download_iv_hv(client, settings, entry)
                cols = ", ".join(df.columns) if not df.empty else "EMPTY"
                print(f"{entry.symbol} IV/HV: {len(df)} rows [{cols}]")


if __name__ == "__main__":
    main()
