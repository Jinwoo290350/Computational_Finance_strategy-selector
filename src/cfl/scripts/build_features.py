"""สร้าง feature matrix: python -m cfl.scripts.build_features [--symbols SPY,AAPL] [--skip-lookahead-check]

output: data/features/feature_matrix.parquet — MultiIndex (symbol, timestamp)
"""

from __future__ import annotations

import argparse
import logging

from cfl import config
from cfl.features import base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", help="comma-separated, default = ทั้ง universe ที่มีข้อมูล")
    parser.add_argument("--skip-lookahead-check", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = config.load()
    symbols = args.symbols.upper().split(",") if args.symbols else None

    matrix = base.build_feature_matrix(settings, symbols=symbols)
    n_symbols = matrix.index.get_level_values("symbol").nunique()
    print(f"\nfeature matrix: {matrix.shape[0]} rows x {matrix.shape[1]} features "
          f"({n_symbols} symbols)")
    nan_pct = (matrix.isna().mean() * 100).sort_values(ascending=False)
    print("\nNaN% per column (top 10):")
    print(nan_pct.head(10).round(1).to_string())

    if not args.skip_lookahead_check:
        sym = symbols[0] if symbols else "SPY"
        ok = base.check_no_lookahead(settings, symbol=sym)
        if not ok:
            raise SystemExit("LOOK-AHEAD LEAK DETECTED — ห้ามใช้ matrix นี้จนกว่าจะแก้")
        print(f"\nno-look-ahead mutation test ({sym}): PASSED")


if __name__ == "__main__":
    main()
