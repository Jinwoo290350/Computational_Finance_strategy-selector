"""ดึง M15 ย้อนหลังของ FX/ทองจาก Massive → data/fx/massive/15m/

python -m cfl.scripts.fx_download              # ทุกคู่ใน config/fx.yaml, 3 ปี
python -m cfl.scripts.fx_download --update     # เติมเฉพาะส่วนที่ขาด
"""

from __future__ import annotations

import argparse
import logging
import time

from cfl.fx import data, instruments


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", help="คั่นด้วย comma (default ทุกตัวใน fx.yaml)")
    ap.add_argument("--years", type=float)
    ap.add_argument("--update", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = instruments.load()
    syms = a.symbols.split(",") if a.symbols else list(cfg.instruments)
    for i, s in enumerate(syms):
        if i:
            time.sleep(data.FREE_TIER_SLEEP)
        df = data.download_massive(cfg, cfg.instruments[s], years=a.years, update=a.update)
        if len(df):
            print(f"{s}: {len(df):,} bars  {df.index.min():%Y-%m-%d} → {df.index.max():%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
