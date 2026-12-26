"""โหลด history M15 ยาวจาก Dukascopy (ฟรี, จำกัดความถี่ → ช้าโดยตั้งใจ, resume ได้)

python -m cfl.scripts.duka_download --symbols XAUUSD --start 2008-01-01
python -m cfl.scripts.duka_download --symbols XAUUSD,EURUSD,GBPUSD,USDJPY,AUDUSD --start 2008-01-01 --interval 3
ข้อมูลไปที่ data/fx/dukascopy/  log ที่ data/fx/dukascopy/download.log
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta

from cfl.fx import dukascopy, instruments


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="XAUUSD")
    ap.add_argument("--start", default="2008-01-01")
    ap.add_argument("--end", default=(date.today() - timedelta(days=1)).isoformat())
    ap.add_argument("--interval", type=float, default=2.5, help="วินาทีขั้นต่ำระหว่าง request")
    a = ap.parse_args()
    cfg = instruments.load()
    out = cfg.data_dir / "dukascopy"
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(out / "download.log"), logging.StreamHandler()])
    dl = dukascopy.Downloader(out, interval_s=a.interval)
    for s in a.symbols.split(","):
        n = dl.run(s, date.fromisoformat(a.start), date.fromisoformat(a.end))
        df = dukascopy.load(out, s)
        logging.info("%s เสร็จ: ใหม่ %d วัน | รวม %s แท่ง M15 %s → %s", s, n, 0 if df is None else len(df),
                     None if df is None else df.index.min(), None if df is None else df.index.max())


if __name__ == "__main__":
    main()
