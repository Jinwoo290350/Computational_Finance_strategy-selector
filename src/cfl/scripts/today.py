"""Daily signal: วันนี้ระบบบอกให้ทำอะไร
python -m cfl.scripts.today [--symbols SPY,QQQ]

workflow รายวัน (หลังตลาดปิด):
  1. python -m cfl.scripts.download_daily --update        (ต้องเปิด TWS)
  2. python -m cfl.scripts.download_aux --symbols ...     (IV/VIX ล่าสุด)
  3. python -m cfl.scripts.build_features
  4. python -m cfl.scripts.fit_regimes                    (regime ถึงวันล่าสุด)
  5. python -m cfl.scripts.today                          (อ่านคำตอบ)

หมายเหตุ: signal ณ วันล่าสุด = ตำแหน่งที่ควรถือ "พรุ่งนี้เปิดตลาด" ตาม convention
signal-at-close → trade-at-next-open ของทั้งระบบ
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from cfl import config
from cfl.data import store
from cfl.features import base as feature_base
from cfl.results import db as results_db
from cfl.scripts.fit_regimes import STATE_NAMES
from cfl.strategies import RegimeSelector

STALE_DAYS = 5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default="SPY,QQQ")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    settings = config.load()
    matrix = feature_base.load_feature_matrix(settings)
    con = results_db.connect(settings)
    regimes = results_db.load_regime_labels(con)
    if regimes.empty:
        raise SystemExit("ไม่มี regime labels — รัน fit_regimes ก่อน")

    now = pd.Timestamp.now(tz="UTC")
    label_age = (now - regimes.index.max()).days
    state = int(regimes.iloc[-1])
    print(f"regime ล่าสุด ({regimes.index.max().date()}): "
          f"state {state} = {STATE_NAMES.get(state, '?').upper()}")
    if label_age > STALE_DAYS:
        print(f"⚠ regime label เก่า {label_age} วัน — รัน download_daily --update แล้ว "
              "build_features + fit_regimes ใหม่")

    for symbol in args.symbols.upper().split(","):
        ohlcv = store.load(settings.paths.parquet_dir, symbol, "1 day")
        if ohlcv is None:
            print(f"\n{symbol}: no data")
            continue
        data_age = (now - ohlcv.index.max()).days
        features = None
        if matrix is not None and symbol in matrix.index.get_level_values("symbol"):
            features = matrix.xs(symbol, level="symbol").copy()
            features["regime_state"] = regimes.reindex(features.index)

        selector = RegimeSelector()   # param default (production ควร freeze จาก walkforward)
        d = selector.explain_last(ohlcv, features)

        action = "LONG" if d["target_position"] > 0 else "CASH"
        print(f"\n=== {symbol} @ {d['date'].date()} "
              f"(ข้อมูลอายุ {data_age} วัน{' ⚠ STALE' if data_age > STALE_DAYS else ''}) ===")
        print(f"  คำตอบ: {action}  (ตาม {d['chosen_base']})")
        print(f"  per-regime Sharpe scores (expanding ถึงเมื่อวาน, regime="
              f"{STATE_NAMES.get(int(d['regime_state']), '?') if d['regime_state'] is not None else '?'}):")
        for name, score in d["scores"].items():
            sig = d["base_signals"].get(name, 0.0)
            mark = " ← เลือกตัวนี้" if name == d["chosen_base"] else ""
            print(f"    {name:24s} score={score if score is not None else '—':>8}  "
                  f"signal={'LONG' if sig > 0 else 'flat'}{mark}")


if __name__ == "__main__":
    main()
