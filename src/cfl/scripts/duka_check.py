"""เทียบ Dukascopy (BID) กับ Massive (mid) ช่วงที่ซ้อนกัน — ก่อนเชื่อ history ยาว

python -m cfl.scripts.duka_check            # Dukascopy
python -m cfl.scripts.duka_check mt5        # history ยาวจาก MT5
ตัวชี้วัด: ความครอบคลุมแท่ง, correlation ของผลตอบแทน M15, ส่วนต่างราคา (BID ควรต่ำกว่า mid ~ครึ่ง spread),
อัตราส่วน range (high-low) — ผ่านเมื่อ corr > 0.95 และ range ratio 0.8–1.25
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cfl.fx import data, instruments


def compare(duka: pd.DataFrame, mas: pd.DataFrame, pip: float) -> dict:
    lo, hi = max(duka.index.min(), mas.index.min()), min(duka.index.max(), mas.index.max())
    d, m = duka[(duka.index >= lo) & (duka.index <= hi)], mas[(mas.index >= lo) & (mas.index <= hi)]
    j = d.join(m, lsuffix="_d", rsuffix="_m", how="inner")
    if len(j) < 1000:
        return {"overlap_bars": len(j), "ok": False, "why": "ช่วงซ้อนน้อยเกินไป"}
    rd, rm = np.log(j["close_d"]).diff(), np.log(j["close_m"]).diff()
    corr = float(pd.concat([rd, rm], axis=1).dropna().corr().iloc[0, 1])
    diff_pips = float(((j["close_d"] - j["close_m"]) / pip).median())
    rr = float(((j["high_d"] - j["low_d"]) / (j["high_m"] - j["low_m"]).replace(0, np.nan)).median())
    out = {"overlap": f"{lo:%Y-%m-%d} → {hi:%Y-%m-%d}", "overlap_bars": len(j),
           "coverage_duka_vs_massive": round(len(j) / max(len(m), 1), 3),
           "ret_corr": round(corr, 4), "median_close_diff_pips": round(diff_pips, 2),
           "median_range_ratio": round(rr, 3)}
    out["ok"] = corr > 0.95 and 0.8 <= rr <= 1.25
    return out


def main() -> None:
    cfg = instruments.load()
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else "dukascopy"     # หรือ mt5
    for s, inst in cfg.instruments.items():
        d = data.load_history(cfg, s, src)
        m = data.load_massive(cfg, s)
        if d is None or m is None:
            print(f"{s}: ยังไม่มีข้อมูล ({src if d is None else 'massive'})")
            continue
        r = compare(d, m, inst.pip)
        print(f"{'✅' if r['ok'] else '❌'} {s}: {src} {d.index.min():%Y-%m-%d}→{d.index.max():%Y-%m-%d} "
              f"({len(d):,} แท่ง) | {r}")


if __name__ == "__main__":
    main()
