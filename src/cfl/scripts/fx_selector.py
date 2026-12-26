"""ทดสอบตัวเลือกกลยุทธ์ตาม regime แบบ walk-forward เทียบ baseline แล้วบันทึกว่า "ผ่านด่าน" ไหม

python -m cfl.scripts.fx_selector                       # ตาม config research.source
python -m cfl.scripts.fx_selector --source dukascopy --symbols XAUUSD

ด่าน (ต้องผ่านทุกข้อ บอทถึงจะใช้ strategies: selector):
  selector R/ไม้ > positive R/ไม้ + 0.01,  t ของ selector > 1.0,  ไม้ที่เลือก ≥ 200
ผลบันทึกที่ data/fx/selector[_source].json
"""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from cfl.fx import data, instruments, regime, research, selector


def gate(summary: dict) -> tuple[bool, list[str]]:
    s, p = summary.get("selector", {}), summary.get("positive", {})
    why = []
    if not s or not s.get("n"):
        return False, ["ไม่มีไม้ที่ถูกเลือก"]
    base = p.get("avg_r")
    base = base if isinstance(base, float) and base == base else 0.0   # positive ไม่เทรดเลย = 0R
    if not (s["avg_r"] > base + 0.01):
        why.append(f"R/ไม้ {s['avg_r']:+.3f} ไม่ชนะ positive {base:+.3f} + 0.01")
    if not (s["t"] == s["t"] and s["t"] > 1.0):
        why.append(f"t = {s['t']:.2f} ≤ 1.0")
    if s["n"] < 200:
        why.append(f"ไม้ที่เลือก {s['n']} < 200")
    return not why, why


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["massive", "dukascopy", "mt5"])
    ap.add_argument("--symbols")
    ap.add_argument("--k", type=float, default=50.0)
    ap.add_argument("--min-edge", type=float, default=0.03)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    cfg = instruments.load()
    src = a.source or data.history_source(cfg)
    _, trades = research.load(cfg, src)
    if trades is None or trades.empty:
        raise SystemExit(f"ไม่มี oos_trades ของ {src} — รัน python -m cfl.scripts.fx_research --source {src}")
    if a.symbols:
        trades = trades[trades["symbol"].isin(a.symbols.split(","))]
    regs = {s: regime.regimes(data.load_history(cfg, s, src)) for s in trades["symbol"].unique()}
    lab = selector.label_trades(trades, regs)
    scfg = selector.SelectorConfig(k=a.k, min_edge=a.min_edge)
    wf = selector.walk_forward(lab, scfg)
    ok, why = gate(wf["summary"])

    print(f"แหล่ง {src} | ไม้ OOS {len(lab):,} | {lab['entry_time'].min():%Y-%m} → {lab['entry_time'].max():%Y-%m}"
          f" | k={scfg.k} min_edge={scfg.min_edge} fold={scfg.fold_months} เดือน")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
        print(pd.DataFrame(wf["summary"]).T[["n", "avg_r", "total_r", "t", "max_dd_r", "years_positive"]])
    print("\nด่าน:", "✅ ผ่าน — บอทใช้ strategies: selector ได้" if ok else "❌ ไม่ผ่าน — " + "; ".join(why))

    picks = {}
    for sym in lab["symbol"].unique():
        cur = regime.current(data.load_history(cfg, sym, src), pd.Timestamp.now(tz="UTC"))
        now = selector.decide_now(lab, scfg, sym, cur)
        picks[sym] = {"regime": cur, "play": now[now["play"]]["strategy"].tolist() if len(now) else [],
                      "scores": now[["strategy", "score", "m_strategy", "n_trend", "n_vol"]].round(4)
                      .to_dict("records") if len(now) else []}
        print(f"\n{sym} regime {cur.get('trend')}/{cur.get('vol')} → เล่น: {picks[sym]['play'] or 'ไม่มี'}")
    out = {"source": src, "generated": pd.Timestamp.now(tz="UTC").isoformat(), "config": scfg.__dict__,
           "summary": wf["summary"], "passes_gate": ok, "gate_fail": why, "picks_now": picks}
    path = cfg.data_dir / f"selector{research._suffix(src)}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    print(f"\nบันทึก {path}")


if __name__ == "__main__":
    main()
