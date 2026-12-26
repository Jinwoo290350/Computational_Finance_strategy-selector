"""ตอนนี้ตลาดอยู่ช่วงไหน + แต่ละคู่ เล่น/ไม่เล่น — สำหรับดูใน terminal (หรือให้ Claude รันให้)

python -m cfl.scripts.fx_now
python -m cfl.scripts.fx_now --balance 1000
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from cfl.fx import advisor, data, instruments, news, research, sessions

ICON = {advisor.GO: "🟢", advisor.CAUTION: "🟡", advisor.NO: "🔴"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols")
    ap.add_argument("--balance", type=float, default=1000.0, help="ทุน (USD) ใช้คำนวณ lot")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    cfg = instruments.load()
    tz = cfg.display_tz
    now = pd.Timestamp.now(tz="UTC")
    loc = now.tz_convert(tz)

    ph, desc = sessions.phase(now)
    print(f"\n⏰ {loc:%a %d %b %Y %H:%M} ({tz})  |  NY {now.tz_convert('America/New_York'):%H:%M}"
          f"  London {now.tz_convert('Europe/London'):%H:%M}  Tokyo {now.tz_convert('Asia/Tokyo'):%H:%M}")
    print(f"📍 {ph} — {desc}")
    act = sessions.active_sessions(now)
    print("   session ที่เปิด: " + (", ".join(s.label for s in act) or "-"))
    for t, label in sessions.upcoming(now, tz, hours=12)[:6]:
        print(f"   {t:%H:%M}  {label}")

    lb, _ = research.load(cfg)
    nw = news.load(cfg.data_dir / "news_thisweek.json")
    quotes = data.load_mt5_quotes(cfg)
    syms = a.symbols.split(",") if a.symbols else list(cfg.instruments)
    risk = cfg.research.get("risk_per_trade_pct", 0.5)
    for s in syms:
        inst = cfg.instruments[s]
        bars = data.load_bars(cfg, inst, live=True)
        if bars is None:
            print(f"\n{s}: ไม่มีข้อมูล")
            continue
        v = advisor.assess(cfg, inst, bars, lb, nw, now, quotes.get(s))
        vol = v.vol
        print(f"\n{ICON[v.level]} {s} ({inst.name}) {v.price:.{inst.digits()}f} → {v.label}"
              f"   [{v.source}]")
        print(f"   ATR(H1) {vol['atr_h1_pips']:.0f} pips (percentile {vol['atr_pct']:.0f}) | "
              f"วันนี้วิ่ง {vol['today_range_pips']:.0f}/{vol['adr20_pips']:.0f} pips ADR | spread {v.spread_pips:.1f}")
        if v.note:
            print(f"   ข้อมูล: {v.note}")
        for lvl, txt in v.reasons:
            print(f"   {ICON[lvl]} {txt}")
        for st in v.strategies[:3]:
            stt = st.state
            if not stt:
                line = "ไม่มี setup ตอนนี้"
            else:
                side = "BUY" if stt["side"] > 0 else "SELL"
                lot = advisor.lot_for_risk(inst, v.price, stt["sl_dist"], a.balance, risk)
                d = inst.digits()
                head = "ถืออยู่" if stt["status"] == "open" else "สัญญาณใหม่ (เข้าแท่งถัดไป)"
                line = (f"{head} {side} @{stt['entry']:.{d}f} SL {stt['sl']:.{d}f} TP {stt['tp']:.{d}f}"
                        f"  → lot {lot:.2f} (ทุน ${a.balance:,.0f} เสี่ยง {risk}%)")
            print(f"   · {st.label:<28} OOS {st.oos['exp_r']:+.2f}R n={st.oos['n']:.0f} | {line}")
    print("\n⚠️  ผลจากกฎของระบบ + backtest ไม่ใช่คำแนะนำการลงทุน — ทดสอบบนบัญชี demo ก่อนเสมอ")


if __name__ == "__main__":
    main()
