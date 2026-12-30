"""Kill tests — ด่านทำลายไอเดียหลัง backtest (ไอเดียที่ดูดีมักตายที่นี่ ซึ่งดีกว่าไปตายในบัญชีจริง)

ทุกข้อถามคำถามเดียว: "กำไรนี้ยังอยู่ไหม ถ้าโลกไม่เป็นใจเท่าใน backtest?"
- late_1 / late_2   เข้าช้าไป 1–2 แท่ง (ข้อมูลช้า, กดไม่ทัน) — edge ที่หายเมื่อช้า 15 นาที = edge จาก fill ที่ได้ไม่จริง
- double_cost      ต้นทุน ×2 (spread กว้างตอนข่าว, slippage)
- drop_top5        ตัดไม้กำไรสูงสุด 5% — กำไรต้องไม่ได้มาจากไม่กี่ไม้ที่ฟลุก
- sign_flip        สุ่มกลับเครื่องหมายผลรายวัน: ถ้าผลจริงไม่เด่นกว่าการสุ่ม = แยกจากโชคไม่ออก (p ≤ 0.05)
- halves           ครึ่งแรกและครึ่งหลังต้องบวกทั้งคู่
- periods_positive ปี (หรือไตรมาส ถ้าข้อมูล < 4 ปี) ที่บวก ≥ 60%
- one_hour / one_period  ไม่มีชั่วโมงเข้าไม้เดียวหรือช่วงเวลาเดียวกินกำไรเกินครึ่ง
- exit_grid        เปลี่ยน TP/ถือนาน ไปรอบๆ ค่าเดิม ≥ 2/3 ของจุดยังบวก (ไม่ใช่จุดเดียวที่บังเอิญดี)
- se_lower         ค่าเฉลี่ยต่อไม้ลบ 1 SE แล้วยัง > 0

ไม้ที่กำไรเกิน 5R ถูกตัดที่ 5R ก่อนคำนวณ (กันไม้เดียวพาค่าเฉลี่ย)
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd

from cfl.fx import engine

CAP_R = 5.0
TZ = "America/New_York"


def capped(trades: pd.DataFrame, col: str = "r") -> pd.Series:
    return trades[col].clip(upper=CAP_R)


def daily_r(trades: pd.DataFrame, tz: str = TZ) -> pd.Series:
    """ผลรวม R ต่อวัน (ตามวันที่เข้าไม้ เวลา NY) — หน่วยที่ใช้วัด t รายวันและ correlation"""
    if len(trades) == 0:
        return pd.Series(dtype=float)
    d = pd.to_datetime(trades["entry_time"], utc=True).dt.tz_convert(tz).dt.date
    return capped(trades).groupby(d.to_numpy()).sum()


def t_day(trades: pd.DataFrame) -> float:
    d = daily_r(trades)
    if len(d) < 2 or d.std(ddof=1) == 0:
        return float("nan")
    return float(d.mean() / d.std(ddof=1) * math.sqrt(len(d)))


def daily_corr(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """correlation ของผลรายวัน (วันที่ไม่มีไม้ = 0) — > 0.4 = ไอเดียซ้ำกับของเดิม ไม่ได้กระจายความเสี่ยง"""
    da, db = daily_r(a), daily_r(b)
    df = pd.concat([da, db], axis=1).fillna(0.0)
    if len(df) < 10 or df.iloc[:, 0].std() == 0 or df.iloc[:, 1].std() == 0:
        return float("nan")
    return float(df.corr().iloc[0, 1])


def sign_flip_p(trades: pd.DataFrame, n_perm: int = 2000, seed: int = 0) -> float:
    d = daily_r(trades).to_numpy()
    if len(d) < 10:
        return float("nan")
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(axis=1)
    return float(((null >= d.mean()).sum() + 1) / (n_perm + 1))


def _late(setup: engine.Setup, k: int) -> engine.Setup:
    return replace(setup, signal=setup.signal.shift(k).fillna(0), sl_dist=setup.sl_dist.shift(k))


def _avg(trades: pd.DataFrame) -> float:
    return float(capped(trades).mean()) if len(trades) else float("nan")


def _ok(v: float, need: float, ge: bool = True) -> bool:
    return bool(pd.notna(v) and (v >= need if ge else v <= need))


def kill_tests(ohlc: pd.DataFrame, setup: engine.Setup, spread: float,
               trades: pd.DataFrame | None = None, *, n_perm: int = 2000, seed: int = 0,
               since: pd.Timestamp | None = None) -> dict:
    """since = นับเฉพาะไม้ที่เข้าตั้งแต่เวลานี้ (ohlc ก่อนหน้านั้นใช้ warm-up indicator เท่านั้น)"""
    def run(s: engine.Setup) -> pd.DataFrame:
        t, _ = engine.run(ohlc, s, spread)
        return t if since is None else t[pd.to_datetime(t["entry_time"], utc=True) >= since]

    if trades is None:
        trades = run(setup)
    tests: list[dict] = []

    def add(name: str, value, ok: bool, need: str, note: str = "") -> None:
        tests.append({"test": name, "value": None if value is None or (isinstance(value, float) and math.isnan(value))
                      else round(float(value), 4), "need": need, "ok": bool(ok), **({"note": note} if note else {})})

    n = len(trades)
    if n < 20:
        return {"n": n, "tests": [], "passed": 0, "total": 0, "survives": False,
                "note": "ไม้น้อยกว่า 20 — ยังไม่พอจะทดสอบ"}
    r = capped(trades)

    for k in (1, 2):
        tl = run(_late(setup, k))
        v = _avg(tl)
        add(f"late_{k}", v, _ok(v, 0, True) and v > 0, "> 0 R/ไม้", f"เข้าช้า {k} แท่ง n={len(tl)}")

    v = float((trades["r_gross"] - 2 * trades["cost_r"]).clip(upper=CAP_R).mean())
    add("double_cost", v, v > 0, "> 0 R/ไม้")

    k = max(1, math.ceil(0.05 * n))
    v = float(r.sort_values().iloc[:-k].mean())
    add("drop_top5", v, v > 0, "> 0 R/ไม้", f"ตัด {k} ไม้กำไรสูงสุด")

    p = sign_flip_p(trades, n_perm, seed)
    add("sign_flip", p, _ok(p, 0.05, False), "p ≤ 0.05")

    et = pd.to_datetime(trades["entry_time"], utc=True)
    span = ohlc.index[ohlc.index >= since] if since is not None else ohlc.index
    mid = span[len(span) // 2]
    h1, h2 = _avg(trades[et < mid]), _avg(trades[et >= mid])
    add("halves", min(h1, h2), h1 > 0 and h2 > 0, "ทั้งสองครึ่ง > 0", f"ครึ่งแรก {h1:+.3f} / ครึ่งหลัง {h2:+.3f}")

    span_y = (span[-1] - span[0]).days / 365.25
    loc = et.dt.tz_convert(TZ)
    per = (loc.dt.year if span_y >= 4 else loc.dt.year.astype(str) + "Q" + loc.dt.quarter.astype(str)).to_numpy()
    by_per = r.groupby(per).sum()
    v = float((by_per > 0).mean())
    add("periods_positive", v, v >= 0.6, "≥ 60%", f"{'ปี' if span_y >= 4 else 'ไตรมาส'} {int((by_per > 0).sum())}/{len(by_per)}")

    total = float(r.sum())
    by_hour = r.groupby(loc.dt.hour.to_numpy()).sum()
    for name, g, unit in (("one_hour", by_hour, "ชั่วโมง"), ("one_period", by_per, "ช่วง")):
        share = float(g.max() / total) if total > 0 else float("nan")
        add(name, share, total > 0 and share <= 0.5, "≤ 50% ของกำไรรวม",
            f"{unit} {g.idxmax()} ทำได้ {g.max():+.1f}R จาก {total:+.1f}R" if total > 0 else "กำไรรวม ≤ 0")

    grid = []
    for tp in sorted({1.0, 1.5, 2.0, 2.5, 3.0, setup.tp_r}):
        for mb in sorted({max(1, setup.max_bars // 2), setup.max_bars, setup.max_bars * 2}):
            tg = run(replace(setup, tp_r=tp, max_bars=mb))
            grid.append(_avg(tg))
    g = np.array([x for x in grid if pd.notna(x)])
    v = float((g > 0).mean()) if len(g) else float("nan")
    add("exit_grid", v, _ok(v, 2 / 3), "≥ 67% ของจุดบวก", f"{int((g > 0).sum())}/{len(g)} จุด (TP × ถือนาน)")

    se = float(r.std(ddof=1) / math.sqrt(n))
    add("se_lower", float(r.mean()) - se, float(r.mean()) - se > 0, "> 0", f"เฉลี่ย {r.mean():+.3f} − SE {se:.3f}")

    passed = sum(t["ok"] for t in tests)
    return {"n": n, "avg_r_capped": round(float(r.mean()), 4), "t_day": round(t_day(trades), 3),
            "tests": tests, "passed": passed, "total": len(tests), "survives": passed == len(tests),
            "failed": [t["test"] for t in tests if not t["ok"]]}
