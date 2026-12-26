"""Walk-forward ของกลยุทธ์ระยะสั้น → leaderboard "ตอนนี้อะไรได้ผลดีสุด"

วิธี (ซื่อสัตย์กับตัวเอง):
1. ทุก (symbol, strategy, param combo) backtest ครั้งเดียวบนข้อมูลทั้งหมด — strategy เป็น causal
   (มี mutation test) และ engine เดินทีละ bar ดังนั้นไม้ที่ entry อยู่ในช่วงไหนก็คือไม้ที่จะเกิดจริงในช่วงนั้น
2. rolling folds: เลือก combo ที่ t-stat ดีสุดบน train (train_months) → ใช้กับ test (test_months) ถัดไป
   ถ้าไม่มี combo ไหนทำกำไรบน train เลย = นั่งดู (ไม่เทรด fold นั้น) — เป็นกฎที่ใช้จริงได้
3. รวมไม้ OOS ทุก fold = ผลที่เชื่อถือได้; "ล่าสุด" = OOS ใน recent_days วันท้าย
4. param ที่ใช้ "ตอนนี้" = เลือกจาก train window ล่าสุดที่จบ ณ ปัจจุบัน
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from cfl.backtest.metrics import expected_max_sharpe
from cfl.fx import engine
from cfl.fx.instruments import FxConfig, Instrument
from cfl.fx.sessions import SESSIONS, session_bounds
from cfl.fx.strategies import STRATEGIES, FxStrategy

log = logging.getLogger(__name__)


def _t(trades: pd.DataFrame) -> float:
    s = engine.stats(trades)
    return s["t_stat"] if s["n"] and pd.notna(s["t_stat"]) else -np.inf


def entry_session(ts: pd.Series) -> pd.Series:
    """session หลักตอน entry (overlap นับเป็น session ที่เปิดทีหลัง: London>Tokyo, NY>London)"""
    out = pd.Series("off", index=ts.index)
    for s in SESSIONS:
        for i, t in ts.items():
            loc = t.tz_convert(s.tz)
            o, c = session_bounds(s, loc.date())
            if o <= t < c:
                out[i] = s.key
    return out


def walk_forward(df: pd.DataFrame, inst: Instrument, strat: FxStrategy,
                 train_m: int, test_m: int, min_train: int) -> dict:
    all_trades = {}
    for i, p in enumerate(strat.grid):
        tr, _ = engine.run(df, strat.setup(df, **p), inst.spread)
        all_trades[i] = tr

    start, end = df.index.min(), df.index.max()
    t0 = start + pd.DateOffset(months=train_m)
    oos, folds = [], []
    while t0 < end:
        t1 = min(t0 + pd.DateOffset(months=test_m), end + pd.Timedelta(minutes=1))
        tr0 = t0 - pd.DateOffset(months=train_m)
        best, best_t = None, 0.0
        for i, tr in all_trades.items():
            w = tr[(tr["entry_time"] >= tr0) & (tr["entry_time"] < t0)]
            if len(w) >= min_train and (tt := _t(w)) > best_t:
                best, best_t = i, tt
        if best is not None:
            tr = all_trades[best]
            oos.append(tr[(tr["entry_time"] >= t0) & (tr["entry_time"] < t1)].assign(combo=best))
        folds.append({"test_start": t0, "combo": best, "train_t": best_t})
        t0 = t1

    # param สำหรับใช้ตอนนี้
    tr0 = end - pd.DateOffset(months=train_m)
    live, live_t = None, 0.0
    for i, tr in all_trades.items():
        w = tr[tr["entry_time"] >= tr0]
        if len(w) >= min_train and (tt := _t(w)) > live_t:
            live, live_t = i, tt

    oos_df = pd.concat(oos, ignore_index=True) if oos else pd.DataFrame(columns=engine.TRADE_COLS)
    return {"oos": oos_df, "folds": folds, "live_combo": live, "live_train_t": live_t,
            "oos_start": start + pd.DateOffset(months=train_m)}


def run_all(cfg: FxConfig, bars: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rc = cfg.research
    recent_days = rc.get("recent_days", 120)
    rows, trades = [], []
    for sym, df in bars.items():
        inst = cfg.instruments[sym]
        recent_from = df.index.max() - pd.Timedelta(days=recent_days)
        for key, strat in STRATEGIES.items():
            wf = walk_forward(df, inst, strat, rc.get("train_months", 6),
                              rc.get("test_months", 2), rc.get("min_train_trades", 20))
            oos = wf["oos"]
            full, rec = engine.stats(oos), engine.stats(oos[oos["entry_time"] >= recent_from])
            best_sess, by_sess = None, {}
            if len(oos):
                oos = oos.assign(session=entry_session(oos["entry_time"]))
                g = oos.groupby("session")["r"].agg(["mean", "count"])
                by_sess = {k: (round(v["mean"], 3), int(v["count"])) for k, v in g.iterrows()}
                ok = g[g["count"] >= 10]
                if len(ok):
                    best_sess = ok["mean"].idxmax()
                trades.append(oos.assign(symbol=sym, strategy=key))
            live = strat.grid[wf["live_combo"]] if wf["live_combo"] is not None else None
            rows.append({
                "symbol": sym, "strategy": key,
                **{f"oos_{k}": v for k, v in full.items()},
                **{f"recent_{k}": v for k, v in rec.items()},
                "live_params": json.dumps(live) if live else None,
                "live_train_t": wf["live_train_t"],
                "folds_traded": sum(f["combo"] is not None for f in wf["folds"]),
                "folds_total": len(wf["folds"]),
                "best_session": best_sess,
                "by_session": json.dumps(by_sess),
                "oos_start": wf["oos_start"],
            })
            log.info("%s %-15s OOS n=%d exp=%.3fR t=%.2f | recent n=%d exp=%.3fR",
                     sym, key, full["n"], full["exp_r"] if full["n"] else 0,
                     full["t_stat"] if full["n"] > 1 else 0, rec["n"],
                     rec["exp_r"] if rec["n"] else 0)

    lb = pd.DataFrame(rows)
    # เกณฑ์ multiple testing: t ที่คาดว่าจะได้ "สูงสุด" จาก N ตัวที่ไม่มี edge จริง
    n_tests = len(lb)
    lb["t_null_max"] = expected_max_sharpe(1.0, n_tests)
    lb["edge_ok"] = (lb["oos_t_stat"] > lb["t_null_max"]) & (lb["oos_n"] >= 50) & (lb["oos_pf"] > 1.05)
    lb["score_now"] = (lb["oos_t_stat"].fillna(0).clip(lower=-3) * 0.5
                       + lb["recent_t_stat"].fillna(0).clip(lower=-3) * 0.5)
    lb = lb.sort_values(["symbol", "score_now"], ascending=[True, False]).reset_index(drop=True)
    tr = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    return lb, tr


def _suffix(source: str | None) -> str:
    return "" if source in (None, "", "massive") else f"_{source}"


def save(cfg: FxConfig, lb: pd.DataFrame, trades: pd.DataFrame, source: str | None = None) -> None:
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    sfx = _suffix(source)
    lb.to_parquet(cfg.data_dir / f"leaderboard{sfx}.parquet")
    trades.to_parquet(cfg.data_dir / f"oos_trades{sfx}.parquet")


def load(cfg: FxConfig, source: str | None = None) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """source=None → ตาม config research.source (massive = ไฟล์เดิมไม่มี suffix)"""
    sfx = _suffix(source if source is not None else cfg.research.get("source", "massive"))
    p, q = cfg.data_dir / f"leaderboard{sfx}.parquet", cfg.data_dir / f"oos_trades{sfx}.parquet"
    return (pd.read_parquet(p) if p.exists() else None,
            pd.read_parquet(q) if q.exists() else None)
