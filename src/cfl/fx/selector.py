"""ตัวเลือกกลยุทธ์ตาม regime (M10) — ผลของตัวเลือกเองต้องผ่าน walk-forward และชนะ baseline

ข้อมูลเข้า: ไม้ OOS ของ walk-forward (research.run_all) + regime รายวัน (regime.py) ณ เวลาเข้าไม้
คะแนนของ (strategy, regime ตอนนี้) = shrinkage แบบ empirical Bayes สองชั้น:
    ชั้น 1  m_s    = Σr_s / (n_s + k)                      ค่าเฉลี่ยของกลยุทธ์ หดเข้าหา 0 (ส่วนใหญ่ไม่มี edge)
    ชั้น 2  m_cell = (Σr_cell + k·m_s) / (n_cell + k)      ค่าเฉลี่ยใน regime หดเข้าหา m_s
    score  = (m_trend + m_vol) / 2                         ช่อง trend และ vol ของ regime ตอนนี้
→ ช่องที่มีไม้น้อยแทบไม่ขยับจาก m_s; ต้องมีหลักฐานเยอะถึงจะ "เปลี่ยนใจ"
เลือกเล่นเมื่อ score > min_edge (หน่วย R/ไม้)

Walk-forward ของตัวเลือก: แบ่งเวลาเป็น fold (default 3 เดือน); ใน fold ใช้เฉพาะไม้ที่ "ปิดแล้ว" ก่อนเริ่ม fold
มาประมาณคะแนน แล้วดูว่าไม้ที่ถูกเลือกใน fold ได้ผลจริงเท่าไหร่ เทียบกับ
    all       = เล่นทุกไม้ (ไม่เลือก)
    positive  = เล่นกลยุทธ์ที่ m_s > min_edge (ไม่สน regime) ≈ เกณฑ์ auto เดิม
    selector  = ตามคะแนน regime
ตัวเลือกมีประโยชน์ก็ต่อเมื่อชนะ positive อย่างชัดเจน — ไม่งั้นใช้ของง่ายกว่า
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cfl.fx import regime


@dataclass
class SelectorConfig:
    k: float = 50.0            # น้ำหนัก prior เป็น "จำนวนไม้เทียม" — ยิ่งมากยิ่งหดแรง
    min_edge: float = 0.03     # R/ไม้ ขั้นต่ำที่ต้องคาดว่าได้หลังหด (เผื่อ slippage จริง)
    fold_months: int = 3
    min_history_trades: int = 100


def label_trades(trades: pd.DataFrame, regs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = []
    for sym, tr in trades.groupby("symbol"):
        reg = regs.get(sym)
        if reg is None or reg.empty:
            continue
        lab = regime.label_at(tr["entry_time"], reg)
        out.append(tr.assign(trend=lab["trend"].values, vol=lab["vol"].values))
    if not out:
        return trades.iloc[0:0].assign(trend=None, vol=None)
    return pd.concat(out, ignore_index=True).dropna(subset=["trend", "vol"])


def scores(hist: pd.DataFrame, cfg: SelectorConfig) -> pd.DataFrame:
    """ตารางคะแนนต่อ (symbol, strategy, trend, vol) จากไม้ในอดีต"""
    k = cfg.k
    rows = []
    for (sym, st), g in hist.groupby(["symbol", "strategy"]):
        m_s = g["r"].sum() / (len(g) + k)
        tr = g.groupby("trend")["r"].agg(["sum", "count"])
        vo = g.groupby("vol")["r"].agg(["sum", "count"])
        for t in ("trend_up", "trend_down", "range"):
            st_, nt = (tr.loc[t, "sum"], tr.loc[t, "count"]) if t in tr.index else (0.0, 0)
            mt = (st_ + k * m_s) / (nt + k)
            for v in ("low", "normal", "high"):
                sv, nv = (vo.loc[v, "sum"], vo.loc[v, "count"]) if v in vo.index else (0.0, 0)
                mv = (sv + k * m_s) / (nv + k)
                rows.append({"symbol": sym, "strategy": st, "trend": t, "vol": v, "n_strategy": len(g),
                             "m_strategy": m_s, "n_trend": int(nt), "m_trend": mt, "n_vol": int(nv),
                             "m_vol": mv, "score": (mt + mv) / 2})
    return pd.DataFrame(rows)


def _stats(r: pd.Series) -> dict:
    n = len(r)
    if n == 0:
        return {"n": 0, "total_r": 0.0, "avg_r": np.nan, "t": np.nan}
    sd = r.std(ddof=1) if n > 1 else 0.0
    return {"n": n, "total_r": float(r.sum()), "avg_r": float(r.mean()),
            "t": float(r.mean() / sd * np.sqrt(n)) if sd > 0 else np.nan}


def walk_forward(labeled: pd.DataFrame, cfg: SelectorConfig) -> dict:
    """ผลของ all / positive / selector ต่อ fold และรวม"""
    if labeled.empty:
        return {"folds": pd.DataFrame(), "summary": {}}
    t_min, t_max = labeled["entry_time"].min(), labeled["entry_time"].max()
    start = t_min
    picks = {"all": [], "positive": [], "selector": []}
    folds = []
    fold_start = start + pd.DateOffset(months=cfg.fold_months)
    while fold_start <= t_max:
        fold_end = fold_start + pd.DateOffset(months=cfg.fold_months)
        hist = labeled[labeled["exit_time"] < fold_start]              # รู้ผลแล้วก่อนเริ่ม fold
        test = labeled[(labeled["entry_time"] >= fold_start) & (labeled["entry_time"] < fold_end)]
        if len(hist) >= cfg.min_history_trades and len(test):
            sc = scores(hist, cfg)
            m = test.merge(sc, on=["symbol", "strategy", "trend", "vol"], how="left")
            m["m_strategy"] = m["m_strategy"].fillna(0.0)            # กลยุทธ์ที่ยังไม่มีประวัติ = ไม่รู้ = 0
            m["score"] = m["score"].fillna(0.0)
            sel = {"all": m, "positive": m[m["m_strategy"] > cfg.min_edge],
                   "selector": m[m["score"] > cfg.min_edge]}
            row = {"fold_start": fold_start}
            for name, df in sel.items():
                picks[name].append(df[["symbol", "strategy", "entry_time", "r"]])
                row[f"{name}_n"], row[f"{name}_r"] = len(df), float(df["r"].sum())
            folds.append(row)
        fold_start = fold_end
    summary = {}
    for name, lst in picks.items():
        df = pd.concat(lst, ignore_index=True) if lst else pd.DataFrame(columns=["r", "entry_time"])
        s = _stats(df["r"])
        if len(df):
            yrs = df.groupby(pd.to_datetime(df["entry_time"]).dt.year)["r"].sum()
            s["years_positive"] = f"{int((yrs > 0).sum())}/{len(yrs)}"
            eq = df.sort_values("entry_time")["r"].cumsum()
            s["max_dd_r"] = float((eq - eq.cummax()).min())
        summary[name] = s
    return {"folds": pd.DataFrame(folds), "summary": summary}


def decide_now(labeled: pd.DataFrame, cfg: SelectorConfig, symbol: str, cur: dict) -> pd.DataFrame:
    """คะแนนของทุกกลยุทธ์บนคู่นี้ ณ regime ปัจจุบัน (ใช้ไม้ทั้งหมดที่ปิดแล้ว)"""
    sc = scores(labeled[labeled["symbol"] == symbol], cfg)
    if sc.empty or not cur:
        return sc
    now = sc[(sc["trend"] == cur["trend"]) & (sc["vol"] == cur["vol"])].copy()
    now["play"] = now["score"] > cfg.min_edge
    return now.sort_values("score", ascending=False)
