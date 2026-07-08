"""SQLite results store — schema ใน schema.sql"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from cfl.config import Settings

SCHEMA = Path(__file__).with_name("schema.sql")


def connect(settings: Settings) -> sqlite3.Connection:
    settings.paths.results_db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(settings.paths.results_db)
    con.executescript(SCHEMA.read_text())
    return con


def insert_run(con: sqlite3.Connection, row: dict) -> None:
    cols = ", ".join(row)
    ph = ", ".join("?" for _ in row)
    con.execute(f"INSERT OR REPLACE INTO runs ({cols}) VALUES ({ph})", list(row.values()))
    con.commit()


def get_run(con: sqlite3.Connection, run_id: str) -> dict | None:
    cur = con.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    r = cur.fetchone()
    if r is None:
        return None
    return dict(zip([c[0] for c in cur.description], r))


def load_regime_labels(con: sqlite3.Connection,
                       model_id: str = "hmm3_spy_wf") -> pd.Series:
    """คืน state รายวัน (index = midnight UTC) — ว่างถ้ายังไม่เคยรัน fit_regimes"""
    df = pd.read_sql("SELECT date, state FROM regime_labels WHERE model_id = ?",
                     con, params=(model_id,))
    if df.empty:
        return pd.Series(dtype=float, name="regime_state")
    s = pd.Series(df["state"].to_numpy(dtype=float),
                  index=pd.to_datetime(df["date"], utc=True), name="regime_state")
    return s.sort_index()


def insert_regime_labels(con: sqlite3.Connection, labels: pd.DataFrame, model_id: str) -> None:
    """labels: index=date, columns state (+ proba_json optional)"""
    rows = [
        (idx.strftime("%Y-%m-%d"), model_id, int(r["state"]), r.get("proba_json"))
        for idx, r in labels.iterrows()
    ]
    con.executemany(
        "INSERT OR REPLACE INTO regime_labels (date, model_id, state, proba_json) "
        "VALUES (?, ?, ?, ?)", rows)
    con.commit()


def insert_regime_perf(con: sqlite3.Connection, rows: list[dict]) -> None:
    if not rows:
        return
    cols = ", ".join(rows[0])
    ph = ", ".join("?" for _ in rows[0])
    con.executemany(
        f"INSERT OR REPLACE INTO strategy_regime_perf ({cols}) VALUES ({ph})",
        [list(r.values()) for r in rows])
    con.commit()
