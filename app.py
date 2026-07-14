"""Regime Lab dashboard — streamlit run app.py

อ่านอย่างเดียวเป็นหลัก (ไม่ยิง order, ไม่แตะ TWS) + quick backtest ในเครื่อง
การอัปเดตข้อมูลยังทำผ่าน CLI ตาม workflow ใน README
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from cfl import config
from cfl.backtest import vbt_adapter
from cfl.backtest.costs import CostModel
from cfl.data import store
from cfl.features import base as feature_base
from cfl.results import db as results_db
from cfl.scripts.fit_regimes import MODEL_ID, STATE_NAMES
from cfl.strategies import STRATEGIES, RegimeSelector

st.set_page_config(page_title="Regime Lab", page_icon="📊", layout="wide")

settings = config.load()
costs = CostModel.from_settings(settings)


@st.cache_data(ttl=300)
def load_ohlcv(symbol: str) -> pd.DataFrame | None:
    return store.load(settings.paths.parquet_dir, symbol, "1 day")


@st.cache_data(ttl=300)
def load_matrix() -> pd.DataFrame | None:
    return feature_base.load_feature_matrix(settings)


@st.cache_data(ttl=300)
def load_regimes() -> pd.Series:
    with results_db.connect(settings) as con:
        return results_db.load_regime_labels(con)


@st.cache_data(ttl=60)
def load_runs() -> pd.DataFrame:
    with results_db.connect(settings) as con:
        return pd.read_sql(
            "SELECT run_id, ts, strategy, symbol, engine, mode, n_trials, "
            "oos_start, oos_end, sharpe, sortino, max_dd, calmar, cagr, win_rate, "
            "profit_factor, turnover, exposure, n_trades, dsr, returns_path, params_json "
            "FROM runs ORDER BY ts DESC", con)


@st.cache_data(ttl=60)
def load_grid() -> pd.DataFrame:
    with results_db.connect(settings) as con:
        grid = pd.read_sql(
            "SELECT r.strategy || '/' || r.symbol AS strategy, p.state, p.sharpe "
            "FROM strategy_regime_perf p JOIN runs r USING(run_id) "
            f"WHERE p.model_id='{MODEL_ID}' AND r.run_id IN ("
            "  SELECT run_id FROM runs WHERE mode='walkforward' "
            "  GROUP BY strategy, symbol HAVING ts = MAX(ts))", con)
    pivot = grid.pivot_table(index="strategy", columns="state", values="sharpe")
    pivot.columns = [STATE_NAMES.get(c, c) for c in pivot.columns]
    return pivot.round(2)


@st.cache_data(ttl=300)
def load_source_check() -> pd.DataFrame:
    from cfl.data import massive_source
    rows = []
    for sym in settings.universe_symbols():
        ib = store.load(settings.paths.parquet_dir, sym, "1 day")
        mv = store.load(massive_source.massive_dir(settings), sym, "1 day")
        row = {"symbol": sym,
               "IB ถึงวันที่": None if ib is None else str(ib.index.max().date()),
               "Massive ถึงวันที่": None if mv is None else str(mv.index.max().date())}
        r = massive_source.cross_check_vs_ib(settings, sym)
        if r:
            row["max Δreturn/วัน"] = f"{r['max_daily_return_diff']:.3%}"
            row["วันน่าสงสัย"] = r["suspect_days"]
        rows.append(row)
    return pd.DataFrame(rows)


st.title("📊 Regime Lab")
tab_today, tab_grid, tab_runs, tab_bt, tab_data = st.tabs(
    ["🎯 วันนี้", "🌡 Strategy × Regime", "📜 ผล Walk-forward", "⚡ Quick Backtest",
     "🔍 แหล่งข้อมูล"])

# ---------- แท็บ 1: วันนี้ ----------
with tab_today:
    regimes = load_regimes()
    if regimes.empty:
        st.error("ไม่มี regime labels — รัน `python -m cfl.scripts.fit_regimes` ก่อน")
    else:
        state = int(regimes.iloc[-1])
        age = (pd.Timestamp.now(tz="UTC") - regimes.index.max()).days
        c1, c2 = st.columns(2)
        c1.metric("Regime ปัจจุบัน", STATE_NAMES.get(state, "?").upper(),
                  f"ข้อมูลถึง {regimes.index.max().date()}")
        c2.metric("อายุข้อมูล", f"{age} วัน",
                  "รัน workflow อัปเดตข้อมูล" if age > 5 else "สดพอใช้", delta_color="off")
        if age > 5:
            st.warning("ข้อมูลเก่าเกิน 5 วัน — เปิด TWS แล้วรัน: download_daily --update → "
                       "download_aux → build_features → fit_regimes")

        symbols = st.multiselect("Symbols", settings.universe_symbols(),
                                 default=["SPY", "QQQ"])
        matrix = load_matrix()
        for symbol in symbols:
            ohlcv = load_ohlcv(symbol)
            if ohlcv is None:
                st.info(f"{symbol}: ไม่มีข้อมูล")
                continue
            features = None
            if matrix is not None and symbol in matrix.index.get_level_values("symbol"):
                features = matrix.xs(symbol, level="symbol").copy()
                features["regime_state"] = regimes.reindex(features.index)
            d = RegimeSelector().explain_last(ohlcv, features)
            action = "🟢 LONG" if d["target_position"] > 0 else "⚪ CASH"
            with st.container(border=True):
                st.subheader(f"{symbol} — {action}")
                st.caption(f"ตาม **{d['chosen_base']}** | ข้อมูลถึง {d['date'].date()} | "
                           "signal นี้ = ตำแหน่งที่ควรถือตอนเปิดตลาดวันถัดไป")
                rows = [{"strategy": n,
                         "per-regime Sharpe": d["scores"].get(n),
                         "signal ตอนนี้": "LONG" if d["base_signals"].get(n, 0) > 0 else "flat",
                         "ถูกเลือก": "✓" if n == d["chosen_base"] else ""}
                        for n in d["scores"]]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ---------- แท็บ 2: grid ----------
with tab_grid:
    st.caption("OOS Sharpe ของแต่ละ strategy แยกตาม market regime (run ล่าสุดต่อ strategy/symbol) "
               "— ตารางนี้คือ training data ของ meta-model")
    grid = load_grid()
    if grid.empty:
        st.error("ยังไม่มีข้อมูล — รัน run_walkforward + fit_regimes ก่อน")
    else:
        st.dataframe(grid.style.background_gradient(cmap="RdYlGn", axis=None, vmin=-2, vmax=2)
                     .format("{:.2f}"), width="stretch")
        st.caption("เขียว = ทำเงินใน regime นั้น / แดง = เจ็บ — สังเกต trend strategies "
                   "ตายใน turbulent แต่ mean_reversion/selector รอด")

# ---------- แท็บ 3: runs ----------
with tab_runs:
    runs = load_runs()
    if runs.empty:
        st.error("results.db ว่าง — รัน run_walkforward ก่อน")
    else:
        show_cols = ["run_id", "strategy", "symbol", "engine", "mode", "sharpe", "dsr",
                     "max_dd", "cagr", "n_trades", "oos_start", "oos_end"]
        st.dataframe(runs[show_cols].round(3), hide_index=True, width="stretch")
        st.caption("⚠ DSR < 0.95 = สถิติยังไม่ยืนยันว่า edge จริง (ดู research/backtest_checklist.md ข้อ 5)")

        pick = st.selectbox("ดู equity curve ของ run:",
                            runs[runs["returns_path"].notna()]["run_id"])
        if pick:
            row = runs.set_index("run_id").loc[pick]
            ret = pd.read_parquet(row["returns_path"])["ret"]
            ret.index = pd.to_datetime(ret.index, utc=True)
            equity = (1 + ret).cumprod()
            bench = load_ohlcv(row["symbol"])
            chart = pd.DataFrame({pick: equity})
            if bench is not None:
                b = bench["close"].reindex(equity.index).ffill()
                chart[f"{row['symbol']} buy&hold"] = b / b.iloc[0]
            st.line_chart(chart)
            with st.expander("params ต่อ fold"):
                try:
                    st.json(json.loads(row["params_json"]))
                except (TypeError, ValueError):
                    st.text(row["params_json"])

# ---------- แท็บ 4: quick backtest ----------
with tab_bt:
    st.caption("รัน strategy (param default) ผ่าน vectorbt ทันที — ตัวเลข full-sample "
               "ใช้ดูไอเดียเร็วๆ เท่านั้น ตัวเลขที่เชื่อได้คือ walk-forward ในแท็บ 3")
    c1, c2 = st.columns(2)
    strat_name = c1.selectbox("Strategy", sorted(STRATEGIES))
    symbol = c2.selectbox("Symbol", settings.universe_symbols())
    if st.button("รัน backtest", type="primary"):
        ohlcv = load_ohlcv(symbol)
        if ohlcv is None:
            st.error(f"{symbol}: ไม่มีข้อมูล — รัน download_daily ก่อน")
        else:
            matrix = load_matrix()
            regimes = load_regimes()
            features = None
            if matrix is not None and symbol in matrix.index.get_level_values("symbol"):
                features = matrix.xs(symbol, level="symbol").copy()
                if not regimes.empty:
                    features["regime_state"] = regimes.reindex(features.index)
            pf = vbt_adapter.run(STRATEGIES[strat_name](), ohlcv,
                                 features=features, costs=costs)
            stats = pf.stats()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Return", f"{stats['Total Return [%]']:.1f}%")
            m2.metric("Sharpe", f"{stats['Sharpe Ratio']:.2f}")
            m3.metric("Max DD", f"{stats['Max Drawdown [%]']:.1f}%")
            m4.metric("Trades", int(stats["Total Trades"]))
            bench = ohlcv["close"] / ohlcv["close"].iloc[0]
            st.line_chart(pd.DataFrame({
                strat_name: pf.value() / pf.init_cash,
                f"{symbol} buy&hold": bench,
            }))

# ---------- แท็บ 5: แหล่งข้อมูล ----------
with tab_data:
    st.caption("เทียบสองแหล่งอิสระ: IB TWS (หลัก — ADJUSTED_LAST 10 ปี) vs "
               "Massive.com/ex-Polygon (สำรอง — EOD 2 ปี, free tier) "
               "ต่างกันเกิน 0.5%/วัน = flag ให้ตรวจ")
    chk = load_source_check()
    st.dataframe(chk, hide_index=True, width="stretch")
    st.info("💡 'วันน่าสงสัย' ที่กระจุกในหุ้นปันผลสูง (ตัวละ ~4 วัน/ปี = รายไตรมาส) "
            "คือ ex-dividend dates — IB adjust ปันผล แต่ Massive adjust เฉพาะ split "
            "= ความต่างเชิงวิธีการ ไม่ใช่ข้อมูลเสีย / หุ้นไม่จ่ายปันผล (TSLA, AMZN) ต่าง 0%")
    st.caption("อัปเดต Massive: `python -m cfl.scripts.download_massive --check` "
               "(ไม่ต้องเปิด TWS — ใช้เป็น backup ยามที่ TWS ไม่พร้อมได้)")
