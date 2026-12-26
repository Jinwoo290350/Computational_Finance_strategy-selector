"""M7 FX/ทอง: sessions (DST), engine, look-ahead ของกลยุทธ์, เวลา server MT5"""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from cfl.fx import data, engine, sessions
from cfl.fx.engine import Setup
from cfl.fx.strategies import STRATEGIES

BKK = ZoneInfo("Asia/Bangkok")
UTC = ZoneInfo("UTC")


# ------------------------------------------------------------------ sessions
def _bkk(*a):
    return datetime(*a, tzinfo=BKK)


def test_london_open_shifts_with_uk_dst():
    win = {s.key: o for s, o, _ in sessions.day_windows(_bkk(2026, 1, 14).date(), "Asia/Bangkok")}
    assert win["london"].hour == 15          # GMT หน้าหนาว: 08:00 London = 15:00 ไทย
    summer = {s.key: o for s, o, _ in sessions.day_windows(_bkk(2026, 7, 15).date(), "Asia/Bangkok")}
    assert summer["london"].hour == 14       # BST


def test_newyork_open_bangkok_time():
    win = {s.key: o for s, o, _ in sessions.day_windows(_bkk(2026, 12, 1).date(), "Asia/Bangkok")}
    assert win["newyork"].hour == 20


def test_overlap_and_weekend():
    assert sessions.phase(_bkk(2026, 12, 1, 21, 0))[0] == "London × New York overlap"
    assert not sessions.fx_market_open(_bkk(2026, 12, 5, 12, 0))   # เสาร์
    assert sessions.active_sessions(_bkk(2026, 12, 5, 12, 0)) == []
    assert sessions.fx_market_open(_bkk(2026, 12, 7, 6, 0))        # จ. เช้า (อา. 18:00 NY)


def test_rollover_window():
    # 17:00 NY หน้าหนาว = 05:00 ไทย
    assert sessions.is_rollover(_bkk(2026, 12, 2, 5, 5))
    assert not sessions.is_rollover(_bkk(2026, 12, 2, 6, 0))


# ------------------------------------------------------------------ MT5 server time
def test_server_time_ny_plus_7():
    naive = pd.DatetimeIndex(["2026-01-15 10:00", "2026-07-15 10:00"])
    utc = data.server_to_utc(naive, "ny+7")
    assert [t.hour for t in utc] == [8, 7]   # GMT+2 หน้าหนาว, GMT+3 หน้าร้อน


# ------------------------------------------------------------------ engine
def _bars(rows):
    idx = pd.date_range("2026-03-02 08:00", periods=len(rows), freq="15min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)


def _sig(df, at, side, dist):
    s = pd.Series(0, index=df.index)
    s.iloc[at] = side
    return s, pd.Series(dist, index=df.index)


def test_tp_hit_long_with_cost():
    df = _bars([[100, 100, 100, 100], [100, 101, 99.5, 100.5], [100.5, 102.5, 100.4, 102]])
    sig, sl = _sig(df, 0, 1, 1.0)
    tr, pos = engine.run(df, Setup(sig, sl, tp_r=2.0), spread=0.1)
    assert len(tr) == 1 and tr.iloc[0]["reason"] == "tp"
    assert tr.iloc[0]["r"] == pytest.approx(2.0 - 0.1)
    assert pos is None


def test_both_hit_same_bar_counts_as_sl():
    df = _bars([[100, 100, 100, 100], [100, 103, 98, 100]])
    sig, sl = _sig(df, 0, 1, 1.0)
    tr, _ = engine.run(df, Setup(sig, sl, tp_r=2.0), spread=0.0)
    assert tr.iloc[0]["reason"] == "sl" and tr.iloc[0]["r"] == pytest.approx(-1.0)


def test_short_gap_through_stop_fills_at_open():
    df = _bars([[100, 100, 100, 100], [100, 100.2, 99.9, 100], [102, 102.5, 101.8, 102]])
    sig, sl = _sig(df, 0, -1, 1.0)
    tr, _ = engine.run(df, Setup(sig, sl, tp_r=2.0), spread=0.0)
    assert tr.iloc[0]["reason"] == "gap_sl" and tr.iloc[0]["r"] == pytest.approx(-2.0)


def test_entry_is_next_bar_open_and_time_exit():
    df = _bars([[100, 100, 100, 100], [100.3, 100.4, 100.2, 100.3], [100.3, 100.4, 100.2, 100.35]])
    sig, sl = _sig(df, 0, 1, 1.0)
    tr, _ = engine.run(df, Setup(sig, sl, tp_r=2.0, max_bars=2), spread=0.0)
    assert tr.iloc[0]["entry"] == 100.3 and tr.iloc[0]["reason"] == "time"
    assert tr.iloc[0]["r"] == pytest.approx(0.05)


def test_signal_on_last_bar_is_pending_setup():
    df = _bars([[100, 100, 100, 100], [100, 100.1, 99.9, 100]])
    sig, sl = _sig(df, 1, -1, 0.5)
    tr, pos = engine.run(df, Setup(sig, sl), spread=0.0)
    assert tr.empty and pos["status"] == "signal" and pos["side"] == -1


# ------------------------------------------------------------------ look-ahead
@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-01-05", periods=4000, freq="15min", tz="UTC")
    c = 2000 + np.cumsum(rng.normal(0, 1.2, len(idx)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.uniform(0, 1.5, len(idx))
    lo = np.minimum(o, c) - rng.uniform(0, 1.5, len(idx))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, index=idx)


@pytest.mark.parametrize("key", list(STRATEGIES))
def test_strategy_has_no_lookahead(synth, key):
    strat = STRATEGIES[key]
    k = 3000
    for params in strat.grid:
        a = strat.setup(synth, **params)
        mutated = synth.copy()
        rng = np.random.default_rng(1)
        mutated.iloc[k + 1:] = mutated.iloc[k + 1:] * rng.uniform(0.97, 1.03, (len(synth) - k - 1, 1))
        b = strat.setup(mutated, **params)
        pd.testing.assert_series_equal(a.signal.iloc[: k + 1], b.signal.iloc[: k + 1],
                                       check_dtype=False, obj=f"{key} signal")
        pd.testing.assert_series_equal(a.sl_dist.iloc[: k + 1], b.sl_dist.iloc[: k + 1],
                                       obj=f"{key} sl")


@pytest.mark.parametrize("key", list(STRATEGIES))
def test_strategy_emits_both_sides(synth, key):
    s = STRATEGIES[key].setup(synth)
    vals = set(np.unique(s.signal.to_numpy()))
    assert vals <= {-1, 0, 1} and {-1, 1} & vals


# ------------------------------------------------------------------ MT5 CSV bridge
def test_mt5_csv_roundtrip(tmp_path):
    from dataclasses import replace

    from cfl.fx import instruments

    cfg = replace(instruments.load(), mt5_files_dir=tmp_path)
    inst = cfg.instruments["XAUUSD"]
    (tmp_path / "cfl_XAUUSD_M15.csv").write_text(
        "time,open,high,low,close,tick_volume,spread,point\n"
        "2026.12.01 17:00,3630.10,3632.00,3629.50,3631.20,812,25,0.0100000000\n"
        "2026.12.01 17:15,3631.20,3633.40,3630.80,3633.00,640,30,0.0100000000\n")
    (tmp_path / "cfl_quotes.csv").write_text(
        "symbol,broker_symbol,bid,ask,gmt_unix,server_time,account_server\n"
        "XAUUSD,XAUUSDm,3633.00,3633.30,1796140800,2026.12.01 17:20:00,Demo\n")
    df = data.load_mt5(cfg, inst)
    assert df.index[0] == pd.Timestamp("2026-12-01 15:00", tz="UTC")   # server GMT+2 หน้าหนาว
    assert df["spread_pips"].tolist() == pytest.approx([2.5, 3.0])     # 25 points × 0.01 / pip 0.1
    q = data.load_mt5_quotes(cfg)["XAUUSD"]
    assert q.spread_pips == pytest.approx(3.0) and q.broker_symbol == "XAUUSDm"
