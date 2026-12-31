"""บอทกฎ + MT5Broker (คุยกับ EA จำลองผ่านไฟล์ — โปรโตคอลเดียวกับ mt5/CFL_Trader.mq5)"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from cfl.agent.bot import BotConfig, RuleBot, closed_bars
from cfl.agent.mt5_broker import BrokerError, MT5Broker
from cfl.agent.tools import AgentConfig, Market, Toolbox
from cfl.fx import advisor, instruments
from cfl.fx.data import Bars
from cfl.fx.engine import Setup
from cfl.fx.strategies import STRATEGIES

NOW = pd.Timestamp("2026-12-02 10:01", tz="UTC")       # พุธ ตลาดเปิด


# ------------------------------------------------------------------ EA จำลอง
class FakeEA:
    """ทำตัวเหมือน CFL_Trader: หยิบ .cmd → ตอบ res, เขียน account/positions/specs/deals"""

    def __init__(self, d, trade_mode="DEMO", price=2000.0, respond=True):
        self.d, self.mode, self.price, self.respond = d, trade_mode, price, respond
        self.positions, self.deals, self.next = {}, [], 1001
        self.sync()
        self._stop = False
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()

    def sync(self):
        (self.d / "cfl_account.csv").write_text(
            "login;server;trade_mode;currency;balance;equity;margin_free;leverage;gmt_unix;server_offset_sec;algo_allowed\n"
            f"1;IUX-Demo;{self.mode};USD;10000;10000;9000;500;{int(time.time())};7200;1\n")
        rows = "".join(f"{t};XAUUSD;XAUUSD.i;{p['side']};{p['vol']};{p['px']};{p['sl']};{p['tp']};1.5;0;"
                       f"{int(time.time())};cfl\n" for t, p in self.positions.items())
        (self.d / "cfl_positions.csv").write_text(
            "ticket;symbol;broker_symbol;side;volume;price_open;sl;tp;profit;swap;open_gmt_unix;comment\n" + rows)
        (self.d / "cfl_specs.csv").write_text(
            "symbol;broker_symbol;digits;point;tick_size;tick_value;contract_size;vol_min;vol_step;vol_max;stops_level;bid;ask\n"
            f"XAUUSD;XAUUSD.i;2;0.01;0.01;1.0;100;0.01;0.01;50;0;{self.price - 0.2};{self.price + 0.2}\n")
        (self.d / "cfl_deals.csv").write_text(
            "position_id;symbol;price;volume;profit;time_gmt_unix;reason\n"
            + "".join(f"{x['pid']};XAUUSD;{x['px']};{x['vol']};{x['pnl']};{int(time.time())};{x['why']}\n"
                      for x in self.deals))

    def loop(self):
        while not self._stop:
            if self.respond:
                for f in sorted(self.d.glob("cfl_cmd_*.cmd")):
                    cid, act, sym, side, lots, sl, tp, ticket, _ = f.read_text().split(";")
                    f.unlink()
                    if act == "OPEN":
                        t = self.next
                        self.next += 1
                        px = self.price + 0.2 * int(side)
                        self.positions[t] = {"side": int(side), "vol": float(lots), "px": px,
                                             "sl": float(sl), "tp": float(tp)}
                        out = f"{cid};FILLED;10009;{t};{px};{lots};"
                    else:
                        p = self.positions.pop(int(ticket), None)
                        if p:
                            self.deals.append({"pid": ticket, "px": self.price, "vol": p["vol"],
                                               "pnl": -3.0, "why": "close"})
                        out = f"{cid};{'CLOSED' if p else 'NOT_FOUND'};10009;{ticket};{self.price};1;"
                    (self.d / f"cfl_res_{cid}.csv").write_text(
                        "id;status;retcode;ticket;price;volume;message\n" + out + "\n")
                    self.sync()
            time.sleep(0.05)

    def hit_sl(self, ticket, px, pnl):
        p = self.positions.pop(ticket)
        self.deals.append({"pid": ticket, "px": px, "vol": p["vol"], "pnl": pnl, "why": "sl"})
        self.sync()

    def stop(self):
        self._stop = True
        self.t.join(1)


@pytest.fixture
def ea(tmp_path):
    e = FakeEA(tmp_path)
    yield e
    e.stop()


def inst():
    return instruments.load().instruments["XAUUSD"]


# ------------------------------------------------------------------ MT5Broker
def test_mt5_open_sync_close(tmp_path, ea):
    b = MT5Broker(tmp_path, tmp_path / "state.json", timeout_s=3)
    assert b.is_demo() and b.balance == 10000
    assert b.risk_per_lot(inst(), 2000, 5.0) == pytest.approx(500.0)      # 5$/0.01 tick × 1$/tick
    assert b.normalize_lots(inst(), 0.1299) == pytest.approx(0.12)
    p = b.open(inst(), 1, 0.1, 2000, 0.4, sl=1995, tp=2010, now=NOW, strategy="x")
    assert p.id == "1001" and p.entry == pytest.approx(2000.2) and p.plan["risk_usd"] == pytest.approx(52.0)
    ea.hit_sl(1001, 1995.0, -52.0)
    closed = b.sync()
    assert [c.id for c in closed] == ["1001"] and closed[0].close_reason == "sl"
    assert closed[0].pnl_usd == -52.0 and not b.open_positions()
    b2 = MT5Broker(tmp_path, tmp_path / "state.json")
    assert b2.get("1001").close_reason == "sl"                           # state ถูกบันทึก


def test_mt5_refuses_real_account(tmp_path):
    e = FakeEA(tmp_path, trade_mode="REAL")
    try:
        b = MT5Broker(tmp_path, tmp_path / "s.json", timeout_s=2)
        with pytest.raises(BrokerError, match="demo"):
            b.open(inst(), 1, 0.1, 2000, 0.4, sl=1995, tp=2010, now=NOW)
        assert not list(tmp_path.glob("cfl_cmd_*"))                        # ไม่ได้ส่งคำสั่งเลย
    finally:
        e.stop()


def test_mt5_timeout_cancels_command(tmp_path):
    e = FakeEA(tmp_path, respond=False)
    try:
        b = MT5Broker(tmp_path, tmp_path / "s.json", timeout_s=0.5)
        with pytest.raises(BrokerError, match="ยกเลิก"):
            b.open(inst(), 1, 0.1, 2000, 0.4, sl=1995, tp=2010, now=NOW)
        assert not list(tmp_path.glob("cfl_cmd_*.cmd"))
    finally:
        e.stop()


def test_mt5_stale_ea_blocks(tmp_path, ea):
    ea.stop()
    (tmp_path / "cfl_account.csv").write_text(
        "login;server;trade_mode;currency;balance;equity;margin_free;leverage;gmt_unix;server_offset_sec;algo_allowed\n"
        "1;IUX-Demo;DEMO;USD;10000;10000;9000;500;1000;7200;1\n")
    b = MT5Broker(tmp_path, tmp_path / "s.json")
    with pytest.raises(BrokerError, match="sync"):
        b.open(inst(), 1, 0.1, 2000, 0.4, sl=1995, tp=2010, now=NOW)


# ------------------------------------------------------------------ บอท
def gold_bars(n=800, end=NOW):
    rng = np.random.default_rng(1)
    idx = pd.date_range(end=end.floor("15min"), periods=n, freq="15min", tz="UTC")
    c = 2000 + np.cumsum(rng.normal(0, 1.0, n))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.5, "low": np.minimum(o, c) - 0.5,
                         "close": c}, index=idx)


class GoldMarket(Market):
    def __init__(self, fx, df):
        super().__init__(fx)
        self.df = df

    def now(self):
        return NOW

    def live(self, i):
        return Bars(self.df, "test", 0.0)

    def hist(self, i):
        return self.df

    def quote(self, i):
        return float(self.df["close"].iloc[-1]), i.spread, "test"

    def verdict(self, i):
        return NS(level=advisor.GO, reasons=[])

    def leaderboard(self):
        return None


def last_bar_signal(df, side=1, exit_last=False, max_bars=96):
    sig = pd.Series(0, index=df.index)
    sig.iloc[-1] = side
    ex = pd.Series(False, index=df.index)
    ex.iloc[-1] = exit_last
    return Setup(sig, pd.Series(5.0, index=df.index), tp_r=2.0, max_bars=max_bars, exit_mask=ex)


@pytest.fixture
def fake_strategy(monkeypatch):
    st = NS(key="t_sig", label="test signal", setup=lambda df, **p: last_bar_signal(df, **p))
    monkeypatch.setitem(STRATEGIES, "t_sig", st)
    return st


def make_bot(tmp_path, broker="paper", risk=None, **bot):
    fx = instruments.load()
    df = gold_bars()
    cfg = AgentConfig(paper={"start_balance": 10_000, "state_file": str(tmp_path / "p.json")},
                      journal_file=str(tmp_path / "j.jsonl"), broker="paper", risk=risk or {},
                      critic={"enabled": False}, focus={"primary": ["XAUUSD"], "holdout": []})
    tb = Toolbox(cfg, fx, GoldMarket(fx, df), approve=lambda *a: True)
    if broker == "mt5":
        tb.broker = MT5Broker(tmp_path, tmp_path / "mt5.json", timeout_s=3)
    bot.setdefault("governor", {"state_file": str(tmp_path / "gov.json")})
    bot.setdefault("strategies", ["t_sig"])
    bc = BotConfig(symbols=["XAUUSD"], regime_filter=False,
                   stop_file=str(tmp_path / "STOP"), **bot)
    return tb, RuleBot(tb, bc, say=lambda *a: None), df


def test_closed_bars_drops_forming_bar():
    df = gold_bars(10)
    assert closed_bars(df, NOW).index[-1] == df.index[-2]          # แท่ง 10:00 ยังไม่ปิดตอน 10:01


def test_bot_enters_once_per_signal(tmp_path, fake_strategy):
    tb, bot, df = make_bot(tmp_path)
    bot.run_once(NOW)
    (p,) = tb.broker.open_positions()
    assert p.plan["bot"] and p.strategy == "t_sig" and p.side == 1
    assert p.sl == pytest.approx(p.entry - 5.0, abs=0.01) and p.tp == pytest.approx(p.entry + 10.0, abs=0.01)
    assert p.risk_usd(tb.m.inst("XAUUSD")) <= 10_000 * 0.005 + 1e-6
    bot.last_bar.clear()                                            # จำลองรีสตาร์ทกลางแท่ง
    bot.run_once(NOW)
    assert len(tb.broker.open_positions()) == 1                     # ไม่เข้าซ้ำ


def test_bot_stop_file_blocks_new_entries(tmp_path, fake_strategy):
    tb, bot, _ = make_bot(tmp_path)
    (tmp_path / "STOP").write_text("")
    assert bot.run_once(NOW)["stopped"] and not tb.broker.open_positions()


def test_bot_exits_by_strategy_rule(tmp_path, fake_strategy, monkeypatch):
    tb, bot, df = make_bot(tmp_path)
    bot.run_once(NOW)
    assert tb.broker.open_positions()
    monkeypatch.setitem(STRATEGIES, "t_sig", NS(key="t_sig", label="x",
                                                setup=lambda d, **p: last_bar_signal(d, side=0, exit_last=True)))
    bot.last_bar.clear()
    bot.run_once(NOW)
    assert not tb.broker.open_positions()
    assert tb.broker.positions[0].close_reason == "session"


def test_bot_daily_cap(tmp_path, fake_strategy):
    tb, bot, _ = make_bot(tmp_path, max_trades_per_day=0)
    bot.run_once(NOW)
    assert not tb.broker.open_positions()


def test_bot_through_mt5_ea(tmp_path, fake_strategy, ea):
    tb, bot, _ = make_bot(tmp_path, broker="mt5")
    bot.run_once(NOW)
    (p,) = tb.broker.open_positions()
    assert p.id == "1001" and p.plan["bot"] and ea.positions[1001]["sl"] == pytest.approx(p.sl)
    # lot จาก tick value ของโบรก: เสี่ยง 0.5% ของ 10k = 50$, SL 5$ → 50 / (500$/lot) = 0.1 lot
    assert p.lots == pytest.approx(0.1)
    ea.hit_sl(1001, p.sl, -50.0)
    bot.last_bar.clear()
    bot.run_once(NOW)                                               # sync → ปิด; แท่งเดิม ไม่เข้าซ้ำ
    assert not tb.broker.open_positions() and tb.broker.get("1001").close_reason == "sl"
    j = [json.loads(x) for x in (tmp_path / "j.jsonl").read_text().splitlines()]
    assert any(r["kind"] == "closed" and r["by"] == "sl" for r in j)


# ------------------------------------------------------------------ selector (M10)
from cfl.fx import selector as sel  # noqa: E402


def _trades_with_regime(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2020-01-01", periods=n, freq="1D", tz="UTC")
    trend = rng.choice(["trend_up", "trend_down", "range"], n)
    vol = rng.choice(["low", "normal", "high"], n)
    # กลยุทธ์ A ได้เฉพาะ trend_up (+0.5R) เสียที่อื่น (-0.3R); B เป็น noise
    rA = np.where(trend == "trend_up", 0.5, -0.3) + rng.normal(0, 0.3, n)
    rB = rng.normal(0, 1.0, n)
    a = pd.DataFrame({"symbol": "XAUUSD", "strategy": "A", "entry_time": t, "exit_time": t + pd.Timedelta(hours=6),
                      "r": rA, "trend": trend, "vol": vol})
    b = a.assign(strategy="B", r=rB)
    return pd.concat([a, b], ignore_index=True)


def test_selector_shrinkage_pulls_small_cells():
    h = _trades_with_regime()
    sc = sel.scores(h, sel.SelectorConfig(k=50))
    a = sc[(sc.strategy == "A") & (sc.trend == "trend_up")]["m_trend"].iloc[0]
    raw = h[(h.strategy == "A") & (h.trend == "trend_up")]["r"].mean()
    assert 0 < a < raw                                   # หดเข้าหาค่าเฉลี่ยของกลยุทธ์
    tiny = sel.scores(h.iloc[:3], sel.SelectorConfig(k=50))
    assert tiny["score"].abs().max() < 0.2               # 3 ไม้ แทบไม่ขยับจาก 0


def test_selector_walk_forward_finds_real_regime_edge_without_leak():
    h = _trades_with_regime(800)
    wf = sel.walk_forward(h, sel.SelectorConfig(k=20, min_edge=0.05, fold_months=3, min_history_trades=50))
    s = wf["summary"]
    assert s["selector"]["avg_r"] > 0.2 > s["all"]["avg_r"]
    from cfl.scripts.fx_selector import gate
    assert gate(s)[0]                                    # edge จริง + ไม้พอ = ผ่านด่าน
    # fold แรกต้องไม่ใช้ไม้ใน fold เดียวกัน: ไม้ก่อน fold แรกมีเท่ากับ min_history ขึ้นไปเท่านั้น
    assert wf["folds"]["fold_start"].min() >= h["entry_time"].min() + pd.DateOffset(months=3)


def test_selector_noise_does_not_pass_gate():
    from cfl.scripts.fx_selector import gate
    rng = np.random.default_rng(3)
    h = _trades_with_regime(800)
    h["r"] = rng.normal(-0.02, 1.0, len(h))              # ไม่มี edge จริงเลย
    ok, why = gate(sel.walk_forward(h, sel.SelectorConfig())["summary"])
    assert not ok and why


def test_bot_selector_falls_back_when_gate_fails(tmp_path, fake_strategy):
    tb, bot, _ = make_bot(tmp_path)
    bot.cfg.strategies = "selector"
    bot._sel = {"ok": False, "why": "selector ไม่ผ่านด่าน: test", "lab": None, "cfg": None}
    msgs = []
    bot.say = msgs.append
    tb.m.leaderboard = lambda: pd.DataFrame({"symbol": ["XAUUSD"], "strategy": ["t_sig"], "live_params": ["{}"],
                                              "oos_exp_r": [0.1], "recent_exp_r": [0.1], "oos_t_stat": [1.0],
                                              "score_now": [1.0]})
    assert [k for k, _, _ in bot.chosen("XAUUSD")] == ["t_sig"]
    assert any("ไม่ผ่านด่าน" in m for m in msgs)


# ------------------------------------------------------------------ Dukascopy downloader (ไม่ออกเน็ต)
def test_dukascopy_downloader_retries_skips_and_resumes(tmp_path):
    import lzma, struct, urllib.error
    from datetime import date
    from cfl.fx import dukascopy

    def bi5(day_px):
        recs = b"".join(struct.pack(">5if", m * 60, day_px, day_px + 50, day_px - 50, day_px + 100, 1.0)
                        for m in range(0, 120))
        return lzma.compress(recs, format=lzma.FORMAT_ALONE)

    calls = []

    def opener(url):
        calls.append(url)
        if "/03/" in url.split("XAUUSD/")[1][8:12] and url.count("429") == 0 and len(calls) == 1:
            raise urllib.error.HTTPError(url, 429, "too many", {}, None)
        if url.endswith("2024/00/03/BID_candles_min_1.bi5"):
            raise urllib.error.HTTPError(url, 503, "busy", {}, None)
        return bi5(2_000_000)

    sleeps = []
    dl = dukascopy.Downloader(tmp_path, interval_s=0, opener=opener, sleep=sleeps.append)
    n = dl.run("XAUUSD", date(2024, 1, 2), date(2024, 1, 4))        # อ., พ.(503 ข้าม), พฤ.
    df = dukascopy.load(tmp_path, "XAUUSD")
    assert n == 2 and len(df) == 2 * 8                               # 120 นาที = 8 แท่ง M15 ต่อวัน
    assert df["open"].iloc[0] == pytest.approx(2000.0)               # point XAU = 1e-3
    assert "2024-01-03" not in dl.done("XAUUSD")                     # วันที่ข้ามจะลองใหม่รอบหน้า
    calls.clear()
    dl.run("XAUUSD", date(2024, 1, 2), date(2024, 1, 4))
    assert all("2024/00/03" in c for c in calls)                     # resume: ลองเฉพาะวันที่ค้าง



# ------------------------------------------------------------------ governor + auto review
from cfl.agent.governor import GovernorConfig, RiskGovernor  # noqa: E402


def test_governor_cuts_fast_restores_slowly(tmp_path):
    g = RiskGovernor(GovernorConfig(state_file=""), 0.5, 1.0, tmp_path / "g.json")
    assert g.update(10_000, "d1")["risk_pct"] == 0.5
    r = g.update(9_400, "d1")                                   # dd 6% → ×0.5 ทันที
    assert r["risk_pct"] == 0.25 and r["changed"]
    assert g.update(8_900, "d1")["risk_pct"] == 0.125           # dd 11% → ×0.25
    r = g.update(8_400, "d1")                                   # dd 16% → หยุด
    assert r["risk_pct"] == 0.0 and g.paused
    g.update(10_000, "d1")
    assert g.risk_pct == 0.0                                    # ฟื้นแล้วแต่ยังวันเดิม = ยังไม่เพิ่ม
    steps = [g.update(10_000, f"d{i}")["risk_pct"] for i in range(2, 30)]
    assert steps[0] == pytest.approx(0.12)                      # เริ่มจาก min 0.1 × 1.2
    assert all(b <= a * 1.2 + 1e-9 for a, b in zip(steps, steps[1:]))
    assert max(steps) == pytest.approx(0.5)                     # ไม่เกิน base
    g2 = RiskGovernor(GovernorConfig(), 0.5, 1.0, tmp_path / "g.json")
    assert g2.risk_pct == pytest.approx(0.5) and g2.peak == 10_000   # state ข้ามการรีสตาร์ท


def test_governor_never_exceeds_guard_cap(tmp_path):
    g = RiskGovernor(GovernorConfig(), 3.0, 1.0, tmp_path / "g.json")
    assert g.update(10_000, "d1")["risk_pct"] <= 1.0


def test_bot_uses_governor_risk_and_writes_auto_review(tmp_path, fake_strategy, monkeypatch):
    tb, bot, df = make_bot(tmp_path)
    bot.gov.risk_pct, bot.gov.peak = 0.25, 10_000                # สมมติถูกลดไว้แล้ว
    bot.gov.last_up_day = __import__("cfl.agent.governor", fromlist=["x"]).trading_day(NOW)
    bot.run_once(NOW)
    (p,) = tb.broker.open_positions()
    assert p.plan["risk_pct_used"] == 0.25 and p.risk_usd(tb.m.inst("XAUUSD")) <= 10_000 * 0.0025 + 1e-6
    assert "entry_quote" in p.plan and "regime" in p.plan
    p.plan["expected_r"] = 0.1
    monkeypatch.setitem(STRATEGIES, "t_sig", NS(key="t_sig", label="x",
                                                setup=lambda d, **k: last_bar_signal(d, side=0, exit_last=True)))
    bot.last_bar.clear()
    bot.run_once(NOW)
    rev = tb.broker.get(p.id).plan["auto_review"]
    assert rev["expected_r"] == 0.1 and rev["r_minus_expected"] == pytest.approx(rev["r"] - 0.1)
    sc = json.loads(tb.call("trade_reviews", {})[0])["scorecard"]
    assert sc["bot_live_vs_oos"]["t_sig"]["n"] == 1
    assert not tb.broker.get(p.id).reviewed                     # ทบทวนอัตโนมัติ ≠ คน/agent ทบทวนแล้ว


# ------------------------------------------------------------------ กฎจากภาษากฎ (rule) ในบอท
def test_bot_trades_rule_strategy_and_skips_when_closed(tmp_path):
    from cfl.agent.bot import BotConfig, RuleBot
    tb, _, df = make_bot(tmp_path)
    df.iloc[-2, df.columns.get_loc("close")] = df["high"].iloc[:-2].max() + 20   # แท่งปิดล่าสุดทะลุกรอบ
    df.iloc[-2, df.columns.get_loc("high")] = df.iloc[-2]["close"] + 1
    rule = {"long": "close > hh20", "sl_atr": 1.5, "tp_r": 2.0, "max_bars": 24}
    bc = BotConfig(symbols=["XAUUSD"], strategies=[{"name": "brk", "rule": rule}], regime_filter=False,
                   stop_file=str(tmp_path / "STOP"), governor={"state_file": str(tmp_path / "g.json")})
    bot = RuleBot(tb, bc, say=lambda *a: None)
    (k, _, why), = bot.chosen("XAUUSD")
    assert k == "brk" and "in-sample" in why
    bot.run_once(NOW)
    (p,) = tb.broker.open_positions()
    assert p.strategy == "brk" and p.side == 1 and p.plan["rule"] == rule and p.plan["expected_is_in_sample"]
    calls = []
    tb.m.live = lambda i: calls.append(1)                      # ห้ามดึงราคาเมื่อไม่จำเป็น
    bot.run_once(NOW + pd.Timedelta(minutes=5))               # แท่งถัดไปยังไม่ปิด
    bot.run_once(pd.Timestamp("2026-12-05 12:00", tz="UTC"))  # เสาร์ ตลาดปิด
    assert calls == []


def test_bot_rejects_bad_rule(tmp_path):
    from cfl.agent.bot import BotConfig, RuleBot
    tb, _, _ = make_bot(tmp_path)
    with pytest.raises(Exception):
        RuleBot(tb, BotConfig(strategies=[{"name": "x", "rule": {"long": "__import__('os')"}}]))


def test_delayed_feed_waits_for_complete_bar(tmp_path, fake_strategy, monkeypatch):
    """Yahoo ช้า ~10 นาที: ตอน 10:01 แท่ง 09:45 ยังมีข้อมูลไม่ครบ — ต้องไม่ตัดสินใจบนแท่งนั้น"""
    tb, bot, df = make_bot(tmp_path)
    monkeypatch.setattr(tb.m, "live", lambda i: Bars(df, "massive+yahoo", 0.0))
    d = bot.feed_delay("massive+yahoo")
    assert d == pd.Timedelta(minutes=12) and bot.feed_delay("mt5") == pd.Timedelta(0)
    assert closed_bars(df, NOW, d).index[-1] == df.index[-3]       # 09:30 ครบแล้ว (ข้อมูลถึง ~09:51)
    r = bot.run_once(NOW)
    assert r["bars"]["XAUUSD"] == df.index[-3]
    assert bot._next_due("XAUUSD") == df.index[-3] + pd.Timedelta(minutes=42)
    assert not bot.run_once(NOW + pd.Timedelta(minutes=10))["processed"]   # 10:11 แท่ง 09:45 ยังไม่ครบ


def test_bot_trades_local_strategy_file(tmp_path):
    """กลยุทธ์จากไฟล์ .py ในโฟลเดอร์ local (gitignore) เทรดคู่กับ config ได้ และไม่ถูกบันทึกเป็น rule"""
    d = tmp_path / "local"
    d.mkdir()
    (d / "my_idea.py").write_text(
        "import pandas as pd\n"
        "from cfl.fx.engine import Setup\n"
        "class S:\n"
        "    key = 'loc_sig'; label = 'local test'\n"
        "    def setup(self, df):\n"
        "        s = pd.Series(0, index=df.index); s.iloc[-1] = -1\n"
        "        return Setup(s, pd.Series(5.0, index=df.index), tp_r=2.0, max_bars=96)\n"
        "STRATEGIES = [S()]\n")
    (d / "_skip.py").write_text("raise RuntimeError('ไม่ควรถูกโหลด')\n")
    tb, bot, _ = make_bot(tmp_path, local_strategies=str(d))
    bot.cfg.strategies = []
    assert bot.local == ["loc_sig"]
    assert [k for k, _, _ in bot.chosen("XAUUSD")] == ["loc_sig"]
    bot.run_once(NOW)
    (p,) = tb.broker.open_positions()
    assert p.strategy == "loc_sig" and p.side == -1 and p.plan["local_strategy"] and p.plan["rule"] is None


# ------------------------------------------------------------------ ซ้อนกันได้ + แท่งมาเป็นก้อน
def signal_at(df, ts, side=-1, exit_at=None):
    sig = pd.Series(0, index=df.index)
    if ts in sig.index:
        sig[ts] = side
    ex = pd.Series(False, index=df.index)
    if exit_at is not None and exit_at in ex.index:
        ex[exit_at] = True
    return Setup(sig, pd.Series(5.0, index=df.index), tp_r=2.0, max_bars=96, exit_mask=ex)


STACK = {"allow_same_symbol": True, "max_usd_direction_risk_pct": 1.5}


def test_two_strategies_stack_on_same_bar_but_each_holds_one(tmp_path, monkeypatch):
    monkeypatch.setitem(STRATEGIES, "s_a", NS(key="s_a", label="a", setup=lambda d, **p: last_bar_signal(d, side=-1)))
    monkeypatch.setitem(STRATEGIES, "s_b", NS(key="s_b", label="b", setup=lambda d, **p: last_bar_signal(d, side=-1)))
    tb, bot, df = make_bot(tmp_path, risk=STACK, strategies=["s_a", "s_b"])
    bot.run_once(NOW)
    assert sorted(p.strategy for p in tb.broker.open_positions()) == ["s_a", "s_b"]
    # แท่งถัดไปมีสัญญาณใหม่อีก — แต่ละกลยุทธ์ถืออยู่แล้ว ต้องไม่เข้าเพิ่ม
    tb.m.df = gold_bars(end=NOW + pd.Timedelta(minutes=15))
    bot.run_once(NOW + pd.Timedelta(minutes=15))
    assert len(tb.broker.open_positions()) == 2


def test_same_symbol_still_blocked_when_guard_says_so(tmp_path, monkeypatch):
    monkeypatch.setitem(STRATEGIES, "s_a", NS(key="s_a", label="a", setup=lambda d, **p: last_bar_signal(d, side=-1)))
    monkeypatch.setitem(STRATEGIES, "s_b", NS(key="s_b", label="b", setup=lambda d, **p: last_bar_signal(d, side=-1)))
    tb, bot, _ = make_bot(tmp_path, strategies=["s_a", "s_b"])          # ค่า default: allow_same_symbol false
    bot.run_once(NOW)
    assert [p.strategy for p in tb.broker.open_positions()] == ["s_a"]


def _batched(tmp_path, monkeypatch, catchup=4, side=-1):
    """แท่งมาพร้อมกัน 3 แท่ง: สัญญาณอยู่แท่งแรกของก้อน → backtest เข้าแท่งถัดไปแล้วยังถือ"""
    tb, bot, df = make_bot(tmp_path, catchup_max_bars=catchup)
    c = closed_bars(df, NOW)
    sig_bar = c.index[-3]
    monkeypatch.setitem(STRATEGIES, "t_sig", NS(key="t_sig", label="x",
                                                setup=lambda d, **p: signal_at(d, sig_bar, side)))
    bot.last_bar["XAUUSD"] = c.index[-4]                                # เห็นล่าสุดแค่แท่งก่อนก้อน
    return tb, bot, c, sig_bar


def test_signal_inside_batch_is_joined_late_with_backtest_levels(tmp_path, monkeypatch):
    from cfl.fx import engine
    tb, bot, c, sig_bar = _batched(tmp_path, monkeypatch)
    inst = tb.m.inst("XAUUSD")
    _, state = engine.run(c, signal_at(c, sig_bar), inst.spread)
    assert state["status"] == "open"
    bot.run_once(NOW)
    (p,) = tb.broker.open_positions()
    assert p.sl == pytest.approx(state["sl"], abs=0.01) and p.tp == pytest.approx(state["tp"], abs=0.01)
    assert p.plan["signal_bar"] == sig_bar.isoformat() and p.plan["late_bars"] == 2
    assert p.plan["entry_bar"] == (sig_bar + pd.Timedelta(minutes=15)).isoformat()
    bot.last_bar.clear()
    bot.last_bar["XAUUSD"] = c.index[-4]
    bot.run_once(NOW)
    assert len(tb.broker.positions) == 1                                # ไม่เข้าซ้ำ


def test_batch_catchup_can_be_turned_off(tmp_path, monkeypatch):
    tb, bot, *_ = _batched(tmp_path, monkeypatch, catchup=0)
    bot.run_once(NOW)
    assert not tb.broker.positions


def test_exit_rule_on_bar_inside_batch_closes(tmp_path, fake_strategy, monkeypatch):
    tb, bot, df = make_bot(tmp_path)
    bot.run_once(NOW)
    (p,) = tb.broker.open_positions()
    later = gold_bars(end=NOW + pd.Timedelta(minutes=45))
    tb.m.df = later
    mid_bar = closed_bars(later, NOW + pd.Timedelta(minutes=45)).index[-2]   # กติกาออกบนแท่งกลางก้อน ไม่ใช่แท่งสุดท้าย
    monkeypatch.setitem(STRATEGIES, "t_sig", NS(key="t_sig", label="x",
                                                setup=lambda d, **k: signal_at(d, None, exit_at=mid_bar)))
    bot.run_once(NOW + pd.Timedelta(minutes=45))
    assert not tb.broker.open_positions() and tb.broker.positions[0].close_reason == "session"
