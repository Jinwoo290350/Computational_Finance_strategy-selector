"""M8 Vibe Trading Agent: ภาษากฎ (ปลอดภัย + ไม่มี look-ahead), RiskGuard, paper broker, agent loop"""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from cfl.agent import rules
from cfl.agent.agent import VibeAgent
from cfl.agent.paper import PaperBroker
from cfl.agent.tools import AgentConfig, Market, RiskGuard, Toolbox, validate
from cfl.fx import advisor, engine, instruments

WED_LONDON = pd.Timestamp("2026-12-02 10:00", tz="UTC")     # พุธ ตลาดเปิด


def m15(n: int = 3000, seed: int = 3, start: str = "2026-09-01", price: float = 1.10,
        vol: float = 0.0006) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="15min", tz="UTC")
    c = price * np.exp(np.cumsum(rng.normal(0, vol, n)))
    o = np.r_[price, c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 3, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 3, n)))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, index=idx)


# ------------------------------------------------------------------ rules
RULE = {"long": "crossover(ema20, ema50) and rsi > 50 and hour_ldn >= 7",
        "short": "close < lowest(lag(low, 1), 10) and atr > sma(atr, 50)",
        "sl_atr": 1.5, "tp_r": 2.0}


def test_rule_has_no_lookahead():
    """แก้ข้อมูล "อนาคต" หลังแท่ง k แล้ว signal/sl ถึงแท่ง k ต้องเหมือนเดิมทุกตัว"""
    df = m15()
    base = rules.build_setup(df, rules.Rule.from_dict(RULE))
    k = 2000
    mut = df.copy()
    mut.iloc[k + 1:, :] = mut.iloc[k + 1:, :] * 1.05
    alt = rules.build_setup(mut, rules.Rule.from_dict(RULE))
    pd.testing.assert_series_equal(base.signal.iloc[:k + 1], alt.signal.iloc[:k + 1])
    pd.testing.assert_series_equal(base.sl_dist.iloc[:k + 1], alt.sl_dist.iloc[:k + 1])
    assert (base.signal != 0).sum() > 10       # มี signal จริง ไม่ใช่ผ่านเพราะว่าง


def test_crossover_and_edge():
    df = m15(400)
    ev = rules._Eval(df)
    x = ev.run("crossover(ema9, ema20)")
    e9, e20 = ev.names["ema9"], ev.names["ema20"]
    manual = (e9 > e20) & (e9.shift(1) <= e20.shift(1))
    assert (x == manual.fillna(False)).all()
    s = rules.build_setup(df, rules.Rule.from_dict({"long": "rsi > 0"}))
    assert (s.signal == 1).sum() == 1          # edge=True: เข้าแค่ตอนเปลี่ยนเป็นจริงครั้งแรก


@pytest.mark.parametrize("expr", [
    "__import__('os').system('ls')", "close.__class__", "open('x')", "[c for c in close]",
    "lambda: 1", "close[0]", "foo > 1", "lag(close, -1) > 0", "1 > 0",
])
def test_rule_rejects_unsafe_or_invalid(expr):
    with pytest.raises(rules.RuleError):
        rules.build_setup(m15(300), rules.Rule.from_dict({"long": expr}))


def test_rule_backtests_through_engine():
    df = m15()
    tr, _ = engine.run(df, rules.build_setup(df, rules.Rule.from_dict(RULE)), 0.0001)
    assert len(tr) > 5 and set(tr["side"]) <= {-1, 1}


# ------------------------------------------------------------------ risk guard
def _check(**kw):
    base = dict(side=1, entry=1.1000, sl=1.0980, tp=1.1040, risk_pct=0.5, equity=10_000,
                day_pnl=0.0, n_open=0, verdict_level=advisor.GO, override_reason=None)
    return RiskGuard({}).check_order(**{**base, **kw})


def test_risk_guard():
    assert _check() == []
    assert _check(sl=1.1010)                                   # SL ผิดฝั่ง
    assert _check(tp=1.1010)                                   # RR 0.5 < 1
    assert _check(risk_pct=2.0)                                # เกินเพดาน
    assert _check(n_open=3)
    assert _check(day_pnl=-300)                                # ขาดทุน 3% ของวัน
    assert _check(verdict_level=advisor.NO)                    # advisor ไม่เล่น
    assert _check(verdict_level=advisor.NO, override_reason="ผู้ใช้สั่ง") == []
    assert _check(market_open=False, override_reason="x")      # ตลาดปิดฝืนไม่ได้


# ------------------------------------------------------------------ paper broker
def test_paper_sl_first_and_persist(tmp_path):
    fx = instruments.load()
    inst = fx.instruments["EURUSD"]
    b = PaperBroker(tmp_path / "p.json", 10_000)
    t0 = pd.Timestamp("2026-12-02 10:05", tz="UTC")
    p = b.open(inst, 1, 1.0, 1.1000, 0.0001, sl=1.0980, tp=1.1040, now=t0)
    assert p.entry == pytest.approx(1.10005)
    idx = pd.date_range("2026-12-02 10:00", periods=4, freq="15min", tz="UTC")
    bars = pd.DataFrame({"open": [1.1, 1.1, 1.1, 1.1], "high": [1.2, 1.1010, 1.1050, 1.1],
                         "low": [1.0, 1.0990, 1.0970, 1.1], "close": [1.1] * 4}, index=idx)
    # แท่ง 10:00 (ที่เข้ากลางแท่ง) ถูกข้าม; แท่ง 10:30 แตะทั้ง TP และ SL → นับ SL
    closed = b.mark(inst, bars)
    assert len(closed) == 1 and closed[0].close_reason == "sl"
    assert closed[0].pnl_usd == pytest.approx(-(1.10005 - 1.0980) / 0.0001 * 10, abs=0.01)
    b2 = PaperBroker(tmp_path / "p.json")
    assert b2.balance == pytest.approx(b.balance) and not b2.open_positions()


# ------------------------------------------------------------------ validation
def test_validate_schema():
    sch = {"type": "object", "properties": {"a": {"type": "integer"},
                                            "s": {"type": "string", "enum": ["buy", "sell"]}},
           "required": ["s"], "additionalProperties": False}
    assert validate(sch, {"s": "buy", "a": 3}) == []
    assert validate(sch, {"a": 3})                      # ขาด required
    assert validate(sch, {"s": "long"})                 # enum
    assert validate(sch, {"s": "buy", "a": True})       # bool ไม่ใช่ int
    assert validate(sch, {"s": "buy", "z": 1})          # field แปลก


# ------------------------------------------------------------------ agent loop (fake API + fake market)
class FakeMarket(Market):
    def __init__(self, fx):
        super().__init__(fx)
        self.df = m15(3000, start="2026-11-01")

    def now(self):
        return WED_LONDON

    def live(self, inst):
        from cfl.fx.data import Bars
        return Bars(self.df, "test", 0.0)

    def hist(self, inst):
        return self.df

    def quote(self, inst):
        return float(self.df["close"].iloc[-1]), inst.spread, "test"

    def verdict(self, inst):
        return NS(level=advisor.GO)


class FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        for b in self.msg.content:
            if b.type == "text":
                yield NS(type="content_block_delta", delta=NS(type="text_delta", text=b.text))

    def get_final_message(self):
        return self.msg


class FakeClient:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **kw):
        self.calls.append(json.loads(json.dumps(kw["messages"], default=lambda o: o.__dict__)))
        return FakeStream(self.script.pop(0))


def _msg(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks),
              usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0))


PLAN = {"bull_case": "เทรนด์ขึ้น", "bear_case": "ใกล้แนวต้าน", "invalidation": "หลุด SL"}


def _tb(tmp_path, approve, critic=None, critic_cfg=None):
    cfg = AgentConfig(paper={"start_balance": 10_000, "state_file": str(tmp_path / "p.json")},
                      journal_file=str(tmp_path / "j.jsonl"),
                      critic=critic_cfg or {"enabled": True, "block_on_reject": False})
    fx = instruments.load()
    return cfg, Toolbox(cfg, fx, FakeMarket(fx), approve=approve, critic=critic)


def test_agent_order_needs_approval(tmp_path):
    cards = []
    cfg, tb = _tb(tmp_path, approve=lambda c, *a: cards.append(c) or False)
    px = float(tb.m.df["close"].iloc[-1])
    order = NS(type="tool_use", id="tu1", name="place_paper_order",
               input={"symbol": "EURUSD", "side": "buy", "sl": px - 0.0020, "tp": px + 0.0040,
                      "risk_pct": 0.5, "reason": "test", **PLAN})
    client = FakeClient([_msg("tool_use", NS(type="text", text="ส่งเลย"), order),
                         _msg("end_turn", NS(type="text", text="ไม่ได้ส่งครับ"))])
    agent = VibeAgent(tb, cfg, client=client)
    out = agent.ask("buy ยูโร")
    assert out == "ไม่ได้ส่งครับ"
    assert len(cards) == 1 and "BUY EURUSD" in cards[0]
    assert not tb.broker.open_positions()                       # ผู้ใช้ไม่อนุมัติ = ไม่เปิด
    res = agent.messages[2]["content"][0]
    assert res["tool_use_id"] == "tu1" and "declined_by_user" in res["content"]
    assert [m["role"] for m in agent.messages] == ["user", "assistant", "user", "assistant"]


def test_agent_order_filled_when_approved(tmp_path):
    cfg, tb = _tb(tmp_path, approve=lambda c, *a: True)
    px = float(tb.m.df["close"].iloc[-1])
    order = NS(type="tool_use", id="tu1", name="place_paper_order",
               input={"symbol": "EURUSD", "side": "sell", "sl": px + 0.0020, "tp": px - 0.0040,
                      "reason": "test", **PLAN})
    client = FakeClient([_msg("tool_use", order), _msg("end_turn", NS(type="text", text="ok"))])
    VibeAgent(tb, cfg, client=client).ask("sell")
    (p,) = tb.broker.open_positions()
    assert p.side == -1 and p.lots > 0
    risk = p.risk_usd(tb.fx.instruments["EURUSD"])
    assert risk <= 10_000 * 0.005 + 1e-6                        # default 0.5% ปัดลง


def test_agent_refusal_rolls_back(tmp_path):
    cfg, tb = _tb(tmp_path, approve=lambda c, *a: True)
    client = FakeClient([_msg("refusal")])
    notes = []
    from cfl.agent.agent import Hooks
    agent = VibeAgent(tb, cfg, client=client, hooks=Hooks(on_notice=notes.append))
    assert agent.ask("x") == "" and agent.messages == [] and notes


# ------------------------------------------------------------------ flow ใหม่: discipline / critic / reflection
def test_rule_discipline_helpers():
    a = {"long": "crossover(ema20, ema50) and rsi > 50", "sl_atr": 1.5}
    b = {"long": "crossover(ema20, ema50) and rsi > 55", "sl_atr": 1.5}
    c = {"short": "close < ll20 and hour_ny >= 8"}
    assert rules.similarity(a, a) == 1.0
    assert rules.similarity(a, b) > rules.similarity(a, c)
    assert rules.complexity(a) < rules.MAX_COMPLEXITY
    big = {"long": " and ".join(f"rsi > {i}" for i in range(20))}
    assert rules.complexity(big) > rules.MAX_COMPLEXITY


def test_backtest_requires_hypothesis_and_flags_retuning(tmp_path):
    cfg, tb = _tb(tmp_path, approve=lambda c, *a: True)
    rule = {"long": "crossover(ema20, ema50) and rsi > 50"}
    out, err = tb.call("backtest", {"symbol": "EURUSD", "rule": rule})
    assert err and "hypothesis" in out
    hyp = "เทรนด์สั้นตัดขึ้นพร้อมโมเมนตัม = แรงซื้อต่อเนื่อง"
    out, err = tb.call("backtest", {"symbol": "EURUSD", "rule": rule, "hypothesis": hyp})
    r1 = json.loads(out)
    assert not err and r1["honesty"]["ideas_tested_all_time"] == 1
    out, _ = tb.call("backtest", {"symbol": "EURUSD", "hypothesis": hyp,
                                  "rule": {"long": "crossover(ema20, ema50) and rsi > 52"}})
    r2 = json.loads(out)
    assert r2["discipline"]["similar_tested_before"] == 1 and "warning" in r2["discipline"]
    assert r2["honesty"]["ideas_tested_all_time"] == 2     # นับจาก journal = ข้าม session ได้
    big = {"long": " and ".join(f"rsi > {i}" for i in range(20))}
    out, err = tb.call("backtest", {"symbol": "EURUSD", "rule": big, "hypothesis": hyp})
    assert err and "ซับซ้อน" in out


def _order(tb, **kw):
    px = float(tb.m.df["close"].iloc[-1])
    args = {"symbol": "EURUSD", "side": "buy", "sl": px - 0.0020, "tp": px + 0.0040,
            "reason": "t", **PLAN, **kw}
    return json.loads(tb.call("place_paper_order", args)[0])


def test_order_requires_bear_case(tmp_path):
    cfg, tb = _tb(tmp_path, approve=lambda c, *a: True)
    px = float(tb.m.df["close"].iloc[-1])
    out, err = tb.call("place_paper_order", {"symbol": "EURUSD", "side": "buy", "sl": px - 0.002,
                                             "reason": "t"})
    assert err and "bear_case" in out


def test_critic_shown_on_card_and_can_block(tmp_path):
    cards, seen = [], {}

    def critic(plan, facts):
        seen.update(plan=plan, facts=facts)
        return {"stance": "reject", "concerns": ["RR ต่ำเทียบ ATR"], "suggested_risk_pct": 0.0,
                "summary": "ไม่คุ้ม"}

    cfg, tb = _tb(tmp_path, approve=lambda c, *a: cards.append(c) or True, critic=critic)
    res = _order(tb)
    assert res["status"] == "filled" and "⛔ reject" in cards[0] and "RR ต่ำเทียบ ATR" in cards[0]
    assert seen["plan"]["bear_case"] == "ใกล้แนวต้าน" and "spread_cost_r" in seen["facts"]
    assert tb.broker.open_positions()[0].plan["critic"]["stance"] == "reject"

    cfg2, tb2 = _tb(tmp_path / "b", approve=lambda c, *a: True, critic=critic,
                    critic_cfg={"enabled": True, "block_on_reject": True})
    assert _order(tb2)["status"] == "blocked_by_critic" and not tb2.broker.open_positions()


def test_trade_reviews_and_reflection(tmp_path):
    cfg, tb = _tb(tmp_path, approve=lambda c, *a: True,
                  critic=lambda p, f: {"stance": "approve", "concerns": [], "suggested_risk_pct": 0.5,
                                       "summary": "ok"})
    pid = _order(tb)["id"]
    json.loads(tb.call("close_paper_position", {"position_id": pid, "reason": "จบ"})[0])
    rv = json.loads(tb.call("trade_reviews", {"only_unreviewed": True})[0])
    assert rv["unreviewed"] == 1 and rv["trades"][0]["plan"]["bear_case"] == "ใกล้แนวต้าน"
    sc = rv["scorecard"]
    assert sc["n"] == 1 and sc["random_baseline_r"] < 0 and "approve" in sc["avg_r_by_critic_stance"]
    tb.call("journal_note", {"text": "เข้าก่อนแท่งยืนยัน", "tags": ["lesson"], "trade_id": pid})
    assert json.loads(tb.call("trade_reviews", {"only_unreviewed": True})[0])["unreviewed"] == 0


def test_critic_parses_structured_output_and_degrades():
    from cfl.agent.critic import Critic
    good = NS(stop_reason="end_turn", content=[NS(type="text", text=json.dumps(
        {"stance": "reduce", "concerns": ["a", "b", "c", "d", "e"], "suggested_risk_pct": 0.25,
         "summary": "ลด"}))])
    calls = []
    client = NS(beta=NS(messages=NS(create=lambda **kw: calls.append(kw) or good)))
    out = Critic(client).review({"side": "buy"}, {"rr": 2})
    assert out["stance"] == "reduce" and len(out["concerns"]) == 4
    fmt = calls[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and "messages" in calls[0] and "tools" not in calls[0]
    refused = NS(beta=NS(messages=NS(create=lambda **kw: NS(stop_reason="refusal", content=[]))))
    assert Critic(refused).review({}, {})["stance"] == "unavailable"

    def boom(**kw):
        raise TypeError("Could not resolve authentication method")
    assert Critic(NS(beta=NS(messages=NS(create=boom)))).review({}, {})["stance"] == "unavailable"


# ------------------------------------------------------------------ regime / profile / focus
from cfl.fx import profile as fx_profile, regime  # noqa: E402


def _long_m15(days: int = 220, seed: int = 5):
    df = m15(days * 96, seed=seed, start="2025-12-01", vol=0.0012)
    ny = df.index.tz_convert("America/New_York")
    closed = (ny.weekday == 5) | ((ny.weekday == 4) & (ny.hour >= 17)) | ((ny.weekday == 6) & (ny.hour < 17))
    return df[~closed]


def test_regime_no_lookahead_and_availability():
    df = _long_m15()
    base = regime.regimes(df)
    assert len(base) > 30 and set(base["trend"]) <= {"trend_up", "trend_down", "range"}
    cut = base["available_at"].iloc[40]
    mut = df.copy()
    mut.loc[mut.index >= cut, ["open", "high", "low", "close"]] *= 1.3
    alt = regime.regimes(mut)
    pd.testing.assert_frame_equal(base.iloc[:41], alt.iloc[:41])
    # ไม้ที่เข้าก่อนวันปิด ต้องเห็น regime ของวันก่อนหน้า ไม่ใช่วันนี้
    t = base["available_at"].iloc[41] - pd.Timedelta(minutes=30)
    lab = regime.label_at(pd.DatetimeIndex([t]), base)
    assert lab["er"].iloc[0] == pytest.approx(base["er"].iloc[40])


def test_regime_current_skips_unfinished_day():
    df = _long_m15()
    reg = regime.regimes(df)
    now = reg["available_at"].iloc[-1] + pd.Timedelta(hours=3)        # กลางวันถัดไป
    partial = df[df.index < now]
    cur = regime.current(partial, now)
    assert cur["as_of_day"] == str(reg.index[-1].date())


def test_perf_by_regime_counts():
    df = _long_m15()
    reg = regime.regimes(df)
    times = reg["available_at"].iloc[5:35] + pd.Timedelta(hours=2)
    tr = pd.DataFrame({"entry_time": times.values, "r": np.linspace(-1, 1, len(times)),
                       "symbol": "XAUUSD", "strategy": "s1"})
    p = regime.perf_by_regime(tr, {"XAUUSD": reg})
    allrow = p[p["axis"] == "all"].iloc[0]
    assert allrow["n"] == len(times)
    assert p[p["axis"] == "trend"]["n"].sum() == len(times)


def test_profile_and_usd_sign():
    fx = instruments.load()
    inst = fx.instruments["XAUUSD"]
    df = _long_m15() * 0 + _long_m15() * 2000 / 1.1
    out = fx_profile.build(inst, df, "Asia/Bangkok", others={"EURUSD": _long_m15(seed=9)})
    assert len(out["by_hour_local"]) >= 20 and out["cheapest_hours_local"]
    assert out["spread_source"] == "config" and "EURUSD" in out["corr_h1_90d"]
    assert fx_profile.usd_sign("XAUUSD") == -1 and fx_profile.usd_sign("USDJPY") == 1


def test_focus_holdout_blocks_trading_and_idea_search(tmp_path):
    cfg, tb = _tb(tmp_path, approve=lambda c, *a: True)
    cfg.focus = {"primary": ["XAUUSD"], "holdout": ["GBPUSD"]}
    assert tb.role("XAUUSD") == "primary" and tb.role("EURUSD") == "secondary" and tb.role("GBPUSD") == "holdout"
    px = float(tb.m.df["close"].iloc[-1])
    res = json.loads(tb.call("place_paper_order", {"symbol": "GBPUSD", "side": "buy", "sl": px - 0.002,
                                                   "tp": px + 0.004, "reason": "t", **PLAN})[0])
    assert res["status"] == "blocked_by_risk_guard" and "holdout" in res["reasons"][0]
    rule, hyp = {"long": "crossover(ema20, ema50)"}, "โมเมนตัมสั้นตัดขึ้น = แรงซื้อเข้า"
    out, err = tb.call("backtest", {"symbol": "GBPUSD", "rule": rule, "hypothesis": hyp})
    assert err and "holdout" in out                                       # ห้ามใช้หาไอเดีย
    out, err = tb.call("backtest", {"symbol": "GBPUSD", "rule": rule, "hypothesis": hyp, "holdout_check": True})
    assert err and "ยังไม่เคยทดสอบ" in out                                  # ต้องทดสอบบนคู่หลักก่อน
    tb.call("backtest", {"symbol": "XAUUSD", "rule": rule, "hypothesis": hyp})
    out, err = tb.call("backtest", {"symbol": "GBPUSD", "rule": rule, "hypothesis": hyp, "holdout_check": True})
    r = json.loads(out)
    assert not err and r["holdout"]["previous_checks_of_similar_rules"] == 0
    assert r["honesty"]["ideas_tested_all_time"] == 1                    # เช็ก holdout ไม่นับเป็นไอเดียใหม่
    out, _ = tb.call("backtest", {"symbol": "GBPUSD", "rule": rule, "hypothesis": hyp, "holdout_check": True})
    assert "warning" in json.loads(out)["holdout"]                       # เช็กซ้ำ = holdout เริ่มไม่สะอาด


def test_risk_guard_usd_exposure_and_same_symbol():
    g = RiskGuard({"max_usd_direction_risk_pct": 1.0})
    base = dict(entry=1.1, sl=1.09, tp=1.12, equity=10_000, day_pnl=0.0, n_open=1,
                verdict_level=advisor.GO, override_reason=None)
    xau_buy = [("XAUUSD", 1, 0.5)]                                     # short USD 0.5%
    assert g.check_order(side=1, risk_pct=0.5, symbol="EURUSD", open_exposure=xau_buy, **base) == []
    bad = g.check_order(side=1, risk_pct=0.8, symbol="EURUSD", open_exposure=xau_buy, **base)
    assert any("short USD" in b for b in bad)                           # 1.3% > 1.0%
    # USDJPY sell = short USD ด้วย; USDJPY buy = long USD ไม่นับรวม
    assert any("USD" in b for b in g.check_order(side=-1, risk_pct=0.8, symbol="USDJPY",
                                                 open_exposure=xau_buy, entry=150, sl=151, tp=148,
                                                 **{k: v for k, v in base.items() if k not in ("entry", "sl", "tp")}))
    assert g.check_order(side=1, risk_pct=0.8, symbol="USDJPY", open_exposure=xau_buy, entry=150,
                         sl=149, tp=152, **{k: v for k, v in base.items() if k not in ("entry", "sl", "tp")}) == []
    assert any("เปิดอยู่แล้ว" in b for b in g.check_order(side=-1, risk_pct=0.3, symbol="XAUUSD",
                                                          open_exposure=xau_buy, entry=2000, sl=2010,
                                                          tp=1980, **{k: v for k, v in base.items()
                                                                      if k not in ("entry", "sl", "tp")}))
