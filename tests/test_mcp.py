"""MCP server: order ต้องยืนยัน 2 ขั้น (needs_confirmation → confirm_order) และ tool annotations"""

from __future__ import annotations

import json

import pytest

from cfl.mcp_server import LabServer, TOKEN_TTL_S
from test_agent import PLAN, _tb


def _lab(tmp_path):
    cfg, tb = _tb(tmp_path, approve=lambda *a: True)
    return LabServer(cfg, tb), tb


def _order_args(tb, **kw):
    px = float(tb.m.df["close"].iloc[-1])
    return {"symbol": "EURUSD", "side": "buy", "sl": px - 0.002, "tp": px + 0.004, "reason": "t", **PLAN, **kw}


def test_order_needs_confirmation_then_fills(tmp_path):
    lab, tb = _lab(tmp_path)
    out, err = lab.call("place_paper_order", _order_args(tb))
    res = json.loads(out)
    assert not err and res["status"] == "needs_confirmation" and "BUY EURUSD" in res["card"]
    assert not tb.broker.open_positions()                         # ยังไม่เปิดจนกว่าจะยืนยัน
    out, err = lab.call("confirm_order", {"token": res["token"]})
    assert not err and json.loads(out)["status"] == "filled" and len(tb.broker.open_positions()) == 1
    out, err = lab.call("confirm_order", {"token": res["token"]})  # ใช้ token ซ้ำไม่ได้
    assert err


def test_confirm_rechecks_risk_guard(tmp_path):
    lab, tb = _lab(tmp_path)
    tok = json.loads(lab.call("place_paper_order", _order_args(tb))[0])["token"]
    tb.guard.r["max_open_positions"] = 0                         # สถานการณ์เปลี่ยนระหว่างรอยืนยัน
    res = json.loads(lab.call("confirm_order", {"token": tok})[0])
    assert res["status"] == "blocked_by_risk_guard" and not tb.broker.open_positions()


def test_token_expires(tmp_path, monkeypatch):
    lab, tb = _lab(tmp_path)
    tok = json.loads(lab.call("place_paper_order", _order_args(tb))[0])["token"]
    lab.pending[tok]["t"] -= TOKEN_TTL_S + 1
    out, err = lab.call("confirm_order", {"token": tok})
    assert err and "หมดอายุ" in out and not tb.broker.open_positions()


def test_close_also_two_step_and_annotations(tmp_path):
    lab, tb = _lab(tmp_path)
    lab.call("confirm_order", {"token": json.loads(lab.call("place_paper_order", _order_args(tb))[0])["token"]})
    pid = tb.broker.open_positions()[0].id
    res = json.loads(lab.call("close_paper_position", {"position_id": pid, "reason": "พอ"})[0])
    assert res["status"] == "needs_confirmation" and tb.broker.open_positions()
    lab.call("confirm_order", {"token": res["token"]})
    assert not tb.broker.open_positions()
    ann = {t.name: t.annotations for t in lab.tools()}
    assert ann["market_overview"].read_only_hint and not ann["place_paper_order"].read_only_hint
    assert ann["confirm_order"].destructive_hint
    j = [json.loads(x) for x in (tmp_path / "j.jsonl").read_text().splitlines()]
    assert any(r["kind"] == "order_pending" for r in j) and not any(r["kind"] == "order_declined" for r in j)
