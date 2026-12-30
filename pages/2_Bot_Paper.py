"""พอร์ตบอท paper — สถานะ service, equity, ไม้ที่เปิด/ปิด, ผลจริงเทียบ backtest ต่อกลยุทธ์, log

streamlit run app.py → เมนูซ้าย "Bot Paper"
อ่านอย่างเดียว: ไม่ส่ง/ไม่ปิด order และไม่เขียนไฟล์บัญชี (บอทเป็นคนเดียวที่เขียน)
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cfl.agent.paper import PaperBroker
from cfl.agent.tools import AgentConfig, Market
from cfl.fx import instruments
from cfl.scripts import bot_service

st.set_page_config(page_title="Bot Paper", page_icon="🤖", layout="wide")

acfg = AgentConfig.load()
fx = instruments.load()
TZ = fx.display_tz
POS, NEG, MUTED, GRID, LINE = "#0ca30c", "#d03b3b", "#898781", "#e1e0d9", "#2a78d6"


@st.cache_resource
def market() -> Market:
    return Market(fx, ttl=60)


def local(ts) -> str:
    return pd.Timestamp(ts).tz_convert(TZ).strftime("%a %d %b %H:%M") if ts else ""


def money(x: float) -> str:
    return f"{x:+,.2f}" if x else "0.00"


@st.fragment(run_every=60)
def page() -> None:
    broker = PaperBroker(acfg.path(acfg.paper["state_file"]), acfg.paper.get("start_balance", 10_000))
    bot = acfg.bot or {}
    gov_path = acfg.path((bot.get("governor") or {}).get("state_file", "data/agent/governor.json"))
    gov = json.loads(gov_path.read_text()) if gov_path.exists() else {}
    stop = acfg.path(bot.get("stop_file", "data/agent/STOP")).exists()
    pid = bot_service.running_pid()
    log = bot_service.LOG.read_text(errors="replace").splitlines() if bot_service.LOG.exists() else []
    beats = [ln for ln in log if ln.startswith("[")]

    # ---------------------------------------------------------------- สถานะ
    if pid:
        st.success(f"🤖 บอทรันอยู่ (service {bot_service.LABEL}, pid {pid})"
                   + (f" — ล่าสุด {beats[-1]}" if beats else ""))
    elif bot_service.PLIST.exists():
        st.error("บอทติดตั้งเป็น service แล้วแต่ไม่ได้รัน — ดู log ด้านล่าง หรือ `python -m cfl.scripts.bot_service restart`")
    else:
        st.warning("ยังไม่ได้ติดตั้ง service — `python -m cfl.scripts.bot_service install` (หรือบอทอาจรันอยู่ใน terminal)")
    if stop:
        st.warning("มีไฟล์ STOP — บอทไม่เปิดไม้ใหม่ (ไม้เดิมยังดูแลต่อ)")
    if gov.get("paused"):
        st.error("governor หยุดเปิดไม้ใหม่เพราะ drawdown ถึงเกณฑ์")

    # ---------------------------------------------------------------- ราคาปัจจุบัน → unrealized
    opened = broker.open_positions()
    rows, unreal = [], 0.0
    for p in opened:
        inst = fx.instruments[p.symbol]
        try:
            px = float(market().live_prices(inst)["close"].iloc[-1])
        except Exception:  # noqa: BLE001
            px = None
        pnl = p.pnl_at(inst, px) if px is not None else 0.0
        unreal += pnl
        rows.append({"เปิดเมื่อ": local(p.open_time), "คู่": p.symbol, "ทิศ": "BUY" if p.side > 0 else "SELL",
                     "lot": p.lots, "เข้า": p.entry, "SL": p.sl, "TP": p.tp, "ตอนนี้": px,
                     "R": round(p.r_at(px), 2) if px is not None else None, "P&L $": round(pnl, 2),
                     "กลยุทธ์": p.strategy, "id": p.id})
    closed = sorted([p for p in broker.positions if not p.is_open], key=lambda p: p.close_time)
    start = float(acfg.paper.get("start_balance", 10_000))
    equity = broker.balance + unreal
    today0 = pd.Timestamp.now(tz=TZ).normalize()
    day_pnl = sum(p.pnl_usd for p in closed if pd.Timestamp(p.close_time) >= today0) + unreal

    c = st.columns(3) + st.columns(3)
    c[0].metric("Equity", f"${equity:,.2f}", money(equity - start))
    c[1].metric("Balance", f"${broker.balance:,.2f}")
    c[2].metric("Unrealized", f"${unreal:+,.2f}")
    c[3].metric("วันนี้", f"${day_pnl:+,.2f}")
    peak = max(float(gov.get("peak_equity") or start), equity)
    c[4].metric("Drawdown", f"{(1 - equity / peak) * 100:.2f}%")
    c[5].metric("เสี่ยงต่อไม้", f"{gov.get('risk_pct', bot.get('risk_pct', 0.5))}%")

    # ---------------------------------------------------------------- ไม้ที่เปิด
    st.subheader(f"ไม้ที่เปิดอยู่ ({len(opened)})")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("ไม่มีไม้เปิด — บอทรอสัญญาณ (A/B: แท่ง H1 ปิด 14:00–01:00 น., EMA: 20:00–23:00 น. เวลาไทย)")

    # ---------------------------------------------------------------- equity curve
    st.subheader("กราฟ Equity")
    if closed:
        t = [pd.Timestamp(closed[0].open_time)] + [pd.Timestamp(p.close_time) for p in closed]
        eq = [start] + list(start + pd.Series([p.pnl_usd for p in closed]).cumsum())
        if opened:
            t.append(pd.Timestamp.now(tz="UTC"))
            eq.append(equity)
        fig = go.Figure(go.Scatter(x=pd.DatetimeIndex(t).tz_convert(TZ), y=eq, mode="lines+markers",
                                   line=dict(color=LINE, width=2), marker=dict(size=5),
                                   hovertemplate="%{x|%d %b %H:%M}<br>$%{y:,.2f}<extra></extra>"))
        fig.add_hline(y=start, line=dict(color=MUTED, dash="dot", width=1))
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
        fig.update_xaxes(gridcolor=GRID, color=MUTED)
        fig.update_yaxes(gridcolor=GRID, color=MUTED, tickprefix="$")
        st.plotly_chart(fig, width="stretch")
    else:
        st.caption(f"ยังไม่มีไม้ที่ปิด — เริ่มต้น ${start:,.0f}")

    # ---------------------------------------------------------------- ต่อกลยุทธ์: จริง vs backtest
    if closed:
        st.subheader("ผลจริงเทียบ backtest ต่อกลยุทธ์")
        recs = []
        for p in closed:
            rv = p.plan.get("auto_review") or {}
            recs.append({"กลยุทธ์": p.strategy, "r": rv.get("r", p.r_at(p.exit)), "exp": p.plan.get("expected_r"),
                         "pnl": p.pnl_usd})
        d = pd.DataFrame(recs)
        g = d.groupby("กลยุทธ์").agg(ไม้=("r", "size"), ชนะ=("r", lambda x: f"{(x > 0).mean():.0%}"),
                                      รวม_R=("r", "sum"), เฉลี่ย_R=("r", "mean"),
                                      คาด_R=("exp", "first"), กำไร_usd=("pnl", "sum")).round(3)
        st.dataframe(g, width="stretch")
        st.caption("ไม้น้อยกว่า ~30 ไม้ต่อกลยุทธ์ ค่าเฉลี่ยยังแกว่งมาก — อย่าตัดสินจากไม่กี่ไม้")

        st.subheader(f"ไม้ที่ปิดแล้ว ({len(closed)})")
        hist = [{"ปิดเมื่อ": local(p.close_time), "เปิดเมื่อ": local(p.open_time), "คู่": p.symbol,
                 "ทิศ": "BUY" if p.side > 0 else "SELL", "lot": p.lots, "เข้า": p.entry, "ออก": p.exit,
                 "R": round(p.r_at(p.exit), 2), "P&L $": p.pnl_usd, "ออกด้วย": p.close_reason,
                 "กลยุทธ์": p.strategy} for p in reversed(closed)]
        st.dataframe(pd.DataFrame(hist), hide_index=True, width="stretch")

    # ---------------------------------------------------------------- กลยุทธ์ + log
    with st.expander("กลยุทธ์ที่บอทเทรด / log ล่าสุด"):
        heads = [ln for ln in log if ln.lstrip().startswith(("XAUUSD:", "🤖"))]
        for ln in heads[-2:]:
            st.text(ln.strip())
        st.code("\n".join(log[-30:]) or "(ยังไม่มี log)", language=None)
    st.caption(f"อัปเดตอัตโนมัติทุก 60 วินาที · บัญชี {broker.path} · log {bot_service.LOG}")


st.title("🤖 พอร์ตบอท paper")
page()
