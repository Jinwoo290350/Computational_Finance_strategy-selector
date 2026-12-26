"""FX & ทองคำ ระยะสั้น — เวลา/session, ความผันผวนตามชั่วโมง, เล่นไม่เล่น, กลยุทธ์ไหนดีตอนนี้

streamlit run app.py → เมนูซ้าย "FX Gold"
อ่านอย่างเดียว ไม่ส่ง order
"""

from __future__ import annotations

import json
from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cfl.fx import advisor, data, instruments, news, research, sessions, volatility
from cfl.fx.strategies import STRATEGIES

st.set_page_config(page_title="FX & Gold", page_icon="🥇", layout="wide")

cfg = instruments.load()
TZ = cfg.display_tz
STATUS = {advisor.GO: ("#0ca30c", "🟢"), advisor.CAUTION: ("#fab219", "🟡"), advisor.NO: ("#d03b3b", "🔴")}
STRAT_COLORS = dict(zip(STRATEGIES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
MUTED, GRID = "#898781", "#e1e0d9"
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def base_layout(fig: go.Figure, h: int = 320) -> go.Figure:
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", hovermode="closest",
                      legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, color=MUTED)
    return fig


# ------------------------------------------------------------------ loaders
@st.cache_data(ttl=90, show_spinner="โหลดราคาล่าสุด...")
def load_live(symbol: str):
    b = data.load_bars(cfg, cfg.instruments[symbol], live=True)
    return None if b is None else (b.df, b.source, b.live_offset, b.note)


@st.cache_data(ttl=3600)
def load_hist(symbol: str):
    return data.load_massive(cfg, symbol)


@st.cache_data(ttl=600)
def load_research():
    return research.load(cfg)


@st.cache_data(ttl=1800)
def load_news():
    return news.load(cfg.data_dir / "news_thisweek.json")


def bars_for(symbol: str) -> data.Bars | None:
    x = load_live(symbol)
    return None if x is None else data.Bars(*x)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("ตั้งค่า")
    balance = st.number_input("ทุน (USD)", 100.0, 1e7, 1000.0, step=100.0)
    risk = st.slider("เสี่ยงต่อไม้ (%)", 0.1, 2.0, float(cfg.research.get("risk_per_trade_pct", 0.5)), 0.1)
    if st.button("🔄 รีเฟรชราคา"):
        load_live.clear()
    q = data.load_mt5_quotes(cfg)
    if q:
        age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(next(iter(q.values())).ts_utc)).total_seconds()
        st.success(f"MT5 bridge ต่ออยู่ (อัปเดต {age:.0f} วิที่แล้ว)" if age < 120
                   else f"MT5 bridge หยุด — ไฟล์ล่าสุด {age / 60:.0f} นาทีที่แล้ว")
    else:
        st.info("ยังไม่ได้ต่อ MT5 — ดูวิธีในแท็บ 'วิธีเล่น'")

lb, oos = load_research()
nw = load_news()
quotes = data.load_mt5_quotes(cfg)

# ------------------------------------------------------------------ header: เวลา
now = pd.Timestamp.now(tz="UTC")
loc = now.tz_convert(TZ)
ph, desc = sessions.phase(now)
st.title("🥇 FX & ทองคำ — ระยะสั้น")

act = {s.key for s in sessions.active_sessions(now)}
clock = [("เวลาไทย", loc, f"{loc:%a %d %b}", None)] + [
    (f"{s.label} · {s.city}", now.tz_convert(s.tz), "เปิด" if s.key in act else "ปิด", s.key in act)
    for s in sessions.SESSIONS]
for c, (lbl, t, sub, is_open) in zip(st.columns(5), clock):
    dot = "" if is_open is None else ("🟢 " if is_open else "⚪ ")
    c.markdown(f"<div style='color:{MUTED};font-size:.85em'>{lbl}</div>"
               f"<div style='font-size:2em;font-weight:600;line-height:1.1'>{t:%H:%M}</div>"
               f"<div style='font-size:.85em'>{dot}{sub}</div>", unsafe_allow_html=True)
st.markdown(f"#### 📍 ตอนนี้: **{ph}** — {desc}")

# session timeline (เวลาไทย) วันนี้ + now line
fig = go.Figure()
for i, (s, o, c) in enumerate(sessions.day_windows(loc.date(), TZ)):
    fig.add_trace(go.Bar(
        x=[(c - o).total_seconds() / 3600], y=[s.label], base=[o.hour + o.minute / 60],
        orientation="h", marker=dict(color=s.color),
        text=f"{s.label} {o:%H:%M}–{c:%H:%M}", textposition="inside", insidetextanchor="middle",
        textfont=dict(color="white", size=13), showlegend=False,
        hovertemplate=f"<b>{s.label}</b><br>{o:%H:%M}–{c:%H:%M} เวลาไทย<br>{s.note}<extra></extra>"))
nowh = loc.hour + loc.minute / 60
fig.add_vline(x=nowh, line=dict(color="#d03b3b", width=2, dash="dot"),
              annotation_text=f"ตอนนี้ {loc:%H:%M}", annotation_position="top")
fig.update_xaxes(range=[0, 24], dtick=2, title="เวลาไทย (ชั่วโมง)")
fig.update_yaxes(categoryorder="array", categoryarray=[s.label for s in sessions.SESSIONS][::-1])
st.plotly_chart(base_layout(fig, 230).update_layout(barmode="overlay", bargap=0.25), use_container_width=True)

ev = sessions.upcoming(now, TZ, hours=12)
if ev:
    st.caption("ถัดไป: " + "  ·  ".join(f"**{t:%H:%M}** {lbl}" for t, lbl in ev[:6]))

tab_now, tab_vol, tab_lb, tab_news, tab_how = st.tabs(
    ["🚦 เล่นไม่เล่น", "🌡️ ผันผวนตามเวลา", "🏆 กลยุทธ์ไหนดีตอนนี้", "📰 ข่าว", "📘 วิธีเล่น"])

# ------------------------------------------------------------------ เล่นไม่เล่น
with tab_now:
    if lb is None:
        st.warning("ยังไม่มีผล research — รัน `python -m cfl.scripts.fx_research`")
    for sym, inst in cfg.instruments.items():
        bars = bars_for(sym)
        if bars is None:
            st.error(f"{sym}: ไม่มีข้อมูล — รัน `python -m cfl.scripts.fx_download`")
            continue
        v = advisor.assess(cfg, inst, bars, lb, nw, now, quotes.get(sym))
        color, icon = STATUS[v.level]
        d = inst.digits()
        with st.container(border=True):
            h1, h2, h3, h4 = st.columns([2.2, 1.2, 1.2, 1.2])
            h1.markdown(f"### {icon} {sym} · {inst.name}\n"
                        f"<span style='color:{color};font-weight:700;font-size:1.3em'>{v.label}</span>"
                        f" &nbsp; <span style='color:{MUTED}'>ราคา {v.price:.{d}f} · {v.source}</span>",
                        unsafe_allow_html=True)
            vol = v.vol
            h2.metric("ชม.นี้ปกติวิ่ง", f"{vol.get('expected_hour_pips', float('nan')):.0f} pips",
                      f"{vol.get('range_to_spread', float('nan')):.0f}× spread", delta_color="off", delta_arrow="off")
            h3.metric("ATR H1", f"{vol['atr_h1_pips']:.0f} pips", f"percentile {vol['atr_pct']:.0f}",
                      delta_color="off", delta_arrow="off")
            h4.metric("วันนี้วิ่งแล้ว", f"{vol['today_range_pips']:.0f} pips",
                      f"{vol['adr_used'] * 100:.0f}% ของ ADR {vol['adr20_pips']:.0f}", delta_color="off", delta_arrow="off")
            left, right = st.columns([1, 1.3])
            with left:
                for lvl, txt in v.reasons:
                    st.markdown(f"{STATUS[lvl][1]} {txt}")
            with right:
                rows = []
                for s in v.strategies:
                    stt = s.state
                    if stt:
                        side = "BUY" if stt["side"] > 0 else "SELL"
                        lot = advisor.lot_for_risk(inst, v.price, stt["sl_dist"], balance, risk)
                        what = ("ถืออยู่" if stt["status"] == "open" else "เข้าใหม่") + f" {side}"
                        lv = f"{stt['entry']:.{d}f} / SL {stt['sl']:.{d}f} / TP {stt['tp']:.{d}f}"
                    else:
                        what, lv, lot = "รอ setup", "", None
                    rows.append({"กลยุทธ์": s.label, "OOS R/ไม้": s.oos["exp_r"],
                                 "ล่าสุด R/ไม้": s.recent["exp_r"], "ตอนนี้": what,
                                 "เข้า / SL / TP": lv, "lot": lot,
                                 "session ที่ดี": sessions.BY_KEY[s.best_session].label
                                 if s.best_session in sessions.BY_KEY else "-"})
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                                 column_config={"OOS R/ไม้": st.column_config.NumberColumn(format="%+.2f"),
                                                "ล่าสุด R/ไม้": st.column_config.NumberColumn(format="%+.2f"),
                                                "lot": st.column_config.NumberColumn(format="%.2f")})
                    st.caption(f"lot คิดจากทุน ${balance:,.0f} เสี่ยง {risk}% ต่อไม้ · {v.note}")
    st.caption("⚠️ ผลจากกฎของระบบ + backtest — ไม่ใช่คำแนะนำการลงทุน; ทดสอบบนบัญชี demo ก่อนเสมอ")

# ------------------------------------------------------------------ ผันผวนตามเวลา
with tab_vol:
    sym = st.selectbox("คู่เงิน", list(cfg.instruments), key="vol_sym")
    inst = cfg.instruments[sym]
    hist = load_hist(sym)
    if hist is None:
        st.warning("ยังไม่มีข้อมูล")
    else:
        prof = volatility.profile(hist, inst, TZ)
        wd = loc.weekday()
        days = [0, 1, 2, 3, 4]
        z = prof.loc[days]
        heat = go.Figure(go.Heatmap(
            z=z.values, x=[f"{h:02d}" for h in range(24)], y=[volatility.WEEKDAYS_TH[d] for d in days],
            colorscale=[[i / (len(SEQ_BLUE) - 1), c] for i, c in enumerate(SEQ_BLUE)],
            xgap=2, ygap=2, colorbar=dict(title="pips"),
            hovertemplate="%{y} %{x}:00 น.<br>median range %{z:.0f} pips<extra></extra>"))
        if wd in days:
            heat.add_shape(type="rect", x0=loc.hour - 0.5, x1=loc.hour + 0.5, y0=days.index(wd) - 0.5,
                           y1=days.index(wd) + 0.5, line=dict(color="#d03b3b", width=3))
        heat.update_xaxes(title="ชั่วโมง (เวลาไทย)", type="category")
        heat.update_yaxes(autorange="reversed")
        st.markdown(f"**{sym}: ปกติแต่ละชั่วโมงวิ่งกี่ pips** (median 1 ปี, กรอบแดง = ตอนนี้)")
        st.plotly_chart(base_layout(heat, 300), use_container_width=True)

        hr = prof.loc[days].median()
        line = go.Figure()
        line.add_trace(go.Scatter(x=list(range(24)), y=hr.values, mode="lines+markers",
                                  line=dict(color="#2a78d6", width=2), marker=dict(size=8),
                                  name="median range",
                                  hovertemplate="%{x}:00 น. → %{y:.0f} pips<extra></extra>"))
        line.add_hline(y=inst.spread_pips * cfg.advisor.get("min_range_to_spread", 4), line_dash="dash",
                       line_color=MUTED, annotation_text="ขั้นต่ำที่คุ้ม spread")
        line.add_vline(x=loc.hour, line=dict(color="#d03b3b", width=2, dash="dot"), annotation_text="ตอนนี้")
        line.update_xaxes(title="ชั่วโมง (เวลาไทย)", dtick=1)
        line.update_yaxes(title="pips/ชม.")
        st.plotly_chart(base_layout(line, 260), use_container_width=True)
        best = hr.sort_values(ascending=False).head(4).index
        st.markdown("ชั่วโมงที่วิ่งแรงสุด (ไทย): " + ", ".join(f"**{h:02d}:00**" for h in sorted(best)))
        with st.expander("ตารางตัวเลข"):
            st.dataframe(z.rename(index=dict(enumerate(volatility.WEEKDAYS_TH))).round(0))

# ------------------------------------------------------------------ leaderboard
with tab_lb:
    if lb is None:
        st.warning("รัน `python -m cfl.scripts.fx_research` ก่อน")
    else:
        sym = st.selectbox("คู่เงิน", list(cfg.instruments), key="lb_sym")
        t = lb[lb["symbol"] == sym].copy()
        t["กลยุทธ์"] = t["strategy"].map(lambda k: STRATEGIES[k].label)
        t["session ที่ดี"] = t["best_session"].map(lambda k: sessions.BY_KEY[k].label if k in sessions.BY_KEY else "-")
        show = t[["กลยุทธ์", "oos_n", "oos_win_rate", "oos_pf", "oos_exp_r", "oos_total_r", "oos_t_stat",
                  "oos_max_dd_r", "recent_n", "recent_exp_r", "recent_total_r", "session ที่ดี", "edge_ok",
                  "live_params"]]
        st.dataframe(show, hide_index=True, use_container_width=True, column_config={
            "oos_n": "ไม้ OOS", "oos_win_rate": st.column_config.NumberColumn("win%", format="percent"),
            "oos_pf": st.column_config.NumberColumn("PF", format="%.2f"),
            "oos_exp_r": st.column_config.NumberColumn("R/ไม้", format="%+.3f"),
            "oos_total_r": st.column_config.NumberColumn("รวม R", format="%+.1f"),
            "oos_t_stat": st.column_config.NumberColumn("t-stat", format="%.2f"),
            "oos_max_dd_r": st.column_config.NumberColumn("MaxDD R", format="%.1f"),
            "recent_n": "ไม้ล่าสุด", "recent_exp_r": st.column_config.NumberColumn("ล่าสุด R/ไม้", format="%+.3f"),
            "recent_total_r": st.column_config.NumberColumn("ล่าสุด รวม R", format="%+.1f"),
            "edge_ok": st.column_config.CheckboxColumn("ผ่านเกณฑ์สถิติ"),
            "live_params": "param ที่ใช้ตอนนี้"})
        st.caption(f"OOS = walk-forward train {cfg.research['train_months']} เดือน → test "
                   f"{cfg.research['test_months']} เดือน, หัก spread {cfg.instruments[sym].spread_pips} pips/ไม้ · "
                   f"'ล่าสุด' = {cfg.research['recent_days']} วันท้าย · ผ่านเกณฑ์ = t > {lb['t_null_max'].iloc[0]:.2f} "
                   "(t สูงสุดที่คาดจากการลองหลายตัวแบบไม่มี edge), ≥50 ไม้, PF > 1.05")
        if oos is not None and len(oos):
            o = oos[oos["symbol"] == sym].sort_values("exit_time")
            eq = go.Figure()
            for key in STRATEGIES:
                s = o[o["strategy"] == key]
                if s.empty:
                    continue
                y = s["r"].cumsum()
                eq.add_trace(go.Scatter(x=s["exit_time"].dt.tz_convert(TZ), y=y, mode="lines",
                                        name=STRATEGIES[key].label, line=dict(color=STRAT_COLORS[key], width=2),
                                        hovertemplate="%{x|%d %b %y}<br>%{y:+.1f}R<extra>" + STRATEGIES[key].label + "</extra>"))
                eq.add_annotation(x=s["exit_time"].iloc[-1].tz_convert(TZ), y=y.iloc[-1],
                                  text=f"{STRATEGIES[key].label.split()[0]} {y.iloc[-1]:+.0f}R",
                                  showarrow=False, xanchor="left", font=dict(color=MUTED, size=11))
            eq.add_hline(y=0, line_color="#c3c2b7")
            eq.update_yaxes(title="กำไรสะสม (R)")
            eq.update_layout(hovermode="x unified")
            st.markdown("**กำไรสะสม OOS (หน่วย R — 1R = เงินที่เสี่ยงต่อไม้)**")
            st.plotly_chart(base_layout(eq, 380), use_container_width=True)

            bs = []
            for r in t.itertuples():
                for k, (m, n) in json.loads(r.by_session or "{}").items():
                    bs.append({"strategy": r.strategy, "session": k, "R/ไม้": m, "n": n})
            if bs:
                bs = pd.DataFrame(bs)
                bar = go.Figure()
                for k in STRATEGIES:
                    s = bs[bs["strategy"] == k]
                    if s.empty:
                        continue
                    bar.add_trace(go.Bar(x=[sessions.BY_KEY[x].label if x in sessions.BY_KEY else "นอก session"
                                            for x in s["session"]], y=s["R/ไม้"], name=STRATEGIES[k].label,
                                         marker=dict(color=STRAT_COLORS[k]),
                                         customdata=s["n"],
                                         hovertemplate="%{x}: %{y:+.3f}R/ไม้ (n=%{customdata})<extra></extra>"))
                bar.add_hline(y=0, line_color="#c3c2b7")
                bar.update_yaxes(title="R/ไม้ เฉลี่ย")
                st.markdown("**ผลแยกตาม session ที่เข้าไม้** — ใช้ดูว่าแต่ละกลยุทธ์ควรเล่นช่วงไหน")
                st.plotly_chart(base_layout(bar, 320).update_layout(barmode="group"), use_container_width=True)

# ------------------------------------------------------------------ ข่าว
with tab_news:
    if nw.empty:
        st.warning("ดึงปฏิทินข่าวไม่ได้")
    else:
        imp = st.multiselect("ระดับข่าว", ["High", "Medium", "Low", "Holiday"], ["High", "Medium"])
        ccy = sorted({c for i in cfg.instruments.values() for c in i.currencies})
        n = nw[nw["impact"].isin(imp) & nw["currency"].isin(ccy)].copy()
        n["เวลาไทย"] = n["time"].dt.tz_convert(TZ).dt.strftime("%a %d %b %H:%M")
        n["ผ่านไปแล้ว"] = n["time"] < now
        st.dataframe(n[["เวลาไทย", "currency", "impact", "title", "forecast", "previous", "ผ่านไปแล้ว"]],
                     hide_index=True, use_container_width=True)
        st.caption(f"ระบบห้ามเข้า {cfg.advisor['news_block_before_min']} นาทีก่อน – "
                   f"{cfg.advisor['news_block_after_min']} นาทีหลังข่าว High ของสกุลในคู่นั้น · ที่มา: ForexFactory")

# ------------------------------------------------------------------ วิธีเล่น
with tab_how:
    st.markdown("""
### ขั้นตอนใช้งานทุกวัน
1. **ดูแท็บ 🚦** — คู่ไหน 🔴 ข้ามไปเลย, 🟡 ถ้าจะเล่นให้ลด lot ครึ่งหนึ่ง, 🟢 เล่นตามกลยุทธ์แถวบนสุดของคู่นั้น
2. **เข้าเฉพาะเมื่อกลยุทธ์มี setup** ("เข้าใหม่ BUY/SELL") — ใช้ราคา SL/TP และ lot ตามตาราง ใส่ SL ทุกไม้
3. **ไม่มี setup = ไม่เทรด** แม้จะ 🟢 ก็ตาม (🟢 แปลว่าสภาพตลาดเหมาะ ไม่ได้แปลว่าต้องเข้า)
4. **เลี่ยงข่าว** — ระบบล็อกให้เองช่วง ±ข่าวแรง แต่ NFP/CPI/FOMC ควรปิดไม้ก่อน
5. **จำกัดความเสียหายรายวัน** — เสีย 3R ในวันเดียว = หยุดวันนั้น

### กลยุทธ์ทั้ง 6 (ทดสอบแบบ walk-forward หัก spread แล้ว)
""")
    for k, s in STRATEGIES.items():
        st.markdown(f"- **{s.label}** ({s.style}, ช่วงที่ออกแบบไว้: {s.sessions_hint}) — {s.how_to}")
    st.markdown("""
### ต่อ MetaTrader 5 (ราคาโบรกจริง + spread จริง, สดทุก 5 วิ)
1. เปิด MetaTrader 5 แล้ว login บัญชี (แนะนำ **demo** ก่อน)
2. Navigator (Ctrl+N) → **Services** → คลิกขวา **CFL_Exporter** → *Add service* → *Start*
   (ติดตั้ง+compile ให้แล้วที่ `MQL5/Services/CFL_Exporter.ex5`; ซอร์สอยู่ที่ `mt5/CFL_Exporter.mq5`)
3. ถ้าแท็บ Journal ขึ้น "CopyRates failed" → เปิดกราฟคู่นั้น M15 ครั้งเดียวให้ MT5 โหลด history
4. Sidebar หน้านี้จะขึ้น "MT5 bridge ต่ออยู่" → ราคา/SL/TP/spread ในแท็บ 🚦 จะเป็นของโบรกคุณ

### อัปเดตข้อมูล + research (สัปดาห์ละครั้งพอ)
```
python -m cfl.scripts.fx_download --update
python -m cfl.scripts.fx_research
```
ดูใน terminal เร็วๆ: `python -m cfl.scripts.fx_now --balance 1000`
""")
