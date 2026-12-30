"""รันบอทกฎ (ไม่ใช้ LLM, ฟรี) บนบัญชีทดลอง

python -m cfl.scripts.bot --check            # เช็กการเชื่อมต่อ MT5/EA/เวลา server แล้วจบ (ไม่ส่ง order)
python -m cfl.scripts.bot                    # รันต่อเนื่อง (broker ตาม config/agent.yaml)
python -m cfl.scripts.bot --broker paper     # รันกับบัญชี paper ในเครื่อง (ไม่ต้องมี MT5)
python -m cfl.scripts.bot --once             # ตัดสินใจหนึ่งรอบแล้วจบ
python -m cfl.scripts.bot_service install    # ให้ macOS รันบอทเองเบื้องหลัง (ไม่ผูกกับ terminal/session)

หยุดเปิดไม้ใหม่ทันที (ยังดูแลไม้เดิม): touch data/agent/STOP   | ปิดบอท: Ctrl-C
"""

from __future__ import annotations

import argparse
import fcntl
import logging
import signal
import sys
import time

import pandas as pd



def expected_offset_h(mode: str, now: pd.Timestamp) -> float:
    if mode == "ny+7":
        return now.tz_convert("America/New_York").utcoffset().total_seconds() / 3600 + 7
    return float(mode)


def check_mt5(tb) -> bool:
    b = tb.broker
    try:
        acc = b.account()
    except Exception as e:  # noqa: BLE001
        print(f"✗ {e}")
        return False
    ok = True
    print(f"MT5: {acc['server']} login {acc['login']} | {acc['trade_mode']} | "
          f"{acc['currency']} balance {acc['balance']:,.2f} equity {acc['equity']:,.2f} | leverage 1:{acc['leverage']}")
    if acc["trade_mode"] != "DEMO":
        print("✗ บัญชีนี้ไม่ใช่ DEMO — บอทนี้ทำงานกับ demo เท่านั้น"); ok = False
    if not int(acc["algo_allowed"]):
        print("✗ Algo Trading ปิดอยู่ — กดปุ่ม Algo Trading ใน MT5 และติ๊ก Allow Algo Trading ใน EA"); ok = False
    now = pd.Timestamp.now(tz="UTC")
    got = float(acc["server_offset_sec"]) / 3600
    want = expected_offset_h(tb.fx.mt5_server_tz, now)
    if abs(got - want) > 0.26:
        print(f"✗ เวลา server = GMT{got:+.1f} แต่ config/fx.yaml mt5_server_tz='{tb.fx.mt5_server_tz}' "
              f"(= GMT{want:+.1f} ตอนนี้) — แก้ mt5_server_tz ก่อน ไม่งั้นเวลาแท่ง/session เพี้ยน")
        ok = False
    else:
        print(f"✓ เวลา server GMT{got:+.1f} ตรงกับ config")
    for sym in tb.fx.instruments:
        inst = tb.fx.instruments[sym]
        try:
            s = b.spec(inst)
            mid, spr = b.quote(inst)
            per_lot = b.risk_per_lot(inst, mid, 100 * inst.pip)
            print(f"  {sym:<7}→ {s['broker_symbol']:<10} spread {spr / inst.pip:5.1f} pips (config {inst.spread_pips})"
                  f" | lot {s['vol_min']}-{s['vol_max']} step {s['vol_step']} | 100 pips/lot = {per_lot:,.2f}"
                  f" {acc['currency']} | role {tb.role(sym)}")
        except Exception as e:  # noqa: BLE001
            print(f"  {sym:<7}✗ {e}")
    bars_ok = False
    for sym in tb.acfg.bot.get("symbols", ["XAUUSD"]):
        from cfl.fx import data
        df = data.load_mt5(tb.fx, tb.fx.instruments[sym])
        if df is None:
            print(f"✗ ไม่มี cfl_{sym}_M15.csv — เปิด Service CFL_Exporter ใน MT5 ด้วย (ให้ราคา M15 สด)")
            ok = False
        else:
            age = now - df.index.max()
            print(f"  {sym} M15 จาก MT5: {len(df):,} แท่ง ล่าสุด {df.index.max():%Y-%m-%d %H:%M} UTC ({age})")
            bars_ok = True
    return ok and bars_ok


def single_instance(path) -> object | None:
    """กันบอทรันซ้อนสองตัว (จะเปิดไม้ซ้ำ) — คืน file handle ที่ต้องถือไว้ตลอด หรือ None ถ้ามีตัวอื่นรันอยู่"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    import os
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def _sigterm(*_):
    raise KeyboardInterrupt          # launchctl stop / kill → ปิดอย่างเรียบร้อย


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--broker", choices=["paper", "mt5"])
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.ERROR)
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)   # Yahoo ล่มเป็นพักๆ — บอทแจ้ง ⚠ เองเมื่อราคาเก่า

    from cfl.agent.bot import BotConfig, RuleBot
    from cfl.agent.tools import AgentConfig, Toolbox

    cfg = AgentConfig.load()
    if a.broker:
        cfg.broker = a.broker

    def auto_approve(card: str, info: dict | None = None) -> bool:
        # บอทกฎ: RiskGuard ตรวจแล้ว; ด่านสุดท้ายคือบัญชีต้องเป็น demo/paper
        if cfg.broker == "mt5" and not tb.broker.is_demo():
            print("✗ ปฏิเสธ: บัญชี MT5 ไม่ใช่ demo")
            return False
        return True

    cfg.critic = {**cfg.critic, "enabled": False}        # บอทกฎไม่เรียก LLM
    tb = Toolbox(cfg, approve=auto_approve)
    bcfg = BotConfig.from_dict(cfg.bot)
    names = bcfg.strategies if isinstance(bcfg.strategies, str) else [
        (x if isinstance(x, str) else x.get("name") or x.get("key")) for x in bcfg.strategies]
    print(f"🤖 บอทกฎ | broker={cfg.broker} | คู่ {bcfg.symbols} | กลยุทธ์ {names} | "
          f"เสี่ยง {bcfg.risk_pct}%/ไม้ | สูงสุด {bcfg.max_trades_per_day} ไม้/วัน | regime filter {bcfg.regime_filter}")

    if cfg.broker == "mt5":
        if not check_mt5(tb):
            print("\nยังไม่พร้อม — แก้ตามรายการ ✗ ข้างบนก่อน")
            sys.exit(1)
    if a.check:
        bot = RuleBot(tb, bcfg)
        for s in bcfg.symbols:
            print(f"  กลยุทธ์ที่จะใช้กับ {s}:", [(k, p, w) for k, p, w in bot.chosen(s)] or "ไม่มี (ไม่มีตัวไหนบวกทั้ง OOS และช่วงล่าสุด)")
        return

    lock = single_instance(tb.acfg.path("data/agent/bot.lock"))
    if lock is None:
        print("มีบอทอีกตัวรันอยู่แล้ว (data/agent/bot.lock) — ไม่เริ่มซ้ำ")
        return
    signal.signal(signal.SIGTERM, _sigterm)
    bot = RuleBot(tb, bcfg)
    for s in bcfg.symbols:
        ch = bot.chosen(s)
        print(f"  {s}: " + (", ".join(f"{k} {p} ({w})" for k, p, w in ch) or "ไม่มีกลยุทธ์ผ่านเกณฑ์เลือก — บอทจะไม่เปิดไม้"))
    print(f"  หยุดเปิดไม้ใหม่: touch {bcfg.stop_file}  | ออก: Ctrl-C\n")
    last_beat = None
    while True:
        now = pd.Timestamp.now(tz="UTC")
        try:
            r = bot.run_once(now)
            if r["processed"]:
                bars = ", ".join(f"{s} {t.tz_convert(tb.fx.display_tz):%H:%M}" for s, t in r.get("bars", {}).items())
                print(f"[{now.tz_convert(tb.fx.display_tz):%a %H:%M}] แท่งใหม่ {bars}"
                      + (" | STOP file อยู่ — ไม่เปิดไม้ใหม่" if r["stopped"] else ""))
                last_beat = now
            elif last_beat is None or now - last_beat > pd.Timedelta(hours=1):
                print(f"[{now.tz_convert(tb.fx.display_tz):%a %H:%M}] รอแท่งใหม่/ตลาดเปิด…")
                last_beat = now
        except KeyboardInterrupt:
            break
        except Exception as e:  # noqa: BLE001 — บอทต้องไม่ตายเพราะรอบเดียวพัง (SL อยู่ที่โบรกแล้ว)
            print(f"⚠ รอบนี้ error: {type(e).__name__}: {e}")
            tb.log("bot", action="error", error=f"{type(e).__name__}: {e}")
        if a.once:
            break
        try:
            time.sleep(bcfg.poll_sec)
        except KeyboardInterrupt:
            break
    print("\nปิดบอทแล้ว — ไม้ที่เปิดอยู่ยังมี SL/TP ที่โบรก")


if __name__ == "__main__":
    main()
