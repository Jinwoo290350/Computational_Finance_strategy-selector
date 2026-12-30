"""Kill tests ของทุกกลยุทธ์ที่บอทเทรด (กฎใน config + คลัง + กลยุทธ์ในเครื่อง) + correlation รายวันระหว่างกัน

python -m cfl.scripts.kill_tests                 # XAUUSD (bot.symbols)
python -m cfl.scripts.kill_tests --since 2025-01-01   # ดูเฉพาะไม้ตั้งแต่วันที่นี้ (เช่นช่วง OOS ของไอเดีย)
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from cfl.agent.bot import BotConfig, RuleBot
from cfl.agent.tools import AgentConfig, Toolbox
from cfl.fx import engine, robustness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol")
    ap.add_argument("--since", help="นับเฉพาะไม้ที่เข้าตั้งแต่วันที่นี้ (YYYY-MM-DD)")
    a = ap.parse_args()
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    acfg = AgentConfig.load()
    acfg.critic = {**acfg.critic, "enabled": False}
    tb = Toolbox(acfg, approve=lambda *_a, **_k: False)
    bot = RuleBot(tb, BotConfig.from_dict(acfg.bot), say=lambda *_: None)
    sym = (a.symbol or bot.cfg.symbols[0]).upper()
    inst = tb.m.inst(sym)
    df = tb.m.hist(inst)
    since = pd.Timestamp(a.since, tz="UTC") if a.since else None
    if since is not None:
        df_k = df[df.index >= since - pd.Timedelta(days=10)]      # เผื่อ warm-up ของ indicator
    print(f"{sym}: {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}, spread {inst.spread:g}"
          + (f" | นับไม้ตั้งแต่ {a.since}" if since is not None else ""))
    trades = {}
    for key, params, _ in bot.chosen(sym):
        st = bot.strategy(key)
        d = df if since is None else df_k
        setup = st.setup(d, **params)
        kt = robustness.kill_tests(d, setup, inst.spread, since=since)
        tr, _ = engine.run(d, setup, inst.spread)
        trades[key] = tr if since is None else tr[pd.to_datetime(tr["entry_time"], utc=True) >= since]
        tag = "รอด" if kt["survives"] else "ตาย"
        print(f"\n■ {key} ({st.label}) — n={kt['n']} avg {kt.get('avg_r_capped', float('nan')):+.3f}R "
              f"t_day {kt.get('t_day', float('nan')):.2f} | kill tests {kt['passed']}/{kt['total']} {tag}")
        for t in kt["tests"]:
            print(f"   {'✓' if t['ok'] else '✗'} {t['test']:<17} {t['value']!s:>8}  ต้อง {t['need']:<18} {t.get('note', '')}")
        if kt.get("note"):
            print("  ", kt["note"])
    keys = list(trades)
    if len(keys) > 1:
        print("\ncorrelation ผลรายวัน (> 0.4 = ซ้ำกัน ไม่ได้กระจายความเสี่ยง)")
        for i, x in enumerate(keys):
            for y in keys[i + 1:]:
                print(f"   {x} × {y}: {robustness.daily_corr(trades[x], trades[y]):+.2f}")
        allr = pd.concat([robustness.daily_r(t) for t in trades.values()], axis=1).fillna(0).sum(axis=1)
        allr = allr[allr != 0]
        if len(allr) > 1:
            t = allr.mean() / allr.std(ddof=1) * len(allr) ** 0.5
            print(f"\nรวมทุกตัว: {len(allr)} วัน {allr.sum():+.1f}R t_day {t:.2f}")


if __name__ == "__main__":
    main()
