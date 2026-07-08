"""Replay signal ที่ freeze แล้วใน backtrader — event-driven cross-check ของ vectorbt

Convention เดียวกัน: เห็น signal ที่ close ของ bar t → สั่ง order → fill ที่ open ของ t+1
(default ของ backtrader เมื่อไม่เปิด cheat_on_open)
ใช้ order_target_percent 95% กัน order โดน reject จาก slippage/commission
(vectorbt ใช้ 100% — ผลต่างเชิง scale เล็กน้อย ไม่กระทบ Sharpe)
"""

from __future__ import annotations

import logging

import backtrader as bt
import pandas as pd

from cfl.backtest.costs import CostModel

log = logging.getLogger(__name__)


class SignalReplay(bt.Strategy):
    params = dict(signal=None, stake_pct=0.95)

    def __init__(self):
        self.sig: dict = self.p.signal

    def next(self):
        target = self.sig.get(self.data.datetime.date(0))
        if target is None:
            return
        pos = self.getposition().size
        if target > 0 and pos == 0:
            self.order_target_percent(target=self.p.stake_pct)
        elif target <= 0 and pos > 0:
            self.order_target_percent(target=0.0)


def run_replay(signal: pd.Series, ohlcv: pd.DataFrame, costs: CostModel,
               init_cash: float = 100_000) -> pd.Series:
    """คืน daily returns ของ backtrader portfolio ในช่วงของ signal"""
    window = ohlcv.loc[signal.index.min():signal.index.max()]
    df = window[["open", "high", "low", "close", "volume"]].copy()
    df.index = df.index.tz_localize(None)

    cerebro = bt.Cerebro()
    cerebro.adddata(bt.feeds.PandasData(dataname=df))
    cerebro.addstrategy(SignalReplay,
                        signal={ts.date(): float(v) for ts, v in signal.items()})
    cerebro.broker.setcash(init_cash)
    cerebro.broker.setcommission(commission=costs.commission_pct)  # percent-based
    cerebro.broker.set_slippage_perc(perc=costs.slippage_pct)
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="tr",
                        timeframe=bt.TimeFrame.Days)
    strat = cerebro.run()[0]

    tr = strat.analyzers.tr.get_analysis()
    returns = pd.Series(dict(tr))
    returns.index = pd.to_datetime(returns.index, utc=True)
    return returns.sort_index()
