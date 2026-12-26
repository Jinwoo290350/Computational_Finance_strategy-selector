"""บัญชี paper trading แบบไฟล์ JSON — agent ส่ง order ได้จริงแต่ไม่มีเงินจริงเกี่ยว

- เข้า market ที่ราคาปัจจุบัน: Buy ที่ ask, Sell ที่ bid (mid ± spread/2)
- ทุกครั้งที่ mark(): ไล่ high/low ของแท่ง M15 หลังเวลาเข้า → แตะ SL/TP ก็ปิดให้
  (แตะทั้งคู่ในแท่งเดียว = นับ SL ก่อน, เหมือน engine backtest — conservative)
- PnL คิดเป็น USD ด้วย pip value มาตรฐาน (XAU 100 oz/lot, FX 100k/lot)
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from cfl.fx.advisor import pip_value_usd
from cfl.fx.instruments import Instrument


@dataclass
class Position:
    id: str
    symbol: str
    side: int              # +1 buy / -1 sell
    lots: float
    entry: float
    sl: float
    tp: float | None
    open_time: str         # ISO UTC
    reason: str = ""
    strategy: str = ""
    exit: float | None = None
    close_time: str | None = None
    close_reason: str = ""
    pnl_usd: float = 0.0
    plan: dict = field(default_factory=dict)   # bull/bear/invalidation/critic/verdict ตอนเข้า — ใช้ทบทวนทีหลัง
    reviewed: bool = False

    @property
    def is_open(self) -> bool:
        return self.close_time is None

    def risk_usd(self, inst: Instrument) -> float:
        if self.plan.get("risk_usd") is not None:          # MT5: คิดจาก tick value ของโบรกตอนเปิด
            return float(self.plan["risk_usd"])
        return abs(self.entry - self.sl) / inst.pip * pip_value_usd(inst, self.entry) * self.lots

    def pnl_at(self, inst: Instrument, px: float) -> float:
        return self.side * (px - self.entry) / inst.pip * pip_value_usd(inst, px) * self.lots

    def r_at(self, px: float) -> float:
        d = abs(self.entry - self.sl)
        return self.side * (px - self.entry) / d if d else 0.0


class PaperBroker:
    kind = "paper"

    def __init__(self, path: Path, start_balance: float = 10_000.0):
        self.path = Path(path)
        self.start_balance = start_balance
        if self.path.exists():
            raw = json.loads(self.path.read_text())
            self.balance = raw["balance"]
            self.positions = [Position(**p) for p in raw["positions"]]
        else:
            self.balance = start_balance
            self.positions: list[Position] = []

    # ------------------------------------------------------------ persistence
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"balance": self.balance,
                                   "positions": [asdict(p) for p in self.positions]},
                                  ensure_ascii=False, indent=1))
        tmp.replace(self.path)

    # ------------------------------------------------------------ queries
    def open_positions(self) -> list[Position]:
        return [p for p in self.positions if p.is_open]

    def get(self, pid: str) -> Position | None:
        return next((p for p in self.positions if p.id == pid), None)

    def closed_since(self, t: pd.Timestamp) -> list[Position]:
        return [p for p in self.positions if not p.is_open and pd.Timestamp(p.close_time) >= t]

    # ------------------------------------------------------------ actions
    def open(self, inst: Instrument, side: int, lots: float, mid: float, spread_px: float,
             sl: float, tp: float | None, now: pd.Timestamp, reason: str = "",
             strategy: str = "", plan: dict | None = None) -> Position:
        entry = mid + side * spread_px / 2
        p = Position(uuid.uuid4().hex[:8], inst.symbol, side, round(lots, 2), entry, sl, tp,
                     now.isoformat(), reason, strategy, plan=plan or {})
        self.positions.append(p)
        self.save()
        return p

    def close(self, inst: Instrument, p: Position, px: float, now: pd.Timestamp,
              reason: str) -> Position:
        p.exit, p.close_time, p.close_reason = px, now.isoformat(), reason
        p.pnl_usd = round(p.pnl_at(inst, px), 2)
        self.balance = round(self.balance + p.pnl_usd, 2)
        self.save()
        return p

    def close_market(self, inst: Instrument, p: Position, mid: float, spread_px: float,
                     now: pd.Timestamp, reason: str) -> Position:
        # ปิด buy ที่ bid, ปิด sell ที่ ask
        return self.close(inst, p, mid - p.side * spread_px / 2, now, reason)

    def mark(self, inst: Instrument, bars: pd.DataFrame) -> list[Position]:
        """เช็ก SL/TP ของไม้ที่เปิดอยู่ของ symbol นี้กับแท่งที่เกิดหลังเข้า → คืนไม้ที่เพิ่งปิด"""
        closed = []
        for p in [q for q in self.open_positions() if q.symbol == inst.symbol]:
            t0 = pd.Timestamp(p.open_time)
            # แท่งที่ "เริ่ม" ก่อนเวลาเข้าแต่ยังไม่จบ ไม่รู้ว่า high/low เกิดก่อนหรือหลัง → เริ่มแท่งถัดไป
            after = bars[bars.index >= t0.floor("15min") + pd.Timedelta(minutes=15)]
            for ts, b in after.iterrows():
                if p.side > 0:
                    hit_sl, hit_tp = b["low"] <= p.sl, p.tp is not None and b["high"] >= p.tp
                else:
                    hit_sl, hit_tp = b["high"] >= p.sl, p.tp is not None and b["low"] <= p.tp
                if hit_sl or hit_tp:
                    px = p.sl if hit_sl else p.tp
                    # gap ข้ามระดับ → ได้ราคา open (แย่กว่า)
                    if hit_sl and (b["open"] - p.sl) * p.side < 0:
                        px = b["open"]
                    closed.append(self.close(inst, p, px, ts + pd.Timedelta(minutes=15),
                                             "sl" if hit_sl else "tp"))
                    break
        return closed
