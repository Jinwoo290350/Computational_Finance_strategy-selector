"""MT5Broker — ส่ง order เข้า MetaTrader 5 ผ่านไฟล์ (คุยกับ EA mt5/CFL_Trader.mq5)

ทำไมไฟล์: MT5 บน Mac รันใน Wine → ไลบรารี Python MetaTrader5 (Windows-only) ใช้ไม่ได้ (ดู M7)
หน้าตา interface เหมือน PaperBroker เพื่อให้ Toolbox/บอทใช้ตัวไหนก็ได้

ราวกันตก (ซ้อนกับฝั่ง EA):
- ก่อนส่งทุกคำสั่งเปิดไม้ เช็ก cfl_account.csv ว่า trade_mode = DEMO และ EA ยัง sync อยู่ (ไฟล์สด)
- EA เองก็ปฏิเสธบัญชีที่ไม่ใช่ demo อีกชั้น
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from cfl.agent.paper import Position
from cfl.fx.instruments import Instrument


class BrokerError(Exception):
    pass


class MT5Broker:
    kind = "mt5"

    def __init__(self, files_dir: Path, state_path: Path, max_age_s: float = 30.0,
                 timeout_s: float = 20.0, require_demo: bool = True):
        self.dir = Path(files_dir)
        self.path = Path(state_path)
        self.max_age_s, self.timeout_s, self.require_demo = max_age_s, timeout_s, require_demo
        self.positions: list[Position] = []
        if self.path.exists():
            self.positions = [Position(**p) for p in json.loads(self.path.read_text())["positions"]]
        acc = self._account(check_fresh=False)
        self.start_balance = float(acc["balance"]) if acc else 0.0

    # ------------------------------------------------------------ files จาก EA
    def _read(self, name: str) -> pd.DataFrame | None:
        p = self.dir / name
        if not p.exists():
            return None
        try:
            return pd.read_csv(p, sep=";")
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return None

    def _account(self, check_fresh: bool = True) -> dict | None:
        df = self._read("cfl_account.csv")
        if df is None or df.empty:
            if check_fresh:
                raise BrokerError("ไม่พบ cfl_account.csv — ยังไม่ได้วาง EA CFL_Trader บนกราฟ หรือ Algo Trading ปิดอยู่")
            return None
        acc = df.iloc[0].to_dict()
        if check_fresh:
            age = time.time() - float(acc["gmt_unix"])
            if age > self.max_age_s:
                raise BrokerError(f"EA ไม่ sync มา {age:.0f} วินาที — MT5 ปิดอยู่/EA หยุด/เน็ตหลุด")
        return acc

    def account(self) -> dict:
        return self._account()

    def is_demo(self) -> bool:
        acc = self._account(check_fresh=False)
        return bool(acc) and acc.get("trade_mode") == "DEMO"

    @property
    def balance(self) -> float:
        acc = self._account(check_fresh=False)
        return float(acc["balance"]) if acc else 0.0

    def equity(self) -> float:
        acc = self._account(check_fresh=False)
        return float(acc["equity"]) if acc else 0.0

    def spec(self, inst: Instrument) -> dict:
        df = self._read("cfl_specs.csv")
        if df is None:
            raise BrokerError("ไม่พบ cfl_specs.csv จาก EA")
        r = df[df["symbol"] == inst.symbol]
        if r.empty:
            raise BrokerError(f"โบรกนี้ไม่มี {inst.symbol} (หรือ EA ยังหา symbol ไม่เจอ)")
        return r.iloc[0].to_dict()

    def quote(self, inst: Instrument) -> tuple[float, float]:
        """(mid, spread หน่วยราคา) จาก bid/ask ล่าสุดที่ EA เขียน"""
        self._account()                       # ยืนยันว่าไฟล์สด
        s = self.spec(inst)
        bid, ask = float(s["bid"]), float(s["ask"])
        if bid <= 0 or ask <= 0:
            raise BrokerError(f"{inst.symbol}: ยังไม่มีราคา (ตลาดปิด?)")
        return (bid + ask) / 2, ask - bid

    def risk_per_lot(self, inst: Instrument, entry: float, dist: float) -> float:
        """ขาดทุน (สกุลเงินบัญชี) ต่อ 1 lot ถ้าโดน SL — ใช้ tick value ของโบรกจริง"""
        s = self.spec(inst)
        ts, tv = float(s["tick_size"]), float(s["tick_value"])
        if ts <= 0 or tv <= 0:
            raise BrokerError(f"{inst.symbol}: spec tick ไม่ถูกต้อง")
        return dist / ts * tv

    def normalize_lots(self, inst: Instrument, lots: float) -> float:
        s = self.spec(inst)
        step = float(s["vol_step"]) or 0.01
        lots = int(lots / step + 1e-9) * step                 # ปัดลง
        lots = min(lots, float(s["vol_max"]))
        return round(lots, 2) if lots >= float(s["vol_min"]) else 0.0

    # ------------------------------------------------------------ คำสั่ง
    def _send(self, action: str, symbol: str = "", side: int = 0, lots: float = 0.0,
              sl: float = 0.0, tp: float = 0.0, ticket: int = 0, comment: str = "") -> dict:
        cid = uuid.uuid4().hex[:10]
        comment = "".join(ch for ch in comment if ch.isascii() and ch not in ";\n")[:31]
        line = f"{cid};{action};{symbol};{side};{lots:.2f};{sl:.8f};{tp:.8f};{ticket};{comment}"
        tmp = self.dir / f"cfl_cmd_{cid}.tmp"
        tmp.write_text(line)
        os.replace(tmp, self.dir / f"cfl_cmd_{cid}.cmd")       # atomic — EA ไม่เห็นไฟล์ครึ่งๆ
        res = self.dir / f"cfl_res_{cid}.csv"
        t0 = time.time()
        while time.time() - t0 < self.timeout_s:
            if res.exists():
                df = pd.read_csv(res, sep=";", dtype={"message": str})
                res.unlink(missing_ok=True)
                r = df.iloc[0].to_dict()
                r["message"] = "" if pd.isna(r.get("message")) else r["message"]
                return r
            time.sleep(0.25)
        cmd = self.dir / f"cfl_cmd_{cid}.cmd"
        if cmd.exists():                                       # EA ยังไม่หยิบไป = ยกเลิกได้ปลอดภัย
            cmd.unlink(missing_ok=True)
            raise BrokerError("EA ไม่หยิบคำสั่งภายในเวลา — ยกเลิกคำสั่งแล้ว (เช็กว่า EA รันและ Algo Trading เปิด)")
        raise BrokerError("EA หยิบคำสั่งแล้วแต่ไม่ตอบ — เช็กไม้ใน MT5 ก่อนส่งใหม่ (อาจเปิดไปแล้ว)")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"positions": [asdict(p) for p in self.positions]},
                                  ensure_ascii=False, indent=1))
        tmp.replace(self.path)

    def open_positions(self) -> list[Position]:
        return [p for p in self.positions if p.is_open]

    def get(self, pid: str) -> Position | None:
        return next((p for p in self.positions if p.id == pid), None)

    def closed_since(self, t: pd.Timestamp) -> list[Position]:
        return [p for p in self.positions if not p.is_open and pd.Timestamp(p.close_time) >= t]

    def open(self, inst: Instrument, side: int, lots: float, mid: float, spread_px: float,
             sl: float, tp: float | None, now: pd.Timestamp, reason: str = "",
             strategy: str = "", plan: dict | None = None) -> Position:
        acc = self._account()
        if self.require_demo and acc.get("trade_mode") != "DEMO":
            raise BrokerError(f"บัญชี MT5 ตอนนี้เป็น {acc.get('trade_mode')} — ระบบนี้ส่ง order เข้า demo เท่านั้น")
        if not int(acc.get("algo_allowed", 0)):
            raise BrokerError("MT5 ปิด Algo Trading อยู่ — กดปุ่ม Algo Trading ใน MT5 ก่อน")
        r = self._send("OPEN", inst.symbol, side, lots, sl, tp or 0.0, 0, f"cfl {strategy}")
        if r["status"] != "FILLED":
            raise BrokerError(f"MT5 ปฏิเสธ: {r['status']} {r['message']} (retcode {r['retcode']})")
        entry = float(r["price"])
        p = Position(str(int(r["ticket"])), inst.symbol, side, float(r["volume"]), entry, sl, tp,
                     now.isoformat(), reason, strategy, plan=dict(plan or {}))
        p.plan["risk_usd"] = round(self.risk_per_lot(inst, entry, abs(entry - sl)) * p.lots, 2)
        p.plan["broker"] = f"mt5:{acc.get('server')}"
        self.positions.append(p)
        self.save()
        return p

    def close_market(self, inst: Instrument, p: Position, mid: float, spread_px: float,
                     now: pd.Timestamp, reason: str) -> Position:
        r = self._send("CLOSE", ticket=int(p.id))
        if r["status"] == "NOT_FOUND":
            self.sync()                                        # อาจโดน SL/TP ไปแล้ว
            return p
        if r["status"] != "CLOSED":
            raise BrokerError(f"ปิดไม้ไม่ได้: {r['status']} {r['message']}")
        self.sync()
        if p.is_open:                                          # deal ยังไม่ขึ้นไฟล์ — ใช้ราคาที่ EA ตอบ
            p.exit, p.close_time, p.close_reason = float(r["price"]), now.isoformat(), reason
            self.save()
        return p

    def modify(self, p: Position, sl: float, tp: float | None) -> None:
        r = self._send("MODIFY", ticket=int(p.id), sl=sl, tp=tp or 0.0)
        if r["status"] != "MODIFIED":
            raise BrokerError(f"แก้ SL/TP ไม่ได้: {r['status']} {r['message']}")
        p.sl, p.tp = sl, tp
        self.save()

    # ------------------------------------------------------------ sync สถานะจริงจาก MT5
    def sync(self) -> list[Position]:
        """ไม้ที่หายจาก MT5 = ปิดแล้ว (SL/TP/stop-out/ปิดมือ) → ดึงราคา/กำไรจาก deals; คืนไม้ที่เพิ่งปิด"""
        pos = self._read("cfl_positions.csv")
        deals = self._read("cfl_deals.csv")
        if pos is None:
            return []
        live = {str(int(t)) for t in pos["ticket"]} if len(pos) else set()
        closed = []
        for p in self.open_positions():
            if p.id in live:
                continue
            d = deals[deals["position_id"].astype(str) == p.id] if deals is not None and len(deals) else None
            if d is None or d.empty:
                continue                                       # deal ยังไม่ขึ้น รอรอบหน้า
            last = d.iloc[0]
            p.exit = float(last["price"])
            p.pnl_usd = round(float(d["profit"].sum()), 2)
            p.close_time = pd.Timestamp(int(last["time_gmt_unix"]), unit="s", tz="UTC").isoformat()
            p.close_reason = str(last["reason"])
            closed.append(p)
        # ไม้ของ EA ที่ไม่มีใน state (เช่นลบไฟล์ state) → รับมาดูแลต่อ
        known = {p.id for p in self.positions}
        for r in pos.itertuples() if len(pos) else []:
            tid = str(int(r.ticket))
            if tid not in known:
                self.positions.append(Position(
                    tid, r.symbol, int(r.side), float(r.volume), float(r.price_open), float(r.sl),
                    float(r.tp) or None, pd.Timestamp(int(r.open_gmt_unix), unit="s", tz="UTC").isoformat(),
                    "adopted from MT5", "", plan={"adopted": True}))
        if closed or len(self.positions) != len(known):
            self.save()
        return closed

    def mark(self, inst: Instrument, bars: pd.DataFrame) -> list[Position]:
        return [p for p in self.sync() if p.symbol == inst.symbol]

    def open_profit(self, p: Position) -> float | None:
        pos = self._read("cfl_positions.csv")
        if pos is None or pos.empty:
            return None
        r = pos[pos["ticket"].astype(str) == p.id]
        return None if r.empty else float(r.iloc[0]["profit"] + r.iloc[0]["swap"])
