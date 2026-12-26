"""History ยาวจาก Dukascopy datafeed (ฟรี) — แท่ง M1 BID รายวัน → รวมเป็น M15

URL: https://datafeed.dukascopy.com/datafeed/{SYM}/{YYYY}/{MM0}/{DD}/BID_candles_min_1.bi5
  MM0 = เดือนแบบเริ่มที่ 00; ไฟล์ = LZMA ของ record 24 bytes:
  >IIIIIf = วินาทีจากเที่ยงคืน UTC, open, close, low, high (จำนวนเต็ม × point), volume
  point: XAU และคู่ JPY = 1e-3, คู่อื่น = 1e-5

Dukascopy จำกัดความถี่ (ตอบ 429) → โหลดทีละไฟล์ เว้นระยะ + ถอยเวลาเมื่อโดน 429, resume ได้จากไฟล์ _done
ราคาเป็น BID (ต่ำกว่า mid ครึ่ง spread) — ต้นทุนยังคิดจาก spread_pips ใน config เหมือนเดิม
"""

from __future__ import annotations

import logging
import lzma
import struct
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from cfl.data import store

log = logging.getLogger(__name__)
URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m:02d}/{d:02d}/BID_candles_min_1.bi5"
REC = struct.Struct(">5if")
UA = "Mozilla/5.0 (research data download; low rate)"


def point(symbol: str) -> float:
    return 1e-3 if symbol.startswith("XAU") or "JPY" in symbol else 1e-5


def decode(raw: bytes, day: date, symbol: str) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame()
    data = lzma.decompress(raw)
    n = len(data) // REC.size
    if n == 0:
        return pd.DataFrame()
    a = np.frombuffer(data[: n * REC.size], dtype=np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"),
                                                            ("l", ">i4"), ("h", ">i4"), ("v", ">f4")]))
    pt = point(symbol)
    idx = pd.Timestamp(day, tz="UTC") + pd.to_timedelta(a["t"].astype(np.int64), unit="s")
    df = pd.DataFrame({"open": a["o"] * pt, "high": a["h"] * pt, "low": a["l"] * pt,
                       "close": a["c"] * pt, "volume": a["v"].astype(float)}, index=idx)
    # Dukascopy ใส่แท่ง flat (volume 0) ช่วงตลาดปิด — ตัดทิ้ง
    return df[df["volume"] > 0]


def to_m15(m1: pd.DataFrame) -> pd.DataFrame:
    if m1.empty:
        return m1
    out = m1.resample("15min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return out.dropna(subset=["open"])


class DayFailed(Exception):
    pass


class Downloader:
    def __init__(self, out_dir: Path, interval_s: float = 2.5, max_backoff_s: float = 900.0,
                 opener=None, sleep=time.sleep):
        self.dir = Path(out_dir)
        self.interval, self.max_backoff = interval_s, max_backoff_s
        self.open = opener or (lambda url: urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60).read())
        self.sleep = sleep
        self._last = 0.0

    def done_path(self, symbol: str) -> Path:
        return self.dir / f"_done_{symbol}.txt"

    def done(self, symbol: str) -> set[str]:
        p = self.done_path(symbol)
        return set(p.read_text().split()) if p.exists() else set()

    def fetch(self, symbol: str, day: date, max_server_errors: int = 3) -> bytes | None:
        """None = ไม่มีไฟล์ (วันหยุด)
        429 / เน็ตหลุด = โดนจำกัดความถี่ → รอนานขึ้นเรื่อยๆ แล้วลองใหม่ (ไม่ข้าม)
        5xx ซ้ำของวันเดียว = ไฟล์วันนั้นมีปัญหาฝั่งเซิร์ฟเวอร์ → DayFailed (ข้ามไปก่อน รอบหน้าลองใหม่)"""
        url = URL.format(sym=symbol, y=day.year, m=day.month - 1, d=day.day)
        backoff = 30.0
        server_errors = 0
        while True:
            wait = self.interval - (time.time() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.time()
            try:
                return self.open(url)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if e.code not in (429, 500, 502, 503, 504):
                    raise
                if e.code != 429:
                    server_errors += 1
                    if server_errors >= max_server_errors:
                        raise DayFailed(f"{symbol} {day}: HTTP {e.code} ซ้ำ {server_errors} ครั้ง") from None
                    backoff = min(backoff, 30.0)
                log.warning("%s %s: HTTP %s — รอ %.0f วิ", symbol, day, e.code, backoff)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                log.warning("%s %s: %s — รอ %.0f วิ", symbol, day, e, backoff)
            self.sleep(backoff)
            backoff = min(backoff * 2, self.max_backoff)

    def run(self, symbol: str, start: date, end: date, flush_days: int = 30) -> int:
        """โหลดย้อนจาก end → start (ข้อมูลล่าสุดก่อน = เทียบกับ Massive ได้เร็ว); คืนจำนวนวันที่โหลดใหม่"""
        self.dir.mkdir(parents=True, exist_ok=True)
        done = self.done(symbol)
        buf, buf_days, new = [], [], 0
        day = end
        while day >= start:
            key = day.isoformat()
            if key not in done and day.weekday() != 5:            # เสาร์ไม่มีข้อมูล FX
                try:
                    raw = self.fetch(symbol, day)
                except DayFailed as e:
                    log.warning("ข้าม %s — รอบหน้าจะลองใหม่", e)
                    day -= timedelta(days=1)
                    continue
                m15 = to_m15(decode(raw or b"", day, symbol))
                if len(m15):
                    buf.append(m15)
                buf_days.append(key)
                new += 1
                if len(buf_days) >= flush_days:
                    self._flush(symbol, buf, buf_days)
                    buf, buf_days = [], []
                    log.info("%s ถึง %s (ใหม่ %d วัน)", symbol, day, new)
            day -= timedelta(days=1)
        self._flush(symbol, buf, buf_days)
        return new

    def _flush(self, symbol: str, buf: list, days: list[str]) -> None:
        if buf:
            store.upsert(self.dir, symbol, "15m", pd.concat(buf), what_to_show="dukascopy_bid")
        if days:                                                   # บันทึก done หลังเขียนข้อมูลแล้วเท่านั้น
            with self.done_path(symbol).open("a") as f:
                f.write("\n".join(days) + "\n")


def load(data_dir: Path, symbol: str) -> pd.DataFrame | None:
    return store.load(Path(data_dir), symbol, "15m")
