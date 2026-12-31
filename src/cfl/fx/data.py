"""ข้อมูล M15 ของ FX/ทอง — 3 แหล่ง แยกบทบาทชัดเจน

- massive : spot ย้อนหลังหลายปี (free tier ถึงแค่สิ้นวันก่อนหน้า) → ใช้ research/backtest
- mt5     : จาก service CFL_Exporter ใน MetaTrader 5 (CSV) → ราคาโบรกจริง + spread จริง, สด
- yahoo   : fallback ราคาสดเมื่อ MT5 ไม่เปิด (ทองใช้ GC=F futures → ปรับ basis เข้าระดับ spot)

ทุก DataFrame: index = UTC tz-aware, columns open/high/low/close (+ spread_pips ถ้ามาจาก MT5)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from cfl.data import store
from cfl.fx.instruments import FxConfig, Instrument

log = logging.getLogger(__name__)

FREE_TIER_SLEEP = 13.0   # Massive free: 5 calls/นาที
CHUNK_DAYS = 30          # limit 50k ของ Massive นับเป็น "นาที" ของ base data (~34 วัน) — เกินแล้ว paginate ทันทีโดน 429
NY = ZoneInfo("America/New_York")
OHLC = ["open", "high", "low", "close"]


# ---------------------------------------------------------------- massive (history)
def massive_path_dir(cfg: FxConfig):
    return cfg.data_dir / "massive"


def download_massive(cfg: FxConfig, inst: Instrument, years: int | None = None,
                     update: bool = False) -> pd.DataFrame:
    from dotenv import load_dotenv

    from cfl.config import PROJECT_ROOT
    from cfl.data.massive_source import make_client

    load_dotenv(PROJECT_ROOT / ".env")
    client = make_client()
    end = date.today()
    start = end - timedelta(days=int((years or cfg.history_years) * 365.25))
    if update:
        old = load_massive(cfg, inst.symbol)
        if old is not None and len(old):
            start = old.index.max().date() - timedelta(days=2)

    cur, first, out = start, True, pd.DataFrame()
    while cur <= end:
        stop = min(cur + timedelta(days=CHUNK_DAYS), end)
        if not first:
            time.sleep(FREE_TIER_SLEEP)
        first = False
        try:
            aggs = list(client.list_aggs(ticker=inst.massive, multiplier=15, timespan="minute",
                                         from_=cur.isoformat(), to=stop.isoformat(),
                                         adjusted=True, limit=50000))
        except Exception as e:  # noqa: BLE001
            if "NOT_AUTHORIZED" not in str(e):
                raise
            log.warning("%s %s→%s: เกินช่วงที่ plan ให้ — ข้าม", inst.symbol, cur, stop)
            aggs = []
        log.info("%s %s→%s: %d bars", inst.symbol, cur, stop, len(aggs))
        if aggs:
            df = pd.DataFrame(
                {"open": [a.open for a in aggs], "high": [a.high for a in aggs],
                 "low": [a.low for a in aggs], "close": [a.close for a in aggs],
                 "ticks": [a.transactions or a.volume or 0 for a in aggs]},
                index=pd.to_datetime([a.timestamp for a in aggs], unit="ms", utc=True))
            # บันทึกทุก chunk — ถ้าหลุดกลางทาง รันซ้ำด้วย --update ได้
            out = store.upsert(massive_path_dir(cfg), inst.symbol, "15m", clean(df),
                               what_to_show="massive_mid")
        cur = stop + timedelta(days=1)
    return out


def load_massive(cfg: FxConfig, symbol: str) -> pd.DataFrame | None:
    return store.load(massive_path_dir(cfg), symbol, "15m")


def history_source(cfg: FxConfig) -> str:
    return str(cfg.research.get("source", "massive"))


def load_history(cfg: FxConfig, symbol: str, source: str | None = None) -> pd.DataFrame | None:
    """history สำหรับ research/backtest ตามแหล่งที่เลือก (config research.source)"""
    src = source or history_source(cfg)
    if src == "mt5":                       # history ยาวจาก CFL_Exporter (InpHistoryBars) ราคาโบรกจริง + spread รายแท่ง
        df = load_mt5(cfg, cfg.instruments[symbol], suffix="_hist")
        return None if df is None else df[OHLC]
    if src == "dukascopy":
        df = store.load(cfg.data_dir / "dukascopy", symbol, "15m")
        return None if df is None else clean(df[OHLC])
    return load_massive(cfg, symbol)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """ตัด bar วันเสาร์/อาทิตย์ที่หลุดมา (FX ปิด ศ. 17:00 NY → เปิด อา. 17:00 NY) + dedupe"""
    df = df[~df.index.duplicated(keep="last")].sort_index()
    ny = df.index.tz_convert(NY)
    wd, hr = ny.weekday, ny.hour
    closed = (wd == 5) | ((wd == 4) & (hr >= 17)) | ((wd == 6) & (hr < 17))
    df = df[~closed]
    return df[(df["high"] >= df["low"]) & (df[OHLC] > 0).all(axis=1)]


# ---------------------------------------------------------------- MT5 bridge (CSV)
def server_offset_hours(ts_utc: pd.DatetimeIndex, mode: str) -> pd.Series:
    """ชั่วโมงที่ server เวลาเร็วกว่า UTC ณ แต่ละ timestamp"""
    if mode == "ny+7":
        ny_off = ts_utc.tz_convert(NY).map(lambda t: t.utcoffset().total_seconds() / 3600)
        return pd.Series(ny_off + 7, index=ts_utc)
    return pd.Series(float(mode), index=ts_utc)


def server_to_utc(naive: pd.DatetimeIndex, mode: str) -> pd.DatetimeIndex:
    """แปลงเวลา server (naive) → UTC; ny+7 = นาฬิกา NY + 7 ชม. (DST ตาม NY)"""
    if mode == "ny+7":
        shifted = (naive - pd.Timedelta(hours=7)).tz_localize(NY, ambiguous="NaT",
                                                             nonexistent="shift_forward")
        return shifted.tz_convert("UTC")
    return (naive - pd.Timedelta(hours=float(mode))).tz_localize("UTC")


def load_mt5(cfg: FxConfig, inst: Instrument, suffix: str = "") -> pd.DataFrame | None:
    p = cfg.mt5_files_dir / f"cfl_{inst.symbol}_M15{suffix}.csv"
    if not p.exists():
        return None
    raw = pd.read_csv(p)
    idx = server_to_utc(pd.DatetimeIndex(pd.to_datetime(raw["time"], format="%Y.%m.%d %H:%M")),
                        cfg.mt5_server_tz)
    df = raw[OHLC].set_index(idx)
    df = df[df.index.notna()]
    if "spread" in raw and "point" in raw:
        df["spread_pips"] = (raw["spread"] * raw["point"] / inst.pip).values[: len(df)]
    return clean(df)


@dataclass
class Quote:
    symbol: str
    bid: float
    ask: float
    spread_pips: float
    ts_utc: datetime
    broker_symbol: str


def load_mt5_quotes(cfg: FxConfig) -> dict[str, Quote]:
    p = cfg.mt5_files_dir / "cfl_quotes.csv"
    if not p.exists():
        return {}
    q = pd.read_csv(p)
    out = {}
    for r in q.itertuples():
        inst = cfg.instruments.get(r.symbol)
        if inst is None:
            continue
        out[r.symbol] = Quote(r.symbol, r.bid, r.ask, (r.ask - r.bid) / inst.pip,
                              datetime.fromtimestamp(int(r.gmt_unix), tz=timezone.utc),
                              r.broker_symbol)
    return out


# ---------------------------------------------------------------- yahoo (live fallback)
def load_yahoo(inst: Instrument, period: str = "60d", retries: int = 2,
               retry_wait_s: float = 3.0) -> pd.DataFrame | None:
    import time

    import yfinance as yf

    d = None
    for attempt in range(retries + 1):            # Yahoo ล้มเป็นพักๆ → ลองใหม่ก่อนตกไปใช้ Massive (ถึงเมื่อวาน)
        try:
            d = yf.download(inst.yahoo, period=period, interval="15m", progress=False,
                            auto_adjust=False)
        except Exception as e:  # noqa: BLE001 — network/Yahoo มีหลายทรง
            log.warning("yahoo %s (ครั้งที่ %d): %s", inst.yahoo, attempt + 1, e)
            d = None
        if d is not None and not d.empty:
            break
        if attempt < retries:
            time.sleep(retry_wait_s)
    if d is None or d.empty:
        return None
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d.rename(columns=str.lower)[OHLC]
    d.index = pd.to_datetime(d.index, utc=True)
    return clean(d.dropna())


# ---------------------------------------------------------------- ประกอบชุดข้อมูล
@dataclass
class Bars:
    df: pd.DataFrame
    source: str          # "mt5" | "massive+yahoo" | "massive"
    live_offset: float   # ราคาแหล่งสด - ระดับที่ใช้คำนวณ (บวกกลับเวลาแสดง SL/TP)
    note: str = ""

    @property
    def last_ts(self) -> pd.Timestamp:
        return self.df.index.max()


def load_bars(cfg: FxConfig, inst: Instrument, live: bool = True,
              mt5_max_age_min: int = 60) -> Bars | None:
    """ข้อมูลสำหรับ research (live=False) หรือคำนวณ "ตอนนี้" (live=True)"""
    hist = load_history(cfg, inst.symbol)
    if not live:
        return None if hist is None else Bars(hist, "massive", 0.0)

    now = pd.Timestamp.now(tz="UTC")
    mt5 = load_mt5(cfg, inst)
    if mt5 is not None and len(mt5) > 5000 and now - mt5.index.max() < pd.Timedelta(minutes=mt5_max_age_min):
        return Bars(mt5, "mt5", 0.0, f"ราคาโบรกจาก MT5 ({len(mt5):,} bars)")

    yh = load_yahoo(inst)
    if hist is None:
        return None if yh is None else Bars(yh, "yahoo", 0.0, "ไม่มี history จาก Massive")
    if yh is None or yh.empty:
        return Bars(hist, "massive", 0.0, "ไม่มีราคาสด — ใช้ข้อมูลถึงเมื่อวาน")

    overlap = hist.index.intersection(yh.index)
    offset = float((yh.loc[overlap, "close"] - hist.loc[overlap, "close"]).median()) if len(overlap) > 20 else 0.0
    tail = yh[yh.index > hist.index.max()].copy()
    tail[OHLC] = tail[OHLC] - offset
    note = f"history Massive + ราคาสด Yahoo {inst.yahoo}"
    if abs(offset) > 5 * inst.pip:
        note += f" (ปรับ basis {offset / inst.pip:+.0f} pips เข้าระดับ spot)"
    return Bars(pd.concat([hist, tail]).sort_index(), "massive+yahoo", offset, note)
