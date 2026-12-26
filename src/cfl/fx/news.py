"""ปฏิทินข่าวเศรษฐกิจสัปดาห์นี้ (feed สาธารณะของ ForexFactory) — cache ไว้ 1 ชม.

ใช้กันเข้าเทรดใกล้ข่าวแรง (High impact) ของสกุลเงินในคู่นั้น — ทองดู USD
ถ้าดึงไม่ได้ (offline) จะคืน DataFrame ว่าง + advisor จะเตือนว่า "ไม่มีข้อมูลข่าว"
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)
URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
COLS = ["time", "currency", "impact", "title", "forecast", "previous"]


def load(cache: Path, max_age_s: int = 3600) -> pd.DataFrame:
    raw = None
    if cache.exists() and time.time() - cache.stat().st_mtime < max_age_s:
        raw = json.loads(cache.read_text())
    else:
        try:
            req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (cfl research)"})
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = json.loads(r.read().decode())
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(raw))
        except Exception as e:  # noqa: BLE001
            log.warning("ดึงปฏิทินข่าวไม่ได้: %s", e)
            if cache.exists():
                raw = json.loads(cache.read_text())
    if not raw:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(raw).rename(columns={"country": "currency", "date": "time"})
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    return df.dropna(subset=["time"])[COLS].sort_values("time").reset_index(drop=True)


def for_currencies(news: pd.DataFrame, currencies, impacts=("High",)) -> pd.DataFrame:
    return news[news["currency"].isin(currencies) & news["impact"].isin(impacts)]


def blocking(news: pd.DataFrame, currencies, now: pd.Timestamp,
             before_min: int, after_min: int) -> pd.DataFrame:
    """ข่าวแรงที่อยู่ในหน้าต่าง [now - after, now + before] — ห้ามเข้าเทรด"""
    n = for_currencies(news, currencies)
    return n[(n["time"] >= now - pd.Timedelta(minutes=after_min))
             & (n["time"] <= now + pd.Timedelta(minutes=before_min))]
