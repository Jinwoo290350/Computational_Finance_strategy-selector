"""ตลาด FX 4 session — คำนวณด้วยเวลาท้องถิ่นของแต่ละเมือง (DST ถูกต้องอัตโนมัติผ่าน zoneinfo)

เวลาเปิด-ปิดตามธรรมเนียมตลาด (local time ของเมืองนั้น):
  Sydney 07–16, Tokyo 09–18, London 08–17, New York 08–17
FX ทั้งสัปดาห์: เปิด อา. 17:00 NY → ปิด ศ. 17:00 NY; rollover รายวัน 17:00 NY (spread ถ่างทุกวัน)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

UTC = ZoneInfo("UTC")
NY = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class Session:
    key: str
    label: str
    city: str
    tz: str
    open: time
    close: time
    color: str
    note: str


SESSIONS: tuple[Session, ...] = (
    Session("sydney", "Sydney", "ซิดนีย์", "Australia/Sydney", time(7), time(16), "#6250d6",
            "เงียบสุด — AUD/NZD เริ่มขยับ"),
    Session("tokyo", "Tokyo", "โตเกียว", "Asia/Tokyo", time(9), time(18), "#eb6834",
            "JPY/AUD คึกขึ้น, ทองกับยูโรมักวิ่งในกรอบ"),
    Session("london", "London", "ลอนดอน", "Europe/London", time(8), time(17), "#2a78d6",
            "สภาพคล่องมากสุดของโลก — เบรกกรอบเอเชียบ่อย"),
    Session("newyork", "New York", "นิวยอร์ก", "America/New_York", time(8), time(17), "#1baf7a",
            "ข่าว US 08:30 NY, ทองผันผวนสูงสุดช่วงนี้"),
)
BY_KEY = {s.key: s for s in SESSIONS}


def to_utc(dt: datetime) -> datetime:
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def session_bounds(s: Session, local_day: date) -> tuple[datetime, datetime]:
    """(open, close) เป็น UTC ของ session s ในวันท้องถิ่น local_day"""
    tz = ZoneInfo(s.tz)
    return (datetime.combine(local_day, s.open, tz).astimezone(UTC),
            datetime.combine(local_day, s.close, tz).astimezone(UTC))


def fx_market_open(now: datetime) -> bool:
    ny = to_utc(now).astimezone(NY)
    wd, h = ny.weekday(), ny.hour
    if wd == 5:
        return False
    if wd == 4 and h >= 17:
        return False
    if wd == 6 and h < 17:
        return False
    return True


def is_rollover(now: datetime, minutes: int = 20) -> bool:
    """ช่วง ±minutes รอบ 17:00 NY — spread ถ่าง ห้ามเข้า"""
    ny = to_utc(now).astimezone(NY)
    roll = datetime.combine(ny.date(), time(17), NY)
    return abs((ny - roll).total_seconds()) <= minutes * 60


def active_sessions(now: datetime) -> list[Session]:
    now = to_utc(now)
    if not fx_market_open(now):
        return []
    out = []
    for s in SESSIONS:
        local = now.astimezone(ZoneInfo(s.tz))
        # local weekday จ.-ศ. เท่านั้น (Sydney/Tokyo เช้าวันจันทร์คือ อา. ของ NY ซึ่งตลาดเปิดแล้ว)
        if local.weekday() >= 5:
            continue
        o, c = session_bounds(s, local.date())
        if o <= now < c:
            out.append(s)
    return out


def phase(now: datetime) -> tuple[str, str]:
    """(ชื่อช่วงเวลา, คำอธิบาย) ของตลาด ณ ตอนนี้"""
    now = to_utc(now)
    if not fx_market_open(now):
        return "ตลาดปิด", "เสาร์-อาทิตย์ — เปิดอีกครั้ง จ. เช้าตามเวลาเอเชีย"
    if is_rollover(now):
        return "Rollover", "ปิดวัน NY 17:00 — spread ถ่างกว้าง ไม่ควรเข้าออเดอร์"
    keys = {s.key for s in active_sessions(now)}
    if {"london", "newyork"} <= keys:
        return "London × New York overlap", "สภาพคล่องและความผันผวนสูงสุดของวัน — ช่วงทองของ XAU/EUR/GBP"
    if {"tokyo", "london"} <= keys:
        return "Tokyo × London overlap", "ลอนดอนเปิด — มักเบรกกรอบเอเชีย"
    if "london" in keys:
        return "London", "ยุโรปคุมตลาด — EUR/GBP วิ่งดี"
    if "newyork" in keys:
        return "New York (บ่าย)", "หลังลอนดอนปิด สภาพคล่องเริ่มลด มักพักตัว/กลับตัว"
    if {"sydney", "tokyo"} <= keys:
        return "Sydney × Tokyo", "เอเชีย — กรอบแคบ เหมาะ range/mean-reversion มากกว่า breakout"
    if "tokyo" in keys:
        return "Tokyo", "เอเชีย — JPY/AUD ขยับ ทองมักแกว่งในกรอบ"
    if "sydney" in keys:
        return "Sydney", "เงียบสุด spread อาจกว้าง"
    return "ช่วงรอยต่อ", "ไม่มี session หลักเปิด — สภาพคล่องบาง"


def day_windows(local_day: date, display_tz: str) -> list[tuple[Session, datetime, datetime]]:
    """ทุกช่วง session ที่ทับวัน local_day (ตาม display_tz) — ตัดขอบให้อยู่ใน 00:00–24:00 ของวันนั้น"""
    tz = ZoneInfo(display_tz)
    d0 = datetime.combine(local_day, time(0), tz)
    d1 = d0 + timedelta(days=1)
    out = []
    for s in SESSIONS:
        for k in (-1, 0, 1):
            dd = local_day + timedelta(days=k)
            if dd.weekday() >= 5:
                continue
            o, c = session_bounds(s, dd)
            o, c = max(o.astimezone(tz), d0), min(c.astimezone(tz), d1)
            if o < c:
                out.append((s, o, c))
    return out


def upcoming(now: datetime, display_tz: str, hours: int = 24) -> list[tuple[datetime, str]]:
    """เหตุการณ์เปิด/ปิด session ใน hours ชั่วโมงข้างหน้า (เวลาแสดงผล)"""
    now = to_utc(now)
    tz = ZoneInfo(display_tz)
    horizon = now + timedelta(hours=hours)
    ev = []
    for s in SESSIONS:
        base = now.astimezone(ZoneInfo(s.tz)).date()
        for k in (-1, 0, 1, 2):
            dd = base + timedelta(days=k)
            if dd.weekday() >= 5:
                continue
            o, c = session_bounds(s, dd)
            if now < o <= horizon and fx_market_open(o):
                ev.append((o.astimezone(tz), f"{s.label} เปิด"))
            if now < c <= horizon and fx_market_open(c - timedelta(minutes=1)):
                ev.append((c.astimezone(tz), f"{s.label} ปิด"))
    ny = now.astimezone(NY)
    for k in (0, 1):
        roll = datetime.combine(ny.date() + timedelta(days=k), time(17), NY)
        if now < roll <= horizon and fx_market_open(roll - timedelta(minutes=1)):
            ev.append((roll.astimezone(tz), "Rollover NY 17:00 (spread ถ่าง)"))
        data = datetime.combine(ny.date() + timedelta(days=k), time(8, 30), NY)
        if now < data <= horizon and data.weekday() < 5:
            ev.append((data.astimezone(tz), "08:30 NY — เวลาประกาศข่าว US"))
    return sorted(set(ev))
