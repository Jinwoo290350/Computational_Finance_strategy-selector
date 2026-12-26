"""RiskGovernor — ปรับความเสี่ยงต่อไม้ของบอทตาม drawdown: ลดทันที เพิ่มกลับช้า

กติกา (ตั้งใน config/agent.yaml → bot.governor):
- เป้าหมาย = base_risk_pct × ตัวคูณตาม drawdown จาก equity สูงสุด
    dd ≥ 5% → ×0.5,  dd ≥ 10% → ×0.25,  dd ≥ pause_dd_pct (15%) → 0 = หยุดเปิดไม้ใหม่
- เป้าหมายต่ำกว่าปัจจุบัน → ลดทันที (ป้องกันพอร์ตก่อน)
- เป้าหมายสูงกว่า → เพิ่มได้วันละครั้ง ไม่เกิน max_step_up_pct (20%) ของค่าปัจจุบัน (วันที่เพิ่งลด = ห้ามเพิ่ม)
- ไม่ต่ำกว่า min_risk_pct (เว้นหยุด) และไม่เกิน max_risk_pct ของ RiskGuard เด็ดขาด

ไม่ปรับตาม "ชนะติดกัน" — ผลไม้สั้นๆ ส่วนใหญ่คือความแปรปรวน; ปรับตาม drawdown เพื่อคุมความเสียหายเท่านั้น
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class GovernorConfig:
    enabled: bool = True
    min_risk_pct: float = 0.1
    max_step_up_pct: float = 20.0
    dd_levels: list = field(default_factory=lambda: [[5.0, 0.5], [10.0, 0.25]])
    pause_dd_pct: float = 15.0
    state_file: str = "data/agent/governor.json"

    @classmethod
    def from_dict(cls, d: dict | None) -> "GovernorConfig":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class RiskGovernor:
    def __init__(self, cfg: GovernorConfig, base_risk_pct: float, max_risk_pct: float, path: Path):
        self.cfg, self.path = cfg, Path(path)
        self.base = min(base_risk_pct, max_risk_pct)
        self.cap = max_risk_pct
        s = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.risk_pct = float(s.get("risk_pct", self.base))
        self.peak = float(s.get("peak_equity", 0.0))
        self.last_up_day = s.get("last_up_day")
        self.paused = bool(s.get("paused", False))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"risk_pct": self.risk_pct, "peak_equity": self.peak,
                                         "last_up_day": self.last_up_day, "paused": self.paused}, indent=1))

    def target(self, dd_pct: float) -> float:
        if dd_pct >= self.cfg.pause_dd_pct:
            return 0.0
        mult = 1.0
        for lvl, m in sorted(self.cfg.dd_levels):
            if dd_pct >= lvl:
                mult = m
        return self.base * mult

    def update(self, equity: float, day: str) -> dict:
        """เรียกทุกรอบ; คืน {risk_pct, changed, why, dd_pct}"""
        if not self.cfg.enabled:
            return {"risk_pct": self.base, "changed": False, "why": "governor ปิด", "dd_pct": 0.0}
        if equity <= 0:
            return {"risk_pct": 0.0, "changed": False, "why": "ไม่มี equity", "dd_pct": 0.0}
        self.peak = max(self.peak, equity)
        dd = (self.peak - equity) / self.peak * 100 if self.peak > 0 else 0.0
        tgt = self.target(dd)
        old, why = self.risk_pct, None
        if tgt == 0.0:
            if self.risk_pct > 0:
                self.last_up_day = day                 # ลดวันนี้ → เพิ่มกลับได้เร็วสุดวันพรุ่งนี้
            self.risk_pct, self.paused = 0.0, True
            why = f"drawdown {dd:.1f}% ≥ {self.cfg.pause_dd_pct}% → หยุดเปิดไม้ใหม่"
        elif tgt < self.risk_pct - 1e-9:
            self.risk_pct = max(tgt, self.cfg.min_risk_pct)
            self.last_up_day = day
            why = f"drawdown {dd:.1f}% → ลดความเสี่ยงทันที"
        elif tgt > self.risk_pct + 1e-9 and self.last_up_day != day:
            start = self.risk_pct if self.risk_pct > 0 else self.cfg.min_risk_pct
            self.risk_pct = min(tgt, start * (1 + self.cfg.max_step_up_pct / 100), self.cap)
            self.last_up_day = day
            self.paused = False
            why = f"drawdown {dd:.1f}% → เพิ่มกลับ (≤{self.cfg.max_step_up_pct:.0f}%/วัน)"
        self.risk_pct = math.floor(min(self.risk_pct, self.cap) * 1e4 + 1e-9) / 1e4   # ปัดลง: ไม่เกินเพดาน/ขั้นบันได
        changed = abs(self.risk_pct - old) > 1e-9
        self.save()
        return {"risk_pct": self.risk_pct, "changed": changed, "why": why if changed else None,
                "dd_pct": round(dd, 2), "peak_equity": round(self.peak, 2), "target": round(tgt, 4)}


def trading_day(now: pd.Timestamp) -> str:
    """วันเทรด FX (เริ่ม 17:00 NY)"""
    ny = now.tz_convert("America/New_York")
    return str((ny + pd.Timedelta(hours=7)).date())
