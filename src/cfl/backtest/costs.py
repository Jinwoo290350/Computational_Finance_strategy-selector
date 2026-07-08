"""Cost model ชุดเดียว — vectorbt และ backtrader ต้องใช้ตัวเลขเดียวกันเสมอ

ค่า default (settings.yaml): commission 0.05% + slippage 0.02% ต่อข้าง
conservative กว่า IB tiered จริง (~$0.0035/share) โดยตั้งใจ — checklist ข้อ 4
"""

from __future__ import annotations

from dataclasses import dataclass

from cfl.config import Settings


@dataclass(frozen=True)
class CostModel:
    commission_pct: float
    slippage_pct: float

    @classmethod
    def from_settings(cls, settings: Settings) -> "CostModel":
        return cls(
            commission_pct=settings.costs.commission_pct,
            slippage_pct=settings.costs.slippage_pct,
        )

    def scaled(self, factor: float) -> "CostModel":
        """สำหรับตาราง sensitivity 0x/1x/2x costs"""
        return CostModel(self.commission_pct * factor, self.slippage_pct * factor)
