"""Strategy ABC — สัญญากลางของทั้งระบบ

generate_signals คืน target position Series {0, 1} (ต่อไปรองรับ -1 และ float ได้)
กติกา: signal ณ วัน t ใช้ข้อมูลได้ถึง close ของ t เท่านั้น — adapter เป็นคน
shift ไป execute ที่ open ของ t+1 เอง (strategy ห้าม shift เอง)
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    name: str = "base"
    # param -> รายการค่าที่ให้ sweep; ค่าแรก = default
    param_grid: dict[str, list] = {}

    def __init__(self, **params):
        defaults = {k: v[0] for k, v in self.param_grid.items()}
        unknown = set(params) - set(defaults)
        if unknown:
            raise TypeError(f"{self.name}: unknown params {sorted(unknown)}")
        self.params = {**defaults, **params}

    @abstractmethod
    def generate_signals(self, ohlcv: pd.DataFrame,
                         features: pd.DataFrame | None = None) -> pd.Series:
        ...

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}({p})"


def state_from_entries_exits(entries: pd.Series, exits: pd.Series) -> pd.Series:
    """แปลง entry/exit events เป็น position state (ffill จากอดีตเท่านั้น)"""
    sig = pd.Series(float("nan"), index=entries.index)
    sig[entries] = 1.0
    sig[exits & ~entries] = 0.0
    return sig.ffill().fillna(0.0)
