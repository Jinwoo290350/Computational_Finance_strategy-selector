"""โหลด config/fx.yaml"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from cfl.config import PROJECT_ROOT


@dataclass(frozen=True)
class Instrument:
    symbol: str
    pip: float
    spread_pips: float
    massive: str
    yahoo: str
    sessions: tuple[str, ...]
    currencies: tuple[str, ...]
    name: str

    @property
    def spread(self) -> float:
        """ต้นทุน round-trip ในหน่วยราคา"""
        return self.spread_pips * self.pip

    def digits(self) -> int:
        return {0.1: 2, 0.01: 3}.get(self.pip, 5)


@dataclass(frozen=True)
class FxConfig:
    timeframe: str
    history_years: int
    display_tz: str
    instruments: dict[str, Instrument]
    mt5_files_dir: Path
    mt5_server_tz: str
    research: dict = field(default_factory=dict)
    advisor: dict = field(default_factory=dict)

    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "fx"


@lru_cache
def load(path: str | None = None) -> FxConfig:
    raw = yaml.safe_load(Path(path or PROJECT_ROOT / "config/fx.yaml").read_text())
    inst = {
        s: Instrument(symbol=s, pip=v["pip"], spread_pips=v["spread_pips"],
                      massive=v["massive"], yahoo=v["yahoo"],
                      sessions=tuple(v["sessions"]), currencies=tuple(v["currencies"]),
                      name=v.get("name", s))
        for s, v in raw["symbols"].items()
    }
    return FxConfig(
        timeframe=raw["timeframe"], history_years=raw["history_years"],
        display_tz=raw["display_tz"], instruments=inst,
        mt5_files_dir=Path(raw["mt5_files_dir"]).expanduser(),
        mt5_server_tz=str(raw["mt5_server_tz"]),
        research=raw.get("research", {}), advisor=raw.get("advisor", {}),
    )
