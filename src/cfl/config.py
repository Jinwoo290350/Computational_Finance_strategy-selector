"""โหลด config: settings.yaml (non-secret) + .env (secret, ผ่าน python-dotenv)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class IBSettings:
    host: str = "127.0.0.1"
    port: int = 7497
    client_id: int = 11
    pacing_delay: float = 2.5
    market_data_type: int = 1
    timeout: int = 60


@dataclass
class Paths:
    parquet_dir: Path = PROJECT_ROOT / "data/parquet"
    aux_dir: Path = PROJECT_ROOT / "data/aux"
    features_dir: Path = PROJECT_ROOT / "data/features"
    results_dir: Path = PROJECT_ROOT / "data/results"
    results_db: Path = PROJECT_ROOT / "data/results.db"


@dataclass
class Costs:
    commission_pct: float = 0.0005
    slippage_pct: float = 0.0002


@dataclass
class DownloadSettings:
    daily_duration: str = "10 Y"
    daily_what_to_show: str = "ADJUSTED_LAST"
    intraday_chunks: dict[str, str] = field(
        default_factory=lambda: {"1 hour": "1 M", "5 mins": "1 W"}
    )
    use_rth: bool = True


@dataclass
class UniverseEntry:
    symbol: str
    exchange: str
    sector: str
    added_date: str


@dataclass
class Settings:
    ib: IBSettings
    paths: Paths
    costs: Costs
    download: DownloadSettings
    universe: list[UniverseEntry]

    def universe_symbols(self) -> list[str]:
        return [u.symbol for u in self.universe]


def load(settings_file: str | Path | None = None) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")

    settings_path = Path(settings_file) if settings_file else PROJECT_ROOT / "config/settings.yaml"
    raw = yaml.safe_load(settings_path.read_text())

    paths_raw = raw.get("paths", {})
    paths = Paths(**{k: PROJECT_ROOT / v for k, v in paths_raw.items()})

    universe_file = PROJECT_ROOT / raw.get("universe_file", "config/universe.yaml")
    universe_raw = yaml.safe_load(universe_file.read_text())
    universe = [
        UniverseEntry(
            symbol=e["symbol"],
            exchange=e["exchange"],
            sector=e["sector"],
            added_date=str(e["added_date"]),
        )
        for e in universe_raw["symbols"]
    ]

    return Settings(
        ib=IBSettings(**raw.get("ib", {})),
        paths=paths,
        costs=Costs(**raw.get("costs", {})),
        download=DownloadSettings(**raw.get("download", {})),
        universe=universe,
    )


def env(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key, default)
