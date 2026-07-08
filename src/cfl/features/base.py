"""Feature registry + build_feature_matrix + mutation test กัน look-ahead

กติกาเหล็ก (checklist ข้อ 2): feature ณ วัน t ใช้ข้อมูลได้ถึง t เท่านั้น —
rolling window ต้องจบที่ t (ห้าม center), aux join ด้วย ffill เท่านั้น (ห้าม bfill)
ทุก family ต้องผ่าน check_no_lookahead ก่อนใช้จริง
"""

from __future__ import annotations

import logging
from typing import Callable

import pandas as pd

from cfl.config import Settings
from cfl.data import aux_sources, store

log = logging.getLogger(__name__)

# family name -> compute(ohlcv, aux) -> DataFrame (index เดียวกับ ohlcv, คอลัมน์มี prefix)
FEATURE_FAMILIES: dict[str, Callable[[pd.DataFrame, dict], pd.DataFrame]] = {}


def register(name: str):
    def deco(fn):
        FEATURE_FAMILIES[name] = fn
        return fn
    return deco


def _load_aux(settings: Settings, symbol: str) -> dict:
    return {
        "vol_indices": aux_sources.load_vol_indices(settings),
        "iv": aux_sources.load_iv(settings, symbol),
    }


def build_for_symbol(settings: Settings, symbol: str, timeframe: str = "1 day",
                     ohlcv: pd.DataFrame | None = None) -> pd.DataFrame | None:
    if ohlcv is None:
        ohlcv = store.load(settings.paths.parquet_dir, symbol, timeframe)
    if ohlcv is None or ohlcv.empty:
        log.warning("%s: no ohlcv data, skipping", symbol)
        return None
    aux = _load_aux(settings, symbol)
    parts = []
    for name, fn in FEATURE_FAMILIES.items():
        try:
            parts.append(fn(ohlcv, aux))
        except Exception:
            log.exception("%s: feature family %r failed", symbol, name)
            raise
    return pd.concat(parts, axis=1)


def build_feature_matrix(settings: Settings, symbols: list[str] | None = None,
                         timeframe: str = "1 day", save: bool = True) -> pd.DataFrame:
    """คืน DataFrame MultiIndex (symbol, timestamp) — tidy long format"""
    # import family modules เพื่อ trigger การ register
    from cfl.features import options_iv, returns, technicals, trendlines, volatility  # noqa: F401

    symbols = symbols or settings.universe_symbols()
    frames = {}
    for sym in symbols:
        f = build_for_symbol(settings, sym, timeframe)
        if f is not None:
            frames[sym] = f
            log.info("%s: %d rows x %d features", sym, *f.shape)
    matrix = pd.concat(frames, names=["symbol", "timestamp"])
    if save:
        dest = settings.paths.features_dir / "feature_matrix.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        matrix.to_parquet(dest)
        log.info("feature matrix %s -> %s", matrix.shape, dest)
    return matrix


def load_feature_matrix(settings: Settings) -> pd.DataFrame | None:
    p = settings.paths.features_dir / "feature_matrix.parquet"
    return pd.read_parquet(p) if p.exists() else None


def check_no_lookahead(settings: Settings, symbol: str = "SPY",
                       timeframe: str = "1 day", mutate_tail: int = 50) -> bool:
    """Mutation test: บิดข้อมูล 'อนาคต' แล้ว assert ว่า feature ในอดีตไม่ขยับ

    ถ้า feature ณ t เปลี่ยนเพราะข้อมูลหลัง t ถูกแก้ = มี look-ahead leak
    """
    from cfl.features import options_iv, returns, technicals, trendlines, volatility  # noqa: F401

    ohlcv = store.load(settings.paths.parquet_dir, symbol, timeframe)
    if ohlcv is None or len(ohlcv) < mutate_tail * 3:
        raise ValueError(f"{symbol}: not enough data for mutation test")

    base = build_for_symbol(settings, symbol, timeframe, ohlcv=ohlcv)

    mutated = ohlcv.copy()
    price_cols = ["open", "high", "low", "close"]
    mutated.loc[mutated.index[-mutate_tail]:, price_cols] *= 1.5  # บิดราคา 'อนาคต' แรงๆ
    alt = build_for_symbol(settings, symbol, timeframe, ohlcv=mutated)

    cutoff = ohlcv.index[-mutate_tail]
    past_base = base.loc[base.index < cutoff]
    past_alt = alt.loc[alt.index < cutoff]
    diff = (past_base - past_alt).abs()
    max_diff = diff.max().max()
    leaking = diff.max()[diff.max() > 1e-9]
    if not leaking.empty:
        log.error("LOOK-AHEAD LEAK in columns: %s (max diff %.3g)",
                  list(leaking.index), max_diff)
        return False
    log.info("no look-ahead: %d past rows x %d features identical after future mutation",
             *past_base.shape)
    return True
