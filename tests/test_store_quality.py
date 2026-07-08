"""Parquet store (upsert/dedupe) + data-quality checks"""

import pandas as pd
import pytest

from cfl.data import quality, store
from tests.conftest import make_ohlcv


def test_upsert_roundtrip_and_dedupe(tmp_path):
    df = make_ohlcv(50)
    store.upsert(tmp_path, "TEST", "1 day", df, "ADJUSTED_LAST")
    loaded = store.load(tmp_path, "TEST", "1 day")
    assert len(loaded) == 50

    # upsert ช่วงซ้อน 10 แถวท้าย + ใหม่ 10 แถว → รวมแล้วต้องไม่มี duplicate
    df2 = make_ohlcv(70).iloc[40:]
    combined = store.upsert(tmp_path, "TEST", "1 day", df2, "ADJUSTED_LAST")
    assert len(combined) == 70
    assert not combined.index.duplicated().any()
    assert combined.index.is_monotonic_increasing


def test_upsert_new_rows_overwrite_old(tmp_path):
    """แถวใหม่ทับแถวเดิมเมื่อ timestamp ชน (จำเป็นสำหรับ ADJUSTED_LAST refresh)"""
    df = make_ohlcv(20)
    store.upsert(tmp_path, "TEST", "1 day", df, "ADJUSTED_LAST")
    revised = df.copy()
    revised["close"] = revised["close"] * 2
    store.upsert(tmp_path, "TEST", "1 day", revised, "ADJUSTED_LAST")
    loaded = store.load(tmp_path, "TEST", "1 day")
    assert loaded["close"].equals(revised["close"])


def test_meta_written(tmp_path):
    store.upsert(tmp_path, "TEST", "1 day", make_ohlcv(10), "TRADES")
    meta = store.read_meta(tmp_path, "TEST", "1 day")
    assert meta["symbol"] == "TEST"
    assert meta["what_to_show"] == "TRADES"


def test_quality_ok_on_clean_data(ohlcv):
    report = quality.check(ohlcv, "TEST", "1 day")
    assert report["ok"], report["failures"]


def test_quality_catches_duplicates(ohlcv):
    bad = pd.concat([ohlcv, ohlcv.iloc[[10]]]).sort_index()
    report = quality.check(bad, "TEST", "1 day")
    assert not report["ok"]
    assert any("duplicate" in f for f in report["failures"])


def test_quality_catches_bad_ohlc(ohlcv):
    bad = ohlcv.copy()
    bad.iloc[5, bad.columns.get_loc("low")] = bad.iloc[5]["high"] * 2  # low > high
    report = quality.check(bad, "TEST", "1 day")
    assert not report["ok"]


def test_quality_flags_split_suspect(ohlcv):
    sus = ohlcv.copy()
    # scale ทั้งแถวให้ OHLC ยัง consistent — เหลือแค่ return -50% แบบ split
    sus.loc[sus.index[-1], ["open", "high", "low", "close"]] *= 0.5
    report = quality.check(sus, "TEST", "1 day")
    assert report["ok"]  # เป็น warning ไม่ใช่ failure
    assert any("split" in w for w in report["warnings"])
