# Computational Finance Lab

ระบบวิจัย + backtest กลยุทธ์เทรดหุ้น US — ข้อมูลจาก IB TWS (`ib_async`), feature store, strategy library แบบ pluggable, วิจัยด้วย vectorbt แล้วยืนยันด้วย backtrader

- แผนทั้งหมด: [PLAN.md](PLAN.md)
- Checklist backtest ที่ถูกต้อง (พร้อม sources): [research/backtest_checklist.md](research/backtest_checklist.md)
- บันทึกการตัดสินใจ: [research/decisions.md](research/decisions.md)

## Setup

```bash
python3.11 -m venv .venv          # ต้อง 3.11 (numba ของ vectorbt)
source .venv/bin/activate
pip install -e .                  # base: data layer
pip install -e ".[research]"      # เพิ่ม vectorbt/backtrader/hmmlearn (ตอนถึง M3)
```

เปิด TWS แล้วตั้ง API: Configure → API → Settings → Enable ActiveX and Socket Clients, port 7497 (paper), Trusted IP 127.0.0.1

## ใช้งาน

```bash
# ดึง daily 10 ปี (ADJUSTED_LAST) + quality check
python -m cfl.scripts.download_daily --symbols SPY,AAPL,MSFT,NVDA,JPM --check

# ดึงทั้ง universe / อัปเดตเฉพาะส่วนที่ขาด
python -m cfl.scripts.download_daily
python -m cfl.scripts.download_daily --update

# intraday loop-back (1h ย้อน 2 ปี)
python -m cfl.scripts.download_intraday --symbols SPY --tf "1 hour" --years 2
```

ข้อมูลลง `data/parquet/{1d,1h,5m}/{SYMBOL}.parquet` (gitignored — rebuild ได้จากสคริปต์เสมอ)

## Dashboard (Streamlit)

```bash
pip install -e ".[ui]"
streamlit run app.py      # เปิด http://localhost:8501
```

4 แท็บ: **วันนี้** (regime ปัจจุบัน + selector เลือก strategy ไหน + LONG/CASH ต่อ symbol),
**Strategy × Regime** (heatmap ตาราง meta-model), **ผล Walk-forward** (ทุก run ใน results.db
+ equity curve), **Quick Backtest** (ลอง strategy ทันทีจาก browser)

อ่านอย่างเดียว — ไม่ยิง order, ไม่แตะ TWS; อัปเดตข้อมูลยังใช้ CLI:
`download_daily --update` → `download_aux` → `build_features` → `fit_regimes`
(หรือ `python -m cfl.scripts.today` ถ้าอยากดูคำตอบใน terminal เฉยๆ)

## Tests

```bash
pip install -e ".[dev]"
pytest            # ~8 วิ ไม่ต้องมี TWS/ข้อมูลจริง — ใช้ synthetic data ทั้งหมด
```

ครอบ: metrics + Deflated Sharpe (คุณสมบัติ "ลองเยอะ = DSR ลด"), signal contract ทุก strategy,
look-ahead guard (features + strategies), execution lag t→t+1, walk-forward mechanics,
parquet upsert/dedupe, quality checks — รันก่อน commit ทุกครั้งที่แก้โค้ด core
