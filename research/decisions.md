# Decision Log

## 2026-07-08 — เริ่มโปรเจกต์ (M0–M1)

- **Storage = Parquet ต่อ (timeframe, symbol)** ไม่ใช่ SQLite/DuckDB — columnar โหลดเร็ว, ไฟล์ portable, rebuild ทีละไฟล์ได้; SQLite เก็บเฉพาะ `results.db`; DuckDB ใช้ query parquet ตรงๆ ได้ถ้าต้องการ SQL
- **Daily = ADJUSTED_LAST** สำหรับ signal research; refresh เต็มไฟล์เป็นระยะเพราะ IB re-adjust history หลัง corporate action
- **Python lock 3.11** (`requires-python = ">=3.11,<3.12"`) จนกว่าจะยืนยัน numba/vectorbt บน 3.12
- **Cost model**: commission 0.05% + slippage 0.02% ต่อข้าง (conservative-first ตาม precedent ของ QuantAgent backtester) — ชุดเดียวใช้ทั้ง vectorbt/backtrader
- **เกณฑ์รับ backtrader validation** (จะใช้ตอน M5): OOS Sharpe ต่างจาก vectorbt ≤ ~20% และ total return เครื่องหมายเดียวกัน
- **pacing_delay = 2.5s** ต่อ historical request — ปลอดภัยใต้ limit ทั้ง 6/10s และ 60/10min
- **Universe 23 ตัว** พร้อม `added_date` ตั้งแต่วันแรก กัน survivorship bias ตอนขยาย
