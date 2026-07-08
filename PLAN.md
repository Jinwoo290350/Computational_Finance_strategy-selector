# Computational Finance Lab — แผนสร้างระบบ Strategy Backtest

> สถานะ: แผน (ยังไม่เริ่ม implement) — อัปเดตล่าสุด 2026-07-08
> เป้าหมายระยะยาว: feature store + strategy library ที่ให้ AI/meta-model ดูสภาพตลาด (regime, volatility, options-implied sentiment) แล้ว **เลือกว่าควรใช้ strategy ไหน**

## บริบท

- โปรเจกต์นี้สร้างใหม่แยกจาก `QuantAgent_Myway` (ระบบ LLM-agent trade XAUUSD ที่มีอยู่แล้ว) — ไม่แก้ของเดิม แต่คัดลอก utility ที่เป็น pure numpy มาใช้ และอ้างอิงบทเรียนจากมัน
- ตลาดหลัก: **หุ้น US ผ่าน IB TWS** ด้วย `ib_async` (paper port 7497)
- Options: ยังไม่ backtest กลยุทธ์ options เต็มรูป — ใช้เป็น **feature** ก่อน (IV, IV rank, IV−HV spread, VIX term structure, SKEW)
- Engine: **vectorbt** สำหรับวิจัย/สแกน parameter เร็ว → **backtrader** ยืนยันตัวท็อปด้วย execution สมจริง
- เอกสารวิจัยพร้อม sources อยู่ที่ [research/backtest_checklist.md](research/backtest_checklist.md)

## หลักการออกแบบ

1. เครื่องมือวิจัยส่วนตัว ไม่ใช่ enterprise infra — สคริปต์ + package เดียว ไม่มี service
2. Strategy คือ pure function ของ data → signal Series มาตรฐานเดียว ป้อนได้ทั้ง vectorbt / backtrader / meta-model ในอนาคต
3. ทุก milestone มีคำสั่งรันตรวจสอบได้จริง
4. ไม่ import QuantAgent_Myway ตอน runtime (ลาก langchain/talib มาด้วย) — คัดลอกเฉพาะฟังก์ชัน trendline pure-numpy จาก `graph_util.py` (บรรทัด 19–148) พร้อม comment ที่มา
5. บทเรียนจาก QuantAgent: `.env` เคยหลุด API key เข้า git — โปรเจกต์นี้ `git init` พร้อม `.gitignore` (มี `.env`, `data/`) ตั้งแต่ commit แรก, commit เฉพาะ `.env.example`

## โครงสร้างโปรเจกต์

```
Computational_Finance_Lab/
├── pyproject.toml              # deps เดียวจบ (pip install -e .) — lock Python 3.11 (numba ของ vectorbt)
├── .gitignore                  # data/, .env, __pycache__
├── .env.example
├── config/
│   ├── settings.yaml           # IB host/port/client_id, paths, cost model (ไม่มี secret)
│   └── universe.yaml           # symbol list + sector + added_date (กัน survivorship bias)
├── src/cfl/
│   ├── config.py               # โหลด settings.yaml + .env (python-dotenv)
│   ├── data/
│   │   ├── ib_client.py        # wrapper กัน pacing violation, จัดการ error 354/10167/162
│   │   ├── downloader.py       # daily ADJUSTED_LAST + intraday loop-back
│   │   ├── store.py            # parquet read/write: load(symbol, tf), upsert(df)
│   │   ├── quality.py          # เช็ค gap/duplicate/split
│   │   └── aux_sources.py      # VIX, VIX3M, SKEW (yfinance), CBOE put/call (best-effort)
│   ├── features/
│   │   ├── base.py             # registry + build_feature_matrix() → (symbol, date) tidy
│   │   ├── returns.py          # momentum หลาย horizon, 12-1 momentum, dist from 52w high
│   │   ├── volatility.py       # realized vol, Parkinson/Garman-Klass, ATR/price
│   │   ├── technicals.py       # RSI/MACD/Stoch/ROC/W%R ด้วย pandas ล้วน (ไม่ใช้ talib)
│   │   ├── trendlines.py       # คัดลอกจาก QuantAgent graph_util.py (pure numpy)
│   │   ├── options_iv.py       # IV rank/percentile, IV−HV spread, term structure
│   │   └── regime.py           # HMM 3 states (hmmlearn) บน SPY return + realized vol
│   ├── strategies/
│   │   ├── base.py             # Strategy ABC → generate_signals() -> pd.Series ใน {-1,0,+1}
│   │   ├── momentum.py         # long ถ้า ret126d>0 และ close>SMA200
│   │   ├── mean_reversion.py   # RSI(2)<10 → long, exit เมื่อ close>SMA5
│   │   ├── breakout.py         # Donchian 55d เข้า / 20d ออก
│   │   └── vol_regime_filter.py# overlay ปิด signal เมื่อ VIX backwardation / regime เสี่ยง
│   ├── backtest/
│   │   ├── costs.py            # commission+slippage ชุดเดียว ใช้ทั้งสอง engine
│   │   ├── vbt_adapter.py      # signal → vectorbt Portfolio (shift 1 bar เสมอ)
│   │   ├── bt_adapter.py       # signal replay ใน backtrader
│   │   ├── walkforward.py      # rolling 3y train / 1y test
│   │   └── metrics.py          # Sharpe, Sortino, MaxDD, Calmar, turnover, DSR
│   ├── results/
│   │   ├── db.py               # SQLite results store
│   │   └── schema.sql          # runs, regime_labels, strategy_regime_perf
│   └── scripts/                # python -m cfl.scripts.<name>
├── data/                       # gitignored: parquet/{1d,1h,5m}/{SYMBOL}.parquet, aux/, features/, results.db
├── research/
│   ├── backtest_checklist.md   # เอกสาร "backtest ที่ถูกต้องต้องมีอะไร" + sources
│   └── decisions.md            # log การตัดสินใจ (storage, cost model, threshold)
└── notebooks/
```

**Dependencies:** `ib_async`, `pandas`, `numpy`, `pyarrow`, `vectorbt`, `backtrader`, `hmmlearn`, `yfinance`, `python-dotenv`, `pyyaml`, `matplotlib` (+optional: `duckdb`, `jupyter`)

## การตัดสินใจสำคัญ

### Storage: Parquet ต่อ symbol/timeframe (ไม่ใช่ SQLite)
- Columnar → โหลด 10 ปี daily × 50 symbols เข้า pandas/vectorbt เร็วมาก, ไฟล์ portable, rebuild ทีละไฟล์ได้
- SQLite เหมาะกับ trade log (ใช้กับ `results.db`) แต่ไม่เหมาะกับ OHLCV matrix
- อยาก query ข้าม symbol ด้วย SQL → ใช้ DuckDB อ่าน parquet ตรงๆ ได้ ไม่ต้องเป็น primary store

### ข้อมูลจาก IB
- **Daily**: `whatToShow='ADJUSTED_LAST'` (adjust split+dividend — ถูกต้องสำหรับ signal research), duration 10Y, useRTH
- **Intraday**: loop เลื่อน `endDateTime` ย้อนหลัง (1h ทีละ 1M, 5m ทีละ 1W) + `ib.sleep(2-3)` ทุก request กัน pacing
- **IV/HV รายตัว**: `whatToShow='OPTION_IMPLIED_VOLATILITY'` และ `'HISTORICAL_VOLATILITY'` — ได้ IV 30 วัน ATM แบบ synthetic เป็น daily series เลย ไม่ต้องดึง option chain
- Per-symbol skew เลื่อนไป phase 2 (ต้องดึง chain ทีละ strike = request เยอะมาก) — ใช้ `^SKEW` เป็น proxy ระดับตลาดไปก่อน
- Error handling: 354/10167 (ไม่มี subscription) → log + fallback delayed แบบติด label ห้ามปนเงียบๆ; 162 → exponential backoff
- ADJUSTED_LAST เปลี่ยนย้อนหลังทุกครั้งที่มี split/dividend → refresh daily เต็มไฟล์เดือนละครั้ง

### Universe เริ่มต้น (~25 ตัว)
SPY, QQQ, IWM + AAPL MSFT NVDA AMZN GOOGL META TSLA JPM BAC XOM CVX UNH JNJ LLY PG KO HD WMT COST AVGO — บันทึก `added_date` ทุกตัวตั้งแต่วันแรก (ประกันกัน survivorship bias ตอน universe โต)

### Signal contract (หัวใจของระบบ)
```python
class Strategy(ABC):
    name: str
    param_grid: dict[str, list]
    @abstractmethod
    def generate_signals(self, ohlcv, features=None) -> pd.Series:
        """target position {-1,0,+1}; signal ณ วัน t ใช้ข้อมูลได้ถึง close ของ t เท่านั้น
        adapter เป็นคนเลื่อนไป execute ที่ open ของ t+1 — strategy ไม่ต้องรู้เรื่อง execution"""
```

### กันโกงตัวเอง (overfitting guards)
- ตัวเลข headline ต้องเป็น **OOS จาก walk-forward เท่านั้น** (3y train / 1y test, step 1y)
- คำนวณ **Deflated Sharpe Ratio** ทุก candidate — `run_sweep` บันทึกจำนวน combo ที่ลอง (N trials) ลง `results.db` เพื่อให้ DSR ซื่อสัตย์
- เลือกเฉพาะ param ที่เพื่อนบ้านใน grid ก็ work ด้วย (parameter plateau) ไม่เอา spike โดดๆ
- HMM regime **fit ใหม่ทุก fold ใน train window เท่านั้น** — fit ทั้ง sample ใช้ได้แค่ plot สำรวจ
- เกณฑ์รับ backtrader validation: OOS Sharpe ต่างจาก vectorbt ไม่เกิน ~20% และ total return เครื่องหมายเดียวกัน — ต่างกว่านั้นให้สอบสวน fill assumption ก่อนเชื่อ

### Cost model (ชุดเดียว ใช้ทั้งสอง engine)
Commission 0.05% flat conservative (แทน IB tiered ~$0.0035/share) + slippage 0.02% ต่อข้าง + ตาราง sensitivity 0×/1×/2× costs

## Meta-model groundwork (M6 — เก็บ "ข้อมูล" ไม่ใช่สร้างโมเดล)

Schema ใน `results/schema.sql` กำหนดตั้งแต่วันนี้ ให้ทุก run M3–M5 เขียนลงเลย:
- `runs` — ทุก backtest run: strategy, params, engine, ช่วง train/test, n_trials, metric ครบชุด
- `regime_labels` — HMM state รายวัน ต่อ model
- `strategy_regime_perf` — performance ของแต่ละ strategy แยกตาม regime state = **training data ของ meta-model ในอนาคต** ("state S ควร deploy strategy X")

Selector เริ่มจาก rule-based (`vol_regime_filter.py` คือตัวแรก) → ML/LLM ทีหลังเมื่อมีข้อมูลพอ

## Milestones

| # | Deliverable | คำสั่งตรวจสอบ |
|---|---|---|
| M0 | Scaffold, git init, config, pyproject | `pip install -e .` + print config |
| M1 | IB downloader (daily+intraday), parquet store, quality checks, 5 symbols | `python -m cfl.scripts.download_daily --symbols SPY,AAPL,MSFT,NVDA,JPM --check` |
| M2 | Aux data (VIX/IV/SKEW) + feature matrix ครบ 25 ตัว | `download_aux` แล้ว `build_features` (เช็ค no-look-ahead mutation test ผ่าน) |
| M3 | Strategy ABC + 4 strategies + vectorbt adapter end-to-end | `run_sweep --strategy momentum --single` |
| M4 | Param sweep + walk-forward + DSR, เขียนลง results.db | `run_walkforward --strategy momentum` |
| M5 | Backtrader re-validation + ตารางเทียบสอง engine | `validate_backtrader --run-id <id>` |
| M6 | HMM regimes + ตาราง strategy×regime perf | `fit_regimes` + SQL query |

หมายเหตุ: M2a (aux data) กับ M3 ทำขนานกันได้หลัง M1 เสร็จ / แต่ละ milestone ≈ 1–3 session

## ความเสี่ยงที่รู้ล่วงหน้า

- vectorbt (free) ผูก numba → lock `requires-python = ">=3.11,<3.12"` จนกว่าจะยืนยัน 3.12 ได้
- backtrader ไม่ maintain แล้วแต่เสถียร — ใช้เป็น validator ไม่ใช่ core จึงรับได้
- Paper account ไม่มี market data subscription → ได้ delayed data — downloader ต้อง label ให้ชัด ห้ามปนกับ real-time เงียบๆ
- Intraday bars ของ IB เป็น filtered data (volume ต่ำกว่าฟีดจริงเล็กน้อย) — รับได้สำหรับวิจัย แต่บันทึกไว้ใน checklist
