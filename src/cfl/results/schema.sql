-- ทุก backtest run (vectorbt walkforward / backtrader validation / full-sample sweep)
CREATE TABLE IF NOT EXISTS runs (
  run_id        TEXT PRIMARY KEY,
  ts            TEXT NOT NULL,          -- เวลาบันทึก (UTC ISO)
  strategy      TEXT NOT NULL,
  symbol        TEXT NOT NULL,
  timeframe     TEXT NOT NULL DEFAULT '1 day',
  engine        TEXT NOT NULL,          -- 'vectorbt' | 'backtrader'
  mode          TEXT NOT NULL,          -- 'walkforward' | 'full_sample' | 'replay'
  params_json   TEXT,                   -- params ที่ถูกเลือก (walkforward: ต่อ fold)
  n_trials      INTEGER,                -- จำนวน combo ที่ลอง — จำเป็นสำหรับ DSR
  train_bars    INTEGER,
  test_bars     INTEGER,
  oos_start     TEXT,
  oos_end       TEXT,
  sharpe        REAL, sortino REAL, max_dd REAL, calmar REAL, cagr REAL,
  win_rate      REAL, profit_factor REAL, turnover REAL, exposure REAL,
  n_trades      INTEGER,
  dsr           REAL,                   -- Deflated Sharpe Ratio (prob ที่ SR จริง > 0)
  returns_path  TEXT,                   -- parquet ของ OOS daily returns
  signal_path   TEXT                    -- parquet ของ OOS signal (สำหรับ backtrader replay)
);

-- HMM state รายวัน (fit แบบ walk-forward เท่านั้น)
CREATE TABLE IF NOT EXISTS regime_labels (
  date       TEXT NOT NULL,
  model_id   TEXT NOT NULL,
  state      INTEGER NOT NULL,          -- เรียงตาม vol: 0=สงบสุด ... n-1=ผันผวนสุด
  proba_json TEXT,
  PRIMARY KEY (date, model_id)
);

-- training data ของ meta-model ในอนาคต: strategy ไหน work ใน regime ไหน
CREATE TABLE IF NOT EXISTS strategy_regime_perf (
  run_id     TEXT NOT NULL REFERENCES runs(run_id),
  model_id   TEXT NOT NULL,
  state      INTEGER NOT NULL,
  n_days     INTEGER,
  ann_return REAL,
  sharpe     REAL,
  max_dd     REAL,
  hit_rate   REAL,
  PRIMARY KEY (run_id, model_id, state)
);
