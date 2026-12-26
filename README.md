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

## FX & ทองคำ ระยะสั้น (M7)

XAUUSD, EURUSD, GBPUSD, USDJPY, AUDUSD บน M15 — ตั้งค่าที่ [config/fx.yaml](config/fx.yaml)

```bash
python -m cfl.scripts.fx_download            # Massive M15 ย้อนหลัง 2 ปี (~25 นาที, free tier 5 calls/นาที)
python -m cfl.scripts.fx_research            # walk-forward 6 กลยุทธ์ × 5 คู่ → leaderboard
python -m cfl.scripts.fx_now --balance 1000  # ตอนนี้ session ไหน + แต่ละคู่ เล่น/ระวัง/ไม่เล่น + setup + lot
streamlit run app.py                         # หน้า "FX Gold" ในเมนูซ้าย
```

- **ข้อมูล**: Massive = history (ถึงเมื่อวาน) สำหรับ research · MT5 = ราคาโบรกจริงแบบสด ·
  Yahoo = fallback ราคาสดเมื่อ MT5 ปิด (ทองใช้ GC=F ปรับ basis เข้าระดับ spot)
- **MT5 บน Mac**: ไลบรารี Python `MetaTrader5` ใช้ได้แค่ Windows → ใช้ Service
  [mt5/CFL_Exporter.mq5](mt5/CFL_Exporter.mq5) เขียน CSV ลง `MQL5/Files` แทน (อ่านอย่างเดียว ไม่ส่ง order)
  เปิดใช้: Navigator → Services → CFL_Exporter → Add service → Start
- **เวลา**: sessions คำนวณจากเวลาท้องถิ่นแต่ละเมือง (DST อัตโนมัติ) แสดงเป็นเวลาไทย
- **ข่าว**: ปฏิทินสัปดาห์นี้จาก ForexFactory — ระบบล็อกไม่ให้เข้า 30 นาทีก่อน–15 นาทีหลังข่าว High

## Vibe Trading Agent (M8)

คุยกับ Claude เป็นภาษาคนเหมือน vibe coding — agent เรียก tools ของ lab เอง (อ่านตลาด, backtest ไอเดีย, คำนวณ lot,
ส่ง order เข้าบัญชี **paper**) โดยทุก order ผ่าน RiskGuard ในโค้ดและต้องกด `y` ใน terminal ก่อน

```bash
pip install -e ".[agent]"
ant auth login                                # หรือใส่ ANTHROPIC_API_KEY ใน .env
python -m cfl.scripts.vibe                    # โหมดคุย (/account /journal /reset /effort high /quit)
python -m cfl.scripts.vibe --once "ทองตอนนี้น่าเล่นไหม"
```

ตัวอย่างที่พิมพ์ได้: "ตอนนี้ตลาดเป็นไง" · "ลองไอเดีย buy ตอน EMA20 ตัดขึ้น EMA50 ช่วงลอนดอนกับ EURUSD" ·
"เทียบกับไม่มี filter เวลา" · "sell ทองให้หน่อย เสี่ยง 0.5% SL เหนือ swing high" · "พอร์ตเป็นไงบ้าง"

- **Tools** ([src/cfl/agent/tools.py](src/cfl/agent/tools.py)): market_overview (advisor M7), price_action, leaderboard,
  strategies, backtest (คลังเดิม หรือ *ภาษากฎ*), position_size, paper_account, place/close_paper_position, journal
- **ภาษากฎ** ([rules.py](src/cfl/agent/rules.py)): agent แปลงไอเดียเป็น expr เช่น `crossover(ema20, ema50) and rsi > 50 and hour_ldn >= 8`
  — parse ด้วย ast whitelist (ไม่ใช้ eval), มองย้อนหลังอย่างเดียว (มี mutation test), รันผ่าน engine เดียวกับ research
- **ซื่อสัตย์**: ผล backtest มีครึ่งแรก/ครึ่งหลัง/120 วัน + เกณฑ์ t ที่สูงขึ้นตามจำนวนไอเดียที่ลองใน session
- **ราวกันตก** ([config/agent.yaml](config/agent.yaml)): เสี่ยง ≤1%/ไม้, ≤3 ไม้, ขาดทุนวัน ≤3%, RR ≥1, ตลาดปิด = ห้าม,
  advisor "ไม่เล่น" = ห้าม (เว้นมี override_reason + คนอนุมัติ)
- บัญชี paper + journal อยู่ `data/agent/` (gitignored) — journal ข้าม session ให้ agent จำบทเรียนเดิม
- **Flow v2** (จากงานวิจัยใน [research/agent_trading_research.md](research/agent_trading_research.md)):
  ทบทวนไม้ค้าง → วิเคราะห์ → ไอเดียต้องมี hypothesis (คุมความซับซ้อน + เตือนเมื่อจูนไอเดียเดิม, นับไอเดียข้าม session)
  → แผนต้องมี bull/bear/invalidation → RiskGuard → **critic อิสระ** (Claude อีกครั้งที่ไม่เห็นแชท) → คุณกด y
  → ปิดไม้แล้วทบทวนลง journal (`lesson` / `rule`) + scorecard เทียบ baseline สุ่มทิศ (`/reviews`)
- **Focus + ความรู้จากข้อมูล** (M8 v3): XAUUSD = คู่หลัก, GBPUSD/AUDUSD = holdout (ห้ามหาไอเดีย/ห้ามเทรด ใช้ยืนยันไอเดียเท่านั้น)
  ตั้งใน `focus` ของ config/agent.yaml · `regime_now` = regime รายวัน (efficiency ratio × ATR percentile, [src/cfl/fx/regime.py](src/cfl/fx/regime.py))
  + ผล OOS ของแต่ละกลยุทธ์ใน regime เดียวกัน พร้อมเกณฑ์ t · `instrument_profile` = ต้นทุน/range รายชั่วโมง, ADR, correlation
  ([src/cfl/fx/profile.py](src/cfl/fx/profile.py)) — critic ได้ข้อมูลเหล่านี้ด้วย

## บอทกฎบนบัญชี demo (M9)

บอทไม่ใช้ LLM (ฟรี): เอาสัญญาณจากคลังกลยุทธ์ → กรอง regime → RiskGuard ชุดเดียวกับ agent → ส่ง order ผ่าน EA
SL/TP วางที่โบรกตั้งแต่เปิดไม้ — บอท/คอมดับ ไม้ก็ยังมี SL · **EA และ Python ปฏิเสธบัญชีที่ไม่ใช่ DEMO ทั้งคู่**

ตั้งค่า IUX demo (MT5 บน Mac ตัวเดิม):
1. สมัครบัญชี demo กับ IUX เอง แล้วใน MT5: File → Login to Trade Account → ใส่ login + รหัส + เลือก server demo ของ IUX
2. Navigator → Services → **CFL_Exporter** → Start (ราคา M15 + quotes; แนะนำตั้ง `InpBarsEverySec` = 15)
3. Navigator → Expert Advisors → **CFL_Trader** → ลากวางบนกราฟไหนก็ได้ → แท็บ Common ติ๊ก Allow Algo Trading → กดปุ่ม **Algo Trading** บน toolbar
   (ไฟล์ .mq5/.ex5 compile ไว้ใน MQL5/Experts แล้ว — ถ้าแก้ source ให้ compile ใหม่ใน MetaEditor)
4. เช็กความพร้อม (ไม่ส่ง order):
   ```bash
   python -m cfl.scripts.bot --broker mt5 --check
   ```
   ดู: trade mode = DEMO, เวลา server ตรงกับ `mt5_server_tz` ใน config/fx.yaml, ชื่อ symbol ของ IUX, spread จริงเทียบ config
5. รัน (ให้ Mac ไม่หลับ):
   ```bash
   caffeinate -i python -m cfl.scripts.bot --broker mt5
   ```
   หยุดเปิดไม้ใหม่: `touch data/agent/STOP` · ปิดบอท: Ctrl-C · ปรับคู่/กลยุทธ์/ความเสี่ยงที่ `bot:` ใน config/agent.yaml

- **เลือกกลยุทธ์ (`strategies: auto`)**: ตัวที่ OOS > 0 และช่วงล่าสุด > 0 (เกณฑ์เดียวกับ advisor) — ตอนนี้บน XAUUSD เหลือ asian_breakout ตัวเดียว
- **regime filter**: ข้ามกลยุทธ์ที่ผล OOS ใน regime ปัจจุบันติดลบ (n ≥ 30) → บางช่วงบอทจะไม่เทรดเลย ซึ่งเป็นพฤติกรรมที่ตั้งใจ
- **ปิดไม้ตามกติกากลยุทธ์**: max_bars / ปิดตาม session / ก่อนปิดตลาดศุกร์ — เหมือน engine backtest
- **ทบทวนอัตโนมัติ** (ไม่ใช้ LLM): ปิดไม้แล้วบันทึก R จริง vs R ที่คาดจาก OOS, regime ตอนเข้า, เหตุผลที่ปิด, slippage →
  `trade_reviews` มี `bot_live_vs_oos` ต่อกลยุทธ์ (t < −2 ที่ n ≥ 30 = ของจริงแย่กว่า backtest อย่างมีนัย)
- **governor** ([src/cfl/agent/governor.py](src/cfl/agent/governor.py)): ความเสี่ยงต่อไม้ลดทันทีตาม drawdown
  (≥5% → ครึ่ง, ≥10% → หนึ่งในสี่, ≥15% → หยุดเปิดไม้ใหม่) แล้วเพิ่มกลับได้วันละ ≤ 20% ไม่เกินเพดาน RiskGuard
- **โปรโตคอลไฟล์** ([mt5/CFL_Trader.mq5](mt5/CFL_Trader.mq5) ↔ [src/cfl/agent/mt5_broker.py](src/cfl/agent/mt5_broker.py)):
  `cfl_cmd_<id>.cmd` → `cfl_res_<id>.csv`, EA เขียน account/positions/specs/deals ทุก 2 วิ; lot คิดจาก tick value ของโบรกจริง

## ตัวเลือกกลยุทธ์ตาม regime + history ยาว (M10)

ตัวเลือก ([src/cfl/fx/selector.py](src/cfl/fx/selector.py)) ให้คะแนนแต่ละกลยุทธ์ใน regime ปัจจุบันแบบ shrinkage
(ช่องที่ไม้น้อยถูกดึงเข้าหาค่าเฉลี่ยของกลยุทธ์ ซึ่งถูกดึงเข้าหา 0 อีกชั้น) และ **ต้องผ่านด่าน walk-forward ของตัวเองก่อน**
(ชนะ "เล่นทุกกลยุทธ์ที่บวก" ≥ 0.01R/ไม้, t > 1, ไม้ ≥ 200) บอทถึงจะใช้ `strategies: selector` — ไม่ผ่าน = ถอยไป auto

```bash
python -m cfl.scripts.fx_selector                  # walk-forward ตัวเลือก vs baseline + ผ่านด่านไหม + เล่นอะไรตอนนี้
```

history ยาว (ข้อมูล 2 ปีน้อยเกินสำหรับตัวเลือก) — ทางหลักคือ MT5:
1. MT5: Tools → Options → Charts → Max bars in chart = Unlimited
2. Service CFL_Exporter → ตั้ง `InpHistoryBars` = 700000 (≈ 20 ปี M15 ถ้าโบรกมี) → Start → ได้ `cfl_<SYM>_M15_hist.csv`
3. ตรวจ + รันใหม่:
   ```bash
   python -m cfl.scripts.duka_check mt5
   python -m cfl.scripts.fx_research --source mt5
   python -m cfl.scripts.fx_selector --source mt5
   ```
   ผ่านแล้วค่อยเปลี่ยน `research.source: mt5` ใน config/fx.yaml
- สำรอง: `python -m cfl.scripts.duka_download` (Dukascopy ฟรีแต่จำกัดความถี่หนัก ~20 วิ/ไฟล์ — ใช้เติมช่วงสั้นๆ)

## คุยกับ lab ผ่าน Claude Code (MCP, ไม่มีค่า API เพิ่ม)

`.mcp.json` ลงทะเบียน server `cfl-lab` ([src/cfl/mcp_server.py](src/cfl/mcp_server.py)) — tools ชุดเดียวกับ Vibe agent
(market_overview, regime_now, instrument_profile, backtest, trade_reviews, …) ใช้ผ่าน subscription ของ Claude Code
- เปิด session ใหม่ในโปรเจกต์นี้ → อนุมัติ server `cfl-lab` ครั้งแรก → พิมพ์คุยได้เลย เช่น "ทองตอนนี้เป็นไง regime อะไร"
- **order ยืนยัน 2 ขั้น**: `place_paper_order` คืน card + token → Claude ต้องรอคุณพิมพ์ยืนยัน → `confirm_order` (ตรวจ RiskGuard ซ้ำ, token อายุ 5 นาที)
  แนะนำ **อย่าตั้ง auto-allow ให้ `confirm_order`** เพื่อให้ Claude Code ถามสิทธิ์อีกชั้น
- broker ตาม `broker:` ใน config/agent.yaml (paper ตอนนี้); critic อัตโนมัติปิดใน MCP — Claude เขียนฝั่งค้านเองตาม instructions ของ server

## Tests

```bash
pip install -e ".[dev]"
pytest            # ~8 วิ ไม่ต้องมี TWS/ข้อมูลจริง — ใช้ synthetic data ทั้งหมด
```

ครอบ: metrics + Deflated Sharpe (คุณสมบัติ "ลองเยอะ = DSR ลด"), signal contract ทุก strategy,
look-ahead guard (features + strategies), execution lag t→t+1, walk-forward mechanics,
parquet upsert/dedupe, quality checks — รันก่อน commit ทุกครั้งที่แก้โค้ด core
