# Decision Log

## 2026-07-08 — เริ่มโปรเจกต์ (M0–M1)

- **Storage = Parquet ต่อ (timeframe, symbol)** ไม่ใช่ SQLite/DuckDB — columnar โหลดเร็ว, ไฟล์ portable, rebuild ทีละไฟล์ได้; SQLite เก็บเฉพาะ `results.db`; DuckDB ใช้ query parquet ตรงๆ ได้ถ้าต้องการ SQL
- **Daily = ADJUSTED_LAST** สำหรับ signal research; refresh เต็มไฟล์เป็นระยะเพราะ IB re-adjust history หลัง corporate action
- **Python lock 3.11** (`requires-python = ">=3.11,<3.12"`) จนกว่าจะยืนยัน numba/vectorbt บน 3.12
- **Cost model**: commission 0.05% + slippage 0.02% ต่อข้าง (conservative-first ตาม precedent ของ QuantAgent backtester) — ชุดเดียวใช้ทั้ง vectorbt/backtrader
- **เกณฑ์รับ backtrader validation** (จะใช้ตอน M5): OOS Sharpe ต่างจาก vectorbt ≤ ~20% และ total return เครื่องหมายเดียวกัน
- **pacing_delay = 2.5s** ต่อ historical request — ปลอดภัยใต้ limit ทั้ง 6/10s และ 60/10min
- **Universe 23 ตัว** พร้อม `added_date` ตั้งแต่วันแรก กัน survivorship bias ตอนขยาย

## 2026-07-08 — M2b + M3

- **Trendline features คำนวณทุก 5 bars แล้ว ffill** (`TREND_STEP=5`, window 63) — optimizer เป็น iterative ถ้าทุก bar จะช้าเกิน; ffill จากอดีตไม่มี look-ahead
- **MACD normalize ด้วย close** (`tech_macd_pct`) ให้เทียบข้าม symbol ได้ใน feature matrix
- **HMM regime ไม่อยู่ใน default feature registry** — ต้อง fit ใน train window ของแต่ละ fold เท่านั้น (จะเพิ่มตอน M4/M6 ใน walkforward)
- **Mutation test** เป็นส่วนหนึ่งของ `build_features` โดย default (ปิดได้ด้วย --skip-lookahead-check)
- ผล sanity run บน SPY 10Y (costs รวม 0.07%/side): momentum Sharpe 0.82 / mean_reversion 0.30 / breakout+vol_filter 0.77 — ตัวเลขระดับ believable ไม่มีอะไร "ดีเกินจริง" = สัญญาณว่า pipeline ไม่มี leak โต้งๆ

## 2026-07-08 — M4 + M5 + M6

- **HMM labeling ใช้ expanding-window predict** (state ณ t จาก Viterbi บนข้อมูลถึง t) — การ predict ทั้ง sequence คือ smoothing = แอบเห็นอนาคต; ยอมช้ากว่าเพื่อความถูกต้อง
- **DSR ใช้ sr_var จาก train-sweep SRs ทุก (fold × combo)** และ n_trials = ขนาด grid — approximation ที่ conservative พอ
- **backtrader replay ใช้ order_target_percent(95%)** กัน reject จาก slippage — vectorbt ใช้ 100% ทำให้ total return ต่าง ~scale แต่ Sharpe แทบไม่ต่าง (วัดแล้ว Δ0.025)
- **ผล M5 cross-check (momentum/SPY)**: vectorbt 0.819 vs backtrader 0.794 → ACCEPTED ใต้เกณฑ์ 20%
- **ผล M6**: regime กระจาย calm 50% / normal 38% / turbulent 12%; grid ชี้ชัด — trend strategies (momentum/breakout) Sharpe 1.5–1.9 ใน calm แต่ติดลบใน turbulent, mean_reversion/QQQ กลับบวก (0.98) ใน turbulent, vol_filter ช่วย momentum รอดใน turbulent (0.27 vs −0.09) = meta-model มีอะไรให้เรียนจริง

## 2026-07-08 — RegimeSelector (strategy ตัวที่ 5, meta-model v1)

- **การเลือกใช้ expanding per-regime mean return ถึง t-1** (cumsum หักวันนี้) + เกณฑ์ "ต้องเคยทำเงินจริงใน regime นี้ (>0) และมีประวัติ ≥ min_obs วัน ไม่งั้นถือเงินสด"
- **base strategies ใช้ param default คงที่** ไม่ sweep — เพื่อให้ n_trials ของ selector = 2 (แค่ min_obs) DSR ไม่โดนเฟ้อ
- **ผล OOS v1 (ซื่อสัตย์):** SPY Sharpe 0.37 / QQQ 0.65 — *แพ้* single strategy ที่ดีสุด (momentum/QQQ 1.02) สาเหตุที่วินิจฉัยได้: (1) สลับ strategy รายวัน → turnover 46/ปี บน SPY โดน cost กัด (2) ประวัติ per-regime สั้น (~1-6 ปี) expanding mean ยัง noisy (3) fold 1 flat ทั้งปีเพราะ regime labels เริ่ม 2019-08 (4) ข้อดีที่เห็น: MaxDD ต่ำกว่า (−18.6% QQQ) และใน grid ตัว selector ติดบวกใน turbulent (0.39 QQQ) ตามที่ตั้งใจ
- **ทางปรับปรุง v2 (ยังไม่ทำ):** hysteresis/min-holding ลด churn, เลือกด้วย per-regime Sharpe แทน mean, rebalance รายเดือน, ให้ selector เลือก "vol_filter(momentum)" เป็น base ด้วย, รอ regime history ยาวขึ้น

## 2026-07-08 — RegimeSelector v2 (per-regime Sharpe + hysteresis)

- **Scoring เปลี่ยนจาก expanding mean → expanding per-regime Sharpe** (cumsum + cumsum² หักวันนี้, variance แบบ population กัน div0) — ให้น้ำหนักความสม่ำเสมอ ไม่ใช่แค่ขนาดกำไร
- **Hysteresis: สลับ "ตัวที่ตาม" ได้ต่อเมื่อถือมาแล้ว ≥ min_hold วัน** (grid 5/21) — walkforward เลือก min_hold=21 เกือบทุก fold = ยืนยันว่า churn คือปัญหาจริงของ v1
- **ผล v1 → v2 (OOS 2019–2025):** SPY Sharpe 0.37→**0.84**, MaxDD −20.7%→**−10.5%**, turnover 47→16, DSR 0.67→0.84, PF 2.87, win rate 68% / QQQ 0.65→0.60 (ทรงเดิม, MaxDD แย่ลงเล็กน้อย)
- **Engine cross-check v2/SPY: ΔSharpe 0.008 → ACCEPTED** (vectorbt 0.840 vs backtrader 0.831)
- **จุดขายจริงของ selector อยู่ในตาราง regime:** เป็นตัวเดียวที่ Sharpe บวกทั้ง calm(1.29)/normal(0.28)/turbulent(**1.09** — สูงสุดในตาราง) — มันไม่ชนะ momentum ใน calm แต่ไม่ตายที่ไหนเลย exposure แค่ 31% = คุณสมบัติที่ต้องการจาก meta-model
- fit_regimes grid ตอนนี้ใช้ run ล่าสุดต่อ (strategy, symbol) — กัน v1/v2 ปนเฉลี่ยกัน

## 2026-07-08 — ทดลอง base ตัวที่ 4: vol_filter(momentum)

เปรียบเทียบ 3 config ของ selector (OOS 2019–2025, walkforward เดิมทุกอย่าง):

| config | SPY Sharpe/DSR | QQQ Sharpe/DSR |
|---|---|---|
| v2: 3 bases (mom, mr, bo) | **0.84 / 0.84** | 0.60 / 0.71 |
| 4 bases (+vf(mom)) — default ปัจจุบัน | 0.67 / 0.74 | 0.66 / 0.78 |
| swap: (vf(mom), mr, bo) | 0.74 / 0.78 | **0.67 / 0.79** |

- **บทเรียน: base ที่ correlate กันสูง (momentum กับ vol_filter(momentum)) ทำให้การเลือกบน train มี noise** — บน SPY คะแนนสองตัวนี้ใกล้กันจน selector สลับไปมาแบบไร้สาระ ผล Sharpe ตก 0.84→0.67
- ไม่มี config ไหน dominate ทั้งสอง symbol — เก็บ default = 4 bases ตามที่ user สั่ง แต่**คำแนะนำ**: ถ้าจะ deploy บน SPY ให้กลับไป 3 bases เดิม (แก้ `default_bases()` บรรทัดเดียว) หรือใช้ swap config; กติกาที่ควรจำ: **bases ของ selector ควร decorrelated กัน**
- ไอเดีย v3 ถ้าจะแก้จริง: penalize คะแนนตาม correlation ระหว่าง base ที่กำลังถือกับตัวท้าชิง (switch เฉพาะเมื่อดีกว่าอย่างมีนัย)

## 2026-12-01 — M7: FX + ทองคำ ระยะสั้น (M15) + MT5 bridge

- **ขอบเขตเปลี่ยน**: โฟกัสเป็น XAUUSD/EURUSD/GBPUSD/USDJPY/AUDUSD บน M15 แยกเป็น `src/cfl/fx/` ไม่แตะ pipeline หุ้นเดิม
- **MT5 > TradingView สำหรับระบบนี้**: MT5 ให้ราคา+spread ของโบรกที่เทรดจริง, MQL5 export ได้, ต่อยอดเป็น EA/Strategy Tester ได้;
  TradingView ไม่มี API ดึงข้อมูล (webhook ต้อง plan เสียเงิน) → ใช้ดูกราฟอย่างเดียว
- **MT5 บน Mac = Wine** → ไลบรารี Python `MetaTrader5` (Windows-only) ใช้ไม่ได้ → Service `CFL_Exporter` เขียน CSV ลง `MQL5/Files`
  (อ่านอย่างเดียว); เวลา server แปลงด้วยกติกา "NY+7" (GMT+2/+3) — มี test
- **ข้อมูล research = Massive free**: spot intraday ย้อน 2 ปี (ปีที่ 3 = NOT_AUTHORIZED), ถึงแค่สิ้นวันก่อนหน้า;
  `limit=50000` นับเป็นนาทีของ base data → chunk 30 วัน + sleep 13 วิ ไม่งั้น paginate แล้วโดน 429
- **Engine ใหม่แบบ trade-by-trade** (ไม่ใช่ vectorbt): long/short + SL/TP ตาม ATR/กรอบ, SL+TP ใน bar เดียว = นับ SL,
  gap → fill ที่ open, ต้นทุน = spread round-trip หักเป็น R; วัดผลเป็น R-multiple (ไม่ขึ้นกับขนาดบัญชี)
- **Walk-forward**: train 6 เดือน → test 2 เดือน, เลือก combo ด้วย t-stat บน train, ไม่มี combo กำไรบน train = ไม่เทรด fold นั้น
- **ผล OOS (ธ.ค. 2024–พ.ย. 2026, หัก spread)**: *ไม่มีกลยุทธ์ไหนผ่านเกณฑ์ multiple-testing* (t > 2.07 จาก 30 การทดสอบ)
  ดีสุด: EURUSD supertrend t=1.29 (+0.09R/ไม้, 344 ไม้), XAUUSD supertrend t=1.21 (+0.11R), XAUUSD ny_orb +0.06R, asian_breakout +0.05R
  แย่สุด: mean-reversion ติดลบทุกคู่ (−0.12 ถึง −0.18R), donchian บน EURUSD −0.30R — ระยะสั้น M15 หลังหัก spread แทบไม่มี edge
- **ผลต่อตัวตัดสิน**: กลยุทธ์ที่บวกแต่ไม่ผ่านเกณฑ์สถิติ → 🟡 (demo/lot ครึ่ง) ไม่ใช่ 🟢 — คุณค่าหลักของระบบตอนนี้คือ "บอกว่าเมื่อไหร่ไม่ควรเล่น"
  (นอก session, ใกล้ข่าว High, rollover, range/spread ต่ำ, วิ่งเกิน ADR)

## 2026-12-26 — M8: Vibe Trading Agent (Claude + tools ของ lab)

- **รูปแบบ**: คุยภาษาคนใน terminal → Claude (claude-opus-5-5, adaptive thinking, effort medium) เรียก tools → สรุปไทย
- **Messages API + manual loop** (ไม่ใช่ tool runner/Managed Agents): tools ทั้งหมดรันบนเครื่อง (ไฟล์ MT5, parquet, engine)
  และ order ต้องหยุดรอคนกดยืนยันกลาง loop — manual loop คุมจุดนี้ได้ตรงที่สุด
- **ความปลอดภัยอยู่ในโค้ด ไม่ใช่ใน prompt**: RiskGuard ตรวจทุก order (เพดานเสี่ยง/จำนวนไม้/ขาดทุนวัน/RR/ตลาดปิด/advisor NO)
  แล้วค่อยขออนุมัติ; ปฏิเสธ = คืนเหตุผลให้ agent อธิบาย ไม่ส่งซ้ำเอง
- **paper only** รอบนี้ — CFL_Exporter ยังอ่านอย่างเดียว; ขั้นต่อไปถ้าต้องการ: EA ฝั่ง MT5 รับคำสั่งผ่านไฟล์ บัญชี demo ก่อน
- **ภาษากฎแทนการให้ AI เขียน Python**: ast whitelist → ปลอดภัย + บังคับ causal (ไม่มีฟังก์ชันมองอนาคต) + backtest ได้ทันที
- **กัน data mining**: นับจำนวน backtest ใน session → เกณฑ์ t = max(2, E[max t ของ N ตัวที่ไม่มี edge])

### M8 v2 — ปรับ flow ตามงานวิจัย (2026-12-26, รายละเอียด research/agent_trading_research.md)
- Profit Mirage / "Earn Beta, Not Alpha": LLM จำประวัติได้ → backtest ที่ให้ LLM ตัดสินดูดีเกินจริง → lab ให้ LLM แปลงไอเดียเป็นกฎ
  แต่ไม่ให้ตัดสินใน backtest; การตัดสินใจของ agent วัดได้แบบ forward บน paper เท่านั้น (scorecard เทียบ baseline สุ่มทิศ)
- TradingAgents → ย่อเหลือ proposer + critic อิสระ (เรียก Claude แยก ไม่เห็นแชท, structured output, effort low) + RiskGuard + คน;
  critic แนะนำอย่างเดียวเป็น default (`critic.block_on_reject`)
- AlphaAgent → ต้องมี hypothesis, complexity ≤ 40 AST nodes, similarity กับกฎที่เคยลอง (Jaccard ของ token AST) ≥ 0.7 = เตือนจูนซ้ำ,
  เกณฑ์ t นับไอเดียจาก journal ทั้งหมด (ไม่ใช่แค่ใน session)
- FinMem/FinAgent/FinCon → ไม้ที่ปิดเก็บแผนไว้ทบทวน, บทเรียน `lesson`, กฎถาวร `rule` (บันทึกเมื่อผู้ใช้ตกลง) ป้อนให้ทั้ง agent และ critic

### M8 v3 — focus XAUUSD + regime + instrument profile (2026-12-26)
- **เลือก XAUUSD เป็นคู่หลักด้วยเหตุผลเชิงโครงสร้าง ไม่ใช่เพราะกำไรอดีต**: spread/ATR M15 = 5% (FX 11–17%), กลยุทธ์ OOS บวก 3/6,
  ผลรวม OOS +6.4R (คู่อื่นติดลบทั้งหมด) — แต่ไม่มีอะไรผ่าน t > 2.07; GBPUSD/AUDUSD (ต้นทุนสูงสุด, ไม่มีกลยุทธ์บวก) = holdout
- **holdout**: ห้ามหาไอเดีย/ห้ามเทรด; rule ต้องเคยทดสอบบนคู่ไม่ใช่ holdout (similarity ≥ 0.95) ก่อน, เช็กซ้ำ = เตือน
- **regime แบบกฎแทน HMM**: ข้อมูลรายวัน ~500 วันน้อยเกินสำหรับ HMM ที่ fit แยก fold; ER(10) ≥ 0.30 = เทรนด์, ATR(14) percentile 250 วัน
  แบ่ง 33/67; วันที่ยังไม่ปิด (17:00 NY) ไม่ถูกใช้ — มี mutation test
- **ผล OOS แยก regime (XAUUSD)**: ny_orb trend_up +0.31R (n=94, t=2.14) vs trend_down −0.35R (n=48, t=−1.99);
  asian_breakout vol low +0.40R (n=39, t=1.98) vs vol high −0.38R — *ยังไม่มีช่องไหนผ่านเกณฑ์ t > 2.61* (แบ่ง 127 ช่อง)
  → ใช้เป็นตัวกรอง "ไม่เล่น" ก่อน; ถ้าจะใช้เป็นตัวเลือกจริง ต้องรอข้อมูลเพิ่มหรือยืนยันแบบ forward
- MT5 ยังไม่ส่ง CSV → spread ในโปรไฟล์ยังเป็นค่า config; เปิด CFL_Exporter แล้วจะสลับเป็น spread จริงรายชั่วโมงเอง

## 2026-12-26 — M9: บอทกฎ (ไม่ใช้ LLM) + สะพาน MT5 สำหรับบัญชี demo

- **ทำไมไม่ใช้ LLM ในลูปบอท**: ผู้ใช้ต้องการฟรีก่อน + งานวิจัย (research/agent_trading_research.md) ชี้ว่า edge มาจากกฎ ไม่ใช่ LLM;
  Anthropic API ไม่มี free tier (รายงานว่าเครดิตบัญชีใหม่ถูกยกเลิก ~ธ.ค. 2026, ยังไม่ได้ยืนยันจากหน้า pricing)
  → LLM ใช้ตอนคุย/วิเคราะห์ผ่าน Claude Code (subscription) แทน
- **สะพาน MT5 = ไฟล์ + EA** (เหตุผลเดียวกับ exporter: Python MetaTrader5 ใช้บน Wine ไม่ได้); EA compile ผ่าน 0 errors
- **demo-only สองชั้น**: EA ปฏิเสธ OPEN เมื่อ ACCOUNT_TRADE_MODE ≠ DEMO (เปลี่ยนได้แค่แก้ source), Python เช็กก่อนส่ง
- **ความปลอดภัยการสื่อสาร**: คำสั่งเขียนแบบ atomic (tmp → rename), EA ลบคำสั่งก่อนทำ (restart ไม่ส่งซ้ำ),
  timeout ที่ EA ยังไม่หยิบ = ยกเลิกได้, หยิบแล้วไม่ตอบ = แจ้งให้เช็กใน MT5 ก่อนส่งใหม่; ไฟล์ account เก่ากว่า 30 วิ = ไม่ส่ง
- **lot ตาม spec โบรก** (tick value/step/min) แทน pip value มาตรฐาน — contract size ทองต่างกันได้แต่ละโบรก
- **RiskGuard เพิ่ม**: ความเสี่ยงรวมทิศ USD เดียวกัน ≤ 1% และห้ามเปิดคู่เดียวกันซ้อน
- สถานะตอนสร้าง (26 ธ.ค., ตลาดปิด): auto เลือก asian_breakout บน XAUUSD ตัวเดียว; regime ปัจจุบัน trend_down ซึ่ง OOS ของ
  asian_breakout = −0.20R (n=31) → regime filter จะข้าม — คาดว่าบอทจะเทรดน้อยมากจนกว่า regime เปลี่ยน

## 2026-12-26 — M10: ตัวเลือกกลยุทธ์ตาม regime + แหล่ง history ยาว

- **ไม่เขียน Rust**: engine 1 รอบบนทอง 47k แท่ง = 0.02 วิ, walk-forward ทุกกลยุทธ์บนทอง = 1.6 วิ; บอทตัดสินใจทุก 15 นาที
  → คอขวดคือปริมาณข้อมูล/สถิติ ไม่ใช่ความเร็ว (ถ้าวันหนึ่งช้าจริงใช้ numba ที่ engine)
- **ตัวเลือก**: empirical-Bayes shrinkage สองชั้น (k = 50 ไม้เทียม), คะแนน = เฉลี่ยช่อง trend กับ vol ของ regime ตอนนี้,
  walk-forward 3 เดือน/fold ใช้เฉพาะไม้ที่ปิดก่อนเริ่ม fold; ด่าน: ชนะ positive ≥ 0.01R/ไม้, t > 1, n ≥ 200
- **ผลบนข้อมูล Massive 2 ปี (5 คู่, 3,439 ไม้ใน fold ทดสอบ)**: all −0.064R/ไม้ (t −2.96), positive −0.023R (t −0.56),
  selector −0.051R (t −1.31) → **ไม่ผ่านด่าน**; ลอง k = 25/50/100 แล้วไม่มีค่าไหนชนะ positive (นับเป็นการทดสอบ 3 ครั้ง)
  → บอทยังใช้ auto; ตัวเลือกบนข้อมูลจำลองที่มี edge จริงหาเจอ (+0.37R) และผ่านด่าน — กลไกใช้ได้ ขาดแค่ข้อมูล
- **Dukascopy**: format ยืนยันแล้ว (LZMA, >5i f, point XAU/JPY 1e-3) แต่ datafeed ตอบ 429 หลัง ~10 ไฟล์ แล้วช้าเป็น ~20 วิ/ไฟล์
  + SSL handshake timeout — 26k ไฟล์ = หลายวัน → หยุด, เก็บตัวโหลด (resume + ข้ามวันที่ 5xx) ไว้เติมช่วงสั้น
- **ทางหลักของ history ยาว = MT5**: CFL_Exporter เพิ่ม `InpHistoryBars` export ครั้งเดียว → `cfl_<SYM>_M15_hist.csv`, `research.source: mt5`
  (ราคาโบรกที่เทรดจริง + spread รายแท่ง); ต้องเทียบกับ Massive ก่อน (`duka_check mt5`)

## 2026-12-26 — M11: MCP server ให้ Claude Code เป็น agent (ฟรีภายใต้ subscription)

- ผู้ใช้รัน MT5 ไม่ได้ตอนนี้ + ต้องการฟรี → ห่อ Toolbox เป็น MCP (low-level Server ของ mcp 2.4, stdio); broker = paper
- **ยืนยัน order 2 ขั้น**: เดิม approve ถามใน terminal — ใน MCP ไม่มี terminal จึงให้ tool คืน needs_confirmation + token,
  ส่งจริงด้วย confirm_order หลังผู้ใช้ยืนยันในแชท; confirm คำนวณราคา/RiskGuard ใหม่ทั้งหมด, token ใช้ครั้งเดียว อายุ 5 นาที
  + Claude Code ถามสิทธิ์ tool อีกชั้น (annotations: read_only / destructive)
- critic อัตโนมัติปิด (ต้องใช้ API) → instructions ของ server สั่งให้ Claude เขียนฝั่งค้านเองจากข้อเท็จจริงใน tools

## 2026-12-26 — M9.1: governor + ทบทวนอัตโนมัติ (ไอเดียจาก reel "trading agent office" ของ rickrickycoding)

- **เอามา**: เพดานการเปลี่ยนวงเงินต่อวัน (reel: CEO agent ปรับ margin ≤ 20%/วัน) → governor ของเรา *ลดทันที* ตาม drawdown
  แต่ *เพิ่มกลับ* ≤ 20%/วัน, วันที่เพิ่งลดห้ามเพิ่ม, ปัดลงเสมอ, ไม่เกิน max_risk_pct; ไม่ปรับตามชนะติดกัน (= ไล่ noise)
- **เอามาแบบปรับ**: บทเรียนหลังทุกไม้ → บันทึกตัวเลขอัตโนมัติ (R จริง vs คาด, regime, exit, slippage) สะสมเป็น live-vs-OOS
- **ไม่เอา**: อ่าน 5 บทเรียนล่าสุดก่อนทุกการตัดสินใจ — ผลไม้เดี่ยวส่วนใหญ่คือความแปรปรวน (สอดคล้อง research/agent_trading_research.md)
- reel ไม่มีตัวเลขผลตอบแทน และแจกลิงก์ผ่านคอมเมนต์ "OFFICE" — ไม่ได้ตรวจสอบปลายทาง
- แก้ test ที่เคยเขียน state ลง data/agent/ จริง (governor.json + journal จาก smoke test MCP) — ลบแล้ว, tests ใช้ tmp_path

## 2026-12-30 — kill tests + ทดสอบข้ามตลาด: กลยุทธ์บอทใช้ได้กับทองเท่านั้น

- เพิ่ม kill tests (`src/cfl/fx/robustness.py`, `python -m cfl.scripts.kill_tests`) — ทุก backtest ต้องรอด
  เข้าช้า 1–2 แท่ง / ต้นทุน×2 / ตัดไม้กำไรสูงสุด 5% / sign-flip p ≤ 0.05 / ครึ่ง-ไตรมาส / กระจุกตัว / exit grid / mean−SE
- ทองทั้ง 3 กลยุทธ์ที่บอทเทรดรอด 10–11/11 ข้อ แต่ยังไม่มีตัวไหนผ่าน sign-flip ในช่วง 2025+ → เทรด paper ต่อเป็น forward test
- เอากลยุทธ์ชุดเดียวกันไปลอง EURUSD และ USDJPY (ข้อมูล 2024-12 → 2026-11, ไม่จูนอะไร; กลยุทธ์ในเครื่องแปลง SL ขั้นต่ำ
  $10 ของทองเป็น 0.25% ของราคา, กำหนดก่อนรัน):
  - กฎ EMA: EURUSD −0.067R/ไม้ (0/11), USDJPY −0.242R/ไม้ t −3.3 (0/11)
  - กลยุทธ์ในเครื่อง: EURUSD ติดลบทั้งคู่ (≤1/11), USDJPY ดีสุด +0.090R/ไม้ แต่ตก drop_top5 / sign-flip / กำไรกระจุกใน 2026Q1 (8/11)
  - **ไม่เพิ่มคู่ไหนเข้าบอท** — สอดคล้องกับเหตุผลเดิมที่เลือกทอง (spread ทองเล็กเทียบ ATR) และบอกว่า edge (ถ้ามี) เป็นของทองเฉพาะ
  - USDJPY ที่ EMA ติดลบแรง ห้ามเอาไปกลับทิศเป็นกลยุทธ์ใหม่จากผลนี้ — เป็นการ data mining; ถ้าจะลองต้องตั้งสมมติฐานใหม่และทดสอบบนข้อมูลอื่น
- จำนวนการทดสอบเพิ่มอีก 6 ครั้ง (3 กลยุทธ์ × 2 คู่) — นับรวมในเกณฑ์ multiple testing

## 2026-12-31 — บอทให้กลยุทธ์ซ้อนกันในคู่เดียวกันได้ + ตามสัญญาณบนแท่งที่มาเป็นก้อน

- คืน 30 ธ.ค. EMA ให้สัญญาณ SELL ตอนไม้ A เปิดอยู่ → `allow_same_symbol: false` บล็อก; backtest ไม้นั้น +1.97R
  ผลรวม t 2.33 ของ 3 กลยุทธ์คิดแบบเทรดอิสระต่อกัน การบล็อกทำให้ forward test วัดคนละอย่างกับที่ทดสอบ
  → เปิด `allow_same_symbol: true`, `max_usd_direction_risk_pct` 1.0 → 1.5 (3 ไม้ทองทิศเดียวกัน),
  `max_trades_per_day` 3 → 6 (backtest รวมสูงสุด 4 ไม้/วัน, 2 วันใน ~2 ปี; เปิดพร้อมกันสูงสุด 3)
  กลยุทธ์เดียวกันยังถือได้ทีละไม้เหมือน engine
- Yahoo GC=F ช่วง ~23:30–10:30 น. ส่งแท่ง :15/:30 มาพร้อมกันชั่วโมงละก้อน — บอทเดิมดูแค่แท่งสุดท้าย
  → ตรวจกติกาออกทุกแท่งใหม่ และถ้าสัญญาณอยู่กลางก้อน (backtest เข้าแล้วยังถือ) ตามเข้าที่ราคาตอนนี้
  ด้วย SL/TP ระดับเดียวกับ backtest ช้าได้ไม่เกิน `catchup_max_bars: 4`
- replay คืน 30 ธ.ค. ตามเวลาแท่งมาจริง: A +0.26R (live +0.35R), EMA +2.00R — ได้ทั้งสองไม้

## 2027-01-02 — ลองกลยุทธ์ชุดเดิมบน Nasdaq 100 (USTEC): ไม่ผ่าน ไม่เพิ่มเข้าบอท

- ข้อมูล: QQQ M15 จาก Massive (free tier ย้อน ~2 ปี, 2025-01 → 2026-12, 04:00–20:00 ET) × 41.1 = ระดับ NDX
  (เทียบ I:NDX 2 วัน: 41.11 / 41.09) — ไม่มีช่วงกลางคืนแบบ CFD ที่เทรด ~23 ชม.
  Dukascopy (USATECHIDXUSD) ช้าเกิน ~1 นาที/วันจาก timeout/503 เลยไม่ใช้
- spread 2 และ 3 จุด (5–7.5% ของแท่ง M15 เฉลี่ย ~40 จุด) ไม่จูนอะไร
  - กฎ EMA: +0.037R/ไม้ n=276 t 0.43, ครึ่งแรกติดลบ กำไรกระจุก (3/11 ที่ spread 2, 2/11 ที่ spread 3)
  - กลยุทธ์ในเครื่อง A −0.10R t −1.4 (0/11), B −0.05R (0/11)
  - คลัง walk-forward: ny_orb / bb_reversion / ema_pullback ติดลบทั้งหมด; asian_breakout / donchian / supertrend
    ไม่มีไม้ OOS (ไม่มีช่วงเทรนไหนบวกพอจะเลือก param)
- จำนวนการทดสอบเพิ่มอีก 9 ตัว (ต่อ spread) — นับรวมในเกณฑ์ multiple testing
