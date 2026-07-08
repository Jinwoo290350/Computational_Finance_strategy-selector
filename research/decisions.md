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
