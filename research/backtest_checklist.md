# Backtest ที่ถูกต้องต้องมีอะไรบ้าง — Checklist พร้อม Sources

> เอกสารวิจัยประกอบ [PLAN.md](../PLAN.md) — ทุกข้อมี source อ้างอิง และระบุว่าระบบเราจัดการอย่างไร
> อัปเดตทุก milestone: ติ๊ก ✅ เมื่อ implement + verify แล้ว

## 1. Survivorship bias — ✅ (universe.yaml บันทึก added_date ทุกตัวแล้ว)

**ปัญหา:** ถ้า backtest ด้วยรายชื่อหุ้น "ปัจจุบัน" ย้อนหลัง 10 ปี = เลือกเฉพาะผู้รอดชีวิต ผลจะสวยเกินจริงอัตโนมัติ (หุ้นที่ล้ม/ถูกถอดหายไปจาก sample)

**เราจัดการ:** `config/universe.yaml` บันทึก `added_date` ของทุก symbol ตั้งแต่วันแรก — ตอนวิเคราะห์ย้อนหลังจะตัดหุ้นที่เพิ่งเพิ่มออกจากช่วงก่อน added_date ได้ และเริ่มจาก mega caps + ETF (SPY/QQQ/IWM) ที่ bias ต่ำสุด

**Sources:**
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley — Ch. 11 "The Dangers of Backtesting"
- Bailey, Borwein, López de Prado, Zhu (2014). "Pseudo-Mathematics and Financial Charlatanism". *Notices of the AMS* 61(5) — https://www.ams.org/notices/201405/rnoti-p458.pdf

## 2. Look-ahead bias — ✅ (signal-t→trade-t+1 บังคับใน vbt_adapter; mutation test ใน features/base.py ผ่านกับข้อมูลจริง)

**ปัญหา:** signal ณ วัน t ที่แอบใช้ข้อมูลอนาคต (เช่น ใช้ close ของวัน t ตัดสินใจแล้ว "ซื้อที่ open ของวัน t เอง", หรือ normalize feature ด้วยสถิติทั้ง dataset)

**เราจัดการ:**
- Convention บังคับใน `strategies/base.py`: signal ณ t ใช้ข้อมูลถึง close ของ t → adapter เลื่อน execution ไป **open ของ t+1** เสมอ
- Feature ทุกตัว forward-fill จากอดีตเท่านั้น ห้าม backfill
- Mutation test ใน M2: แก้ข้อมูลอนาคตแล้ว assert ว่า feature ณ t ไม่เปลี่ยน
- HMM regime fit เฉพาะ train window ของแต่ละ fold (fit ทั้ง sample = data leakage)

**Sources:**
- López de Prado (2018), *AFML* — Ch. 7 (purged cross-validation), Ch. 11

## 3. Adjusted prices (split/dividend) — ✅ (downloader ใช้ ADJUSTED_LAST + quality.py flag split)

**ปัญหา:** ราคาไม่ adjust ทำให้เกิด "แท่ง crash ปลอม" วันที่หุ้นแตกพาร์ (เช่น split 4:1 = -75% ในวันเดียว) → signal มั่ว; แต่ราคา adjust ก็ไม่ใช่ราคาที่ fill จริงในอดีต

**เราจัดการ:** ใช้ `whatToShow='ADJUSTED_LAST'` สำหรับ signal research (adjust ทั้ง split + dividend) และเก็บ `TRADES` แยกไว้ถ้าต้องจำลอง fill/stop ด้วยราคาจริง; `quality.py` flag daily return >25% บน ADJUSTED_LAST ว่าอาจเป็น split ที่ยังไม่ re-adjust → re-download; refresh daily เต็มไฟล์เดือนละครั้งเพราะ IB re-adjust history ย้อนหลัง

**Sources:**
- IB API docs — Historical Data, whatToShow values: https://interactivebrokers.github.io/tws-api/historical_bars.html

## 4. Transaction costs & slippage — ⬜

**ปัญหา:** strategy ความถี่สูง/turnover สูงจำนวนมาก "กำไร" เฉพาะตอนไม่คิด cost — cost ที่สมจริงคือด่านแรกที่ฆ่า strategy ปลอม

**เราจัดการ:** `backtest/costs.py` ชุดเดียวใช้ทั้ง vectorbt และ backtrader — commission 0.05% flat (conservative กว่า IB tiered จริง) + slippage 0.02% ต่อข้าง + รายงาน sensitivity ที่ 0×/1×/2× costs ทุก candidate; หลักการ conservative-first สืบทอดจาก backtester ของ QuantAgent_Myway (กติกา "SL ชนะเมื่อโดนทั้ง SL/TP ในแท่งเดียว")

**Sources:**
- backtrader docs — Commission schemes & slippage: https://www.backtrader.com/docu/commission-schemes/commission-schemes/
- López de Prado (2018), *AFML* — Ch. 14 (Backtest Statistics)
- Internal: `/Users/frank/Vscode/QuantAgent_Myway/backtester.py` (slippage 0.03% + commission 0.02% ต่อข้าง)

## 5. Overfitting / multiple testing — ✅ (DSR ใน metrics.py, n_trials บันทึกทุก run — เช่น momentum/SPY OOS Sharpe 0.82 แต่ DSR 0.72 = ยังไม่ผ่านเกณฑ์ 0.95)

**ปัญหา:** ลอง parameter 1,000 ชุด ย่อมมีชุดที่ Sharpe สวยโดยบังเอิญ — Sharpe ที่รายงานโดยไม่บอกจำนวนครั้งที่ลอง แทบไม่มีความหมาย

**เราจัดการ:**
- ตัวเลข headline = **OOS จาก walk-forward เท่านั้น** ไม่ใช่ in-sample
- **Deflated Sharpe Ratio (DSR)** ใน `metrics.py` — ปรับ Sharpe ด้วยจำนวน trials, skewness, kurtosis; `run_sweep` บันทึก N trials ลง `results.db` เสมอ
- Parameter plateau: เลือกเฉพาะจุดที่เพื่อนบ้านใน grid ก็ perform ไม่เอา spike โดดๆ

**Sources:**
- Bailey & López de Prado (2014). "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality". *Journal of Portfolio Management* 40(5) — https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
- Bailey, Borwein, López de Prado, Zhu (2014). "Pseudo-Mathematics and Financial Charlatanism" — *Notices of the AMS*
- Harvey & Liu (2015). "Backtesting". *Journal of Portfolio Management* — https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2345489

## 6. Walk-forward validation — ✅ (walkforward.py: 6 folds rolling 3y/1y, OOS 2019-07→2025-07)

**ปัญหา:** train/test split เดียวอาจฟลุ๊ค test ตกช่วงตลาดขาขึ้นพอดี — ต้องทดสอบข้ามหลาย regime

**เราจัดการ:** `backtest/walkforward.py` — rolling 3y train / 1y test, step 1y (มี anchored option); เลือก param บน train (Sharpe สูงสุดภายใต้ min-trades + max-DD constraint) → freeze → วัดบน test → ต่อ OOS segments เป็น equity curve จริง

**Sources:**
- López de Prado (2018), *AFML* — Ch. 11–12 (Backtesting through Cross-Validation)

## 7. ข้อจำกัดข้อมูล IB TWS — ✅ (ib_client.py: pacing sleep, backoff 162, แจ้ง 354/10167; downloader: loop-back)

**สิ่งที่ต้องรู้:**
- **Pacing**: identical request ≤6 ครั้ง/10 วิ, รวม ~60 requests/10 นาที → `ib_client.py` บังคับ `ib.sleep(2-3)` ทุก request
- **Duration ผูก bar size**: 5m ~1 สัปดาห์–1 เดือน/request → ต้อง loop เลื่อน `endDateTime` ย้อนหลัง
- **Filtered intraday bars**: IB ตัด combo/block trades ออก → volume ต่ำกว่าฟีดจริงเล็กน้อย (รับได้สำหรับวิจัย ห้ามลืมถ้า strategy พึ่ง volume หนัก)
- **Error 354/10167**: ไม่มี market data subscription → ได้ delayed data — ต้อง label ชัด ห้ามปนกับ real-time
- **Error 162**: no data / pacing violation → exponential backoff
- **ADJUSTED_LAST เปลี่ยนย้อนหลัง** ทุกครั้งที่มี corporate action → refresh เต็มไฟล์เป็นระยะ
- **IV/HV series**: `whatToShow='OPTION_IMPLIED_VOLATILITY'` ให้ 30-day ATM synthetic IV รายวันโดยไม่ต้องดึง option chain

**Sources:**
- IB API docs — Historical Data Limitations: https://interactivebrokers.github.io/tws-api/historical_limitations.html
- ib_async docs: https://ib-api-reloaded.github.io/ib_async/

## 8. Engine assumptions (ทำไมต้องสอง engine) — ✅ (validate_backtrader: momentum/SPY ΔSharpe 0.025 → ACCEPTED)

**ปัญหา:** vectorbt fill แบบ vectorized (สมมติ fill ได้ที่ราคา bar เสมอ) — เร็วแต่มองข้าม path-dependence บางอย่าง; backtrader event-driven สมจริงกว่าแต่ช้า

**เราจัดการ:** วิจัย/สแกนบน vectorbt → ตัวท็อป replay signal เดิมใน backtrader ด้วย cost model ชุดเดียวกัน; เกณฑ์รับ: OOS Sharpe ต่างกัน ≤ ~20% และ total return เครื่องหมายเดียวกัน — ต่างกว่านั้น = สอบสวน fill assumption ก่อนเชื่อผลฝั่งใดฝั่งหนึ่ง (บันทึกเกณฑ์ใน `decisions.md`)

**Sources:**
- vectorbt docs — Portfolio.from_signals: https://vectorbt.dev/api/portfolio/base/
- backtrader docs: https://www.backtrader.com/docu/

## 9. Data quality — ✅ (quality.py — verify แล้วกับข้อมูลจริง 5 symbols)

**เช็คทุกครั้งหลัง download (`data/quality.py`):**
- Duplicate timestamps / index ไม่ monotonic → fail
- Daily bars หายเทียบกับปฏิทิน NYSE
- Split ที่ไม่ adjust (|return| >25% บน ADJUSTED_LAST) → flag re-download
- ราคา ≤0, OHLC ไม่ consistent (low ≤ open/close ≤ high)

**Sources:**
- López de Prado (2018), *AFML* — Ch. 2 (Financial Data Structures)

## 10. Options-derived features (phase นี้ใช้เป็น feature ไม่ backtest options ตรง) — ✅ (opt_iv/rank/pctile/iv_hv_spread + mkt_vix/term_ratio/skew อยู่ใน matrix ครบ 23 ตัว — เหลือแค่ put/call best-effort)

| Feature | แหล่ง | หมายเหตุ |
|---|---|---|
| IV 30d ATM รายตัว | IB `OPTION_IMPLIED_VOLATILITY` | ได้ series สำเร็จรูป |
| HV รายตัว + IV−HV spread | IB `HISTORICAL_VOLATILITY` | ตลาดจ่าย premium เท่าไหร่เทียบ vol จริง |
| IV rank / percentile | คำนวณจาก IV (rolling 252d) | ใน `features/options_iv.py` |
| VIX, VIX3M, term structure | yfinance `^VIX`, `^VIX3M` (FRED `VIXCLS` fallback) | VIX3M/VIX >1 contango, <1 backwardation = สัญญาณ stress |
| SKEW index | yfinance `^SKEW` | proxy ระดับตลาด แทน per-symbol skew (phase 2) |
| CBOE equity put/call ratio | CBOE daily market statistics CSV | best-effort — ข้อมูลย้อนหลังไม่ต่อเนื่อง, feature matrix ต้องรับได้ถ้าคอลัมน์นี้หาย |

**Sources:**
- CBOE market statistics: https://www.cboe.com/us/options/market_statistics/daily/
- FRED VIXCLS: https://fred.stlouisfed.org/series/VIXCLS

---

## สิ่งที่นำมาจากในโปรเจกต์ (internal sources)

| ของ | จากไฟล์ | เอามาใช้อย่างไร |
|---|---|---|
| Trendline detection (pure numpy) | `QuantAgent_Myway/graph_util.py` บรรทัด 19–148 | คัดลอกเข้า `features/trendlines.py` พร้อม attribution |
| ชุด indicator (RSI, MACD, Stoch, ROC, W%R, ATR) | `QuantAgent_Myway/graph_util.py` | reimplement ด้วย pandas ล้วน ตัด talib/langchain ออก |
| Conservative execution rule (SL ชนะเมื่อชนทั้งคู่ในแท่งเดียว) | `QuantAgent_Myway/backtester.py` | เป็น precedent ของหลัก conservative-first ใน cost/fill model |
| Incremental update pattern | `QuantAgent_Myway/data_collector.py` | port มาใช้ใน `downloader.py` (อ่าน max timestamp → ดึงเฉพาะ gap) |
| นิยาม stats (win rate, profit factor, streaks) | `QuantAgent_Myway/trade_logger.py` | สืบทอด style ใน `metrics.py` |
| บทเรียน security | `QuantAgent_Myway/.env` (Google API key หลุดใน git) | โปรเจกต์นี้ `.gitignore` มี `.env` ตั้งแต่ commit แรก + commit แค่ `.env.example` |
