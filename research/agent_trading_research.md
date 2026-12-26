# AI Agent สำหรับเทรด — งานวิจัยที่มีอยู่ และสิ่งที่ lab นี้เอามาใช้ (2026-12-26)

สรุปจาก paper/ระบบที่ค้นเจอ ตัวเลขผลตอบแทนทั้งหมดเป็นของผู้เขียนแต่ละงาน (ส่วนใหญ่เป็น preprint, backtest)
— ไม่ได้ตรวจซ้ำเอง

## 1. แพตเทิร์นของ flow ที่ใช้กันจริง

| ระบบ | flow | จุดที่น่าเอามา |
|---|---|---|
| **TradingAgents** (Xiao et al., arXiv 2412.20138, AAAI'25 workshop) | analysts (fundamental / sentiment / news / technical) → **bull vs bear researcher debate** → trader เสนอ → **ทีม risk (aggressive / neutral / conservative)** → fund manager อนุมัติ | แยกคน "เสนอ" ออกจากคน "ค้าน" และคน "อนุมัติ" |
| **QuantAgent** (Xiong et al., arXiv 2509.09995) | Indicator + Pattern + Trend + Risk agent → Decision agent → LONG/SHORT; ใช้ **ราคา OHLC อย่างเดียว** กรอบเวลาสั้น | ตรงกับ lab นี้ที่สุด (M15, price-only); ผู้เขียนรายงานว่าได้เปรียบชัดที่กรอบ 4 ชม. ไม่ใช่สั้นกว่านั้น |
| **FinMem** (Yu et al., arXiv 2311.13743) | working memory + layered long-term memory + immediate/extended reflection + profile ความเสี่ยง | จำบทเรียนข้ามวัน แยกความจำระยะสั้น/ยาว |
| **FinAgent** (arXiv 2402.18485) | low-level reflection (ราคาเคลื่อนเพราะอะไร) + high-level reflection (ตัดสินใจเดิมดีไหม) + tools | ทบทวนไม้ที่ปิดแล้วอย่างเป็นระบบ |
| **FinCon** (arXiv 2407.06567) | manager–analyst hierarchy + risk control ที่ **self-critique เป็นรอบๆ แล้วอัปเดต "ความเชื่อ"** | บทเรียนต้องกลายเป็นกฎที่เขียนไว้ ไม่ใช่แค่โน้ต |
| **AlphaAgent** (Tang et al., arXiv 2502.16789) | LLM ขุดสูตร alpha + regularization: **ห้ามซ้ำกับสูตรเดิม (วัดด้วย AST), จำกัดความซับซ้อน, สูตรต้องตรงกับ hypothesis** | lab นี้ใช้ภาษากฎแบบ AST อยู่แล้ว → เอาสามข้อนี้มาใส่ได้ตรงๆ |

## 2. คำเตือนจากงานที่ตรวจว่าผลพวกนี้เชื่อได้แค่ไหน (สำคัญกว่าข้อ 1)

- **Profit Mirage** (Li et al., arXiv 2510.07920): agent ดูกำไรใน backtest เพราะ LLM **จำประวัติราคาได้** — ทดสอบหลัง
  training cutoff แล้ว Sharpe ของ TradingAgents ลด ~56%, ผู้ชนะผลตอบแทนหายครึ่ง
  ("not trading; regurgitating history")
- **LLM Trading Agents Earn Beta, Not Alpha** (arXiv 2611.19530): backtest แบบไม่มี look-ahead (ข่าวโผล่ตามนาทีที่ออกจริง)
  agent ซื้อหุ้นข่าวดีจริง แต่ **ตัดข่าวออกก็ได้ผลเท่าเดิม**; seed ต่างกันอย่างเดียวผลต่างกันเฉลี่ย 5.2 จุด
  → ข้อแนะนำ: edge ต้องมาจากผู้สร้าง (ไม่ใช่ LLM), รายงาน exposure แยกจาก alpha, เทียบกับการเลือกแบบสุ่ม
- **LiveTradeBench** (Yu et al., arXiv 2511.03628): เทรดสด 50 วัน 21 โมเดล — คะแนน LMArena สูง ≠ เทรดดี
- งานอื่นที่ชี้ไปทางเดียวกัน (เห็นแค่ชื่อ/บทคัดย่อ): critical review เรื่อง backtest validity (arXiv 2611.24133),
  "The alpha illusion" (arXiv 2605.16895), DeepFund "Time travel is cheating" (NeurIPS 2025 D&B)

## 3. ข้อสรุปสำหรับ lab นี้

1. **LLM ไม่ใช่ตัวสร้าง edge** — ให้ edge มาจากกฎที่เขียนเป็นโค้ดและ backtest แบบ causal (มีอยู่แล้ว: engine + ภาษากฎ)
   หน้าที่ LLM คือ: แปลงไอเดียเป็นกฎ, คุมวินัย, อธิบาย, ค้านตัวเอง, ทบทวน — งานที่มันไม่ต้อง "รู้อนาคต"
   (backtest ของ lab ไม่มี LLM ตัดสินในแต่ละแท่ง จึงไม่โดนปัญหาความจำของ LLM แบบ Profit Mirage)
2. **การตัดสินใจแบบ discretionary ของ agent วัดได้แบบ forward เท่านั้น** (บัญชี paper) และต้องเทียบกับ baseline
3. **แยกบทบาทเสนอ/ค้าน/อนุมัติ** แบบ TradingAgents แต่ไม่ต้อง 7 agent: ผู้เสนอ (agent หลัก) + **critic อิสระ**
   (เรียก Claude อีกครั้งโดยไม่เห็นบทสนทนา ไม่มีอารมณ์ร่วมกับไอเดีย) + RiskGuard (โค้ด) + คน
4. **ความจำ/ทบทวน** แบบ FinMem/FinAgent: ไม้ที่ปิดต้องถูกทบทวน (แผน vs ผล) แล้วสรุปเป็นบทเรียน; บทเรียนถาวร
   (แบบ FinCon) ใช้ tag `rule` ให้ agent อ่านทุกครั้งที่เริ่ม
5. **ค้นไอเดียแบบมีวินัย** แบบ AlphaAgent: ต้องมี hypothesis, จำกัดความซับซ้อนของกฎ, เตือนเมื่อเป็นการจูนไอเดียเดิม,
   และนับจำนวนไอเดียที่ลอง **ข้าม session** (ไม่ใช่แค่ใน session) เพื่อคุม multiple testing

## Sources

- TradingAgents — https://arxiv.org/abs/2412.20138
- QuantAgent — https://arxiv.org/abs/2509.09995 · https://github.com/Y-Research-SBU/QuantAgent
- FinMem — https://arxiv.org/pdf/2311.13743
- FinAgent — https://arxiv.org/html/2402.18485v3
- FinCon — https://arxiv.org/html/2407.06567v2
- AlphaAgent — https://arxiv.org/html/2502.16789v2
- Profit Mirage — https://arxiv.org/abs/2510.07920
- LLM Trading Agents Earn Beta, Not Alpha — https://arxiv.org/abs/2611.19530
- LiveTradeBench — https://arxiv.org/abs/2511.03628
- Critical review of backtesting validity — https://arxiv.org/pdf/2611.24133
- Survey: LLM agent in financial trading — https://arxiv.org/pdf/2408.06361
