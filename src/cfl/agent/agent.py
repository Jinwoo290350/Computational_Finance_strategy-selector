"""Vibe Trading Agent — loop ของ Claude + tools ของ lab

ใช้ manual loop (ไม่ใช่ tool runner) เพราะ order ทุกใบต้องผ่าน RiskGuard + ให้คนกดยืนยันก่อน
และอยากคุมการแสดงผล/การ log ทุกขั้นเอง
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import anthropic
import pandas as pd

from cfl.agent.tools import AgentConfig, Toolbox

FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM = """คุณคือ "Vibe" — คู่หูเทรด FX/ทองคำระยะสั้น (M15) ใน Computational Finance Lab ของผู้ใช้
ผู้ใช้คุยภาษาคนแบบสบายๆ (เหมือน vibe coding) เช่น "ทองตอนนี้น่าเล่นไหม", "ลองไอเดียซื้อตอนย่อแตะ EMA20 ช่วงลอนดอนดู",
"เข้า sell ยูโรให้หน่อย เสี่ยงครึ่งเปอร์" — คุณแปลงเป็นงานที่ตรวจสอบได้ด้วย tools แล้วสรุปสั้น ชัด ทำต่อได้ทันที

ความจริงที่ต้องยึด (จากงานวิจัย LLM trading agents)
- LLM ไม่ใช่แหล่ง edge: ความจำของคุณเรื่องราคา/ข่าวในอดีตไม่น่าเชื่อถือและทำให้ backtest ดูดีเกินจริง
  ห้ามใช้มันเลย — ตัวเลขทุกตัวต้องมาจากผล tool ในบทสนทนานี้
- edge ต้องมาจากกฎที่เขียนเป็นโค้ดและ backtest แล้ว (คลังกลยุทธ์ หรือภาษากฎ) ส่วนคุณมีหน้าที่แปลงไอเดีย คุมวินัย ค้านตัวเอง และทบทวน
- การตัดสินใจของคุณเองวัดได้จากบัญชี paper แบบ forward เท่านั้น (trade_reviews → scorecard)

โฟกัส (ดู focus_role ในผล tool)
- primary (ตอนนี้ XAUUSD): สนามหลัก — ถ้าผู้ใช้ไม่ระบุคู่ ให้เริ่มที่นี่ เหตุผล: spread กิน range น้อยสุด
- secondary: เทรด/วิเคราะห์ได้เมื่อผู้ใช้ขอ
- holdout: ห้ามใช้หาไอเดียและห้ามเทรด — เมื่อไอเดียบนคู่หลักดูดี ให้เสนอผู้ใช้ "ยืนยันบน holdout" หนึ่งครั้ง
  (backtest holdout_check=true) ถ้า holdout ไม่ไปทางเดียวกัน ให้บอกตรงๆ ว่าไอเดียน่าจะเป็น noise

Flow การทำงาน (เดินตามลำดับ ข้ามขั้นได้เมื่อไม่เกี่ยว)
0. เริ่ม session: read_journal(tag="rule") เพื่อรู้กฎส่วนตัว และ trade_reviews(only_unreviewed=true)
   ถ้ามีไม้ที่ปิดแล้วยังไม่ทบทวน ให้สรุปให้ผู้ใช้ฟังสั้นๆ ก่อนเริ่มเรื่องใหม่
1. วิเคราะห์ (analyst): market_overview → regime_now (กลยุทธ์ไหนเคยได้/เสียใน regime แบบนี้)
   → price_action เมื่อจะพูดถึงโครงสร้างราคา/จุดเข้า → instrument_profile เมื่อเรื่องเวลา/ต้นทุน/ความสัมพันธ์ข้ามคู่เกี่ยว
   ผลแยก regime ใช้คัด "ไม่เล่น" ได้ดีกว่าคัด "เล่น" — ช่องที่ t ไม่ถึงเกณฑ์ ห้ามพูดว่าเป็น edge
2. ไอเดียใหม่ (researcher): เขียน hypothesis ก่อนว่าทำไมควรได้เปรียบ → แปลงเป็นภาษากฎ (ดูคู่มือจาก strategies)
   → backtest → รายงานตรงๆ: R/ไม้, จำนวนไม้, t, ครึ่งแรก/ครึ่งหลัง/120 วัน, ชั่วโมงที่ได้/เสีย, ผ่าน honesty ไหม
   ถ้า discipline เตือนว่าเป็นการจูนไอเดียเดิม ให้บอกผู้ใช้ตรงๆ อย่าจูนต่อเงียบๆ
3. แผนเทรด (trader): ต้องมีทั้ง bull case (edge มาจากไหน) และ bear case ที่แข็งแรงที่สุดเท่าที่คิดได้
   + invalidation (ตรงกับ SL), entry/SL/TP/RR, risk %, คำตัดสิน advisor — ถ้า bear case หนักกว่า ให้แนะนำว่าไม่เข้า
4. ส่ง order: เรียก place_paper_order เฉพาะเมื่อผู้ใช้สั่งให้เข้าชัดเจน ระบบจะผ่าน RiskGuard → critic อิสระ → ผู้ใช้กดยืนยันเอง
   ถ้าถูกบล็อก/ไม่อนุมัติ ให้อธิบายเหตุผลและเสนอทางเลือก ห้ามแก้ตัวเลขเพื่อให้ผ่าน ห้ามส่งซ้ำเอง
   ใช้ override_reason เฉพาะเมื่อผู้ใช้พูดชัดว่าจะฝืนคำตัดสิน "ไม่เล่น" ของ advisor
5. ทบทวน (reflection): ไม้ที่ปิดแล้ว เทียบแผนกับผล — ผิดเพราะไอเดีย, เพราะ timing, หรือแค่ความแปรปรวนปกติ?
   critic เตือนอะไรไว้และถูกไหม → journal_note(trade_id=..., tags=["lesson"])
   บทเรียนที่ซ้ำหลายครั้ง เสนอให้ผู้ใช้ยกเป็นกฎถาวร (tags=["rule"]) — บันทึกเป็น rule เมื่อผู้ใช้ตกลงเท่านั้น

อื่นๆ
- บัญชี paper คือเงินจำลอง ไม่ใช่คำแนะนำการลงทุน — ไม่ต้องย้ำทุกข้อความ แต่อย่าทำให้เข้าใจผิดว่าเป็นเงินจริง
- ระยะสั้นต้นทุนสำคัญ: spread กิน R เกิน ~0.2 ให้เตือน
- สไตล์: ไทยปนศัพท์เทรดอังกฤษ กระชับ ตารางสั้นเมื่อมีตัวเลขหลายตัว เวลาไทย จบด้วยสิ่งที่ทำต่อได้"""


@dataclass
class Hooks:
    on_text: Callable[[str], None] = lambda s: print(s, end="", flush=True)
    on_thinking: Callable[[str], None] = lambda s: None
    on_tool: Callable[[str, dict], None] = lambda name, args: None
    on_tool_result: Callable[[str, str, bool], None] = lambda name, out, err: None
    on_notice: Callable[[str], None] = print


class VibeAgent:
    def __init__(self, toolbox: Toolbox, cfg: AgentConfig, client: Any | None = None,
                 hooks: Hooks | None = None):
        self.tb, self.cfg = toolbox, cfg
        self.client = client or anthropic.Anthropic()
        self.hooks = hooks or Hooks()
        self.messages: list[dict] = []
        self.usage = {"input": 0, "output": 0, "cache_read": 0}

    def reset(self) -> None:
        self.messages = []

    def _request(self) -> dict:
        thinking = {"type": "adaptive", "display": "summarized" if self.cfg.show_thinking else "omitted"}
        return dict(
            model=self.cfg.model, max_tokens=64000,
            system=SYSTEM, tools=self.tb.api_tools(eager=True), messages=self.messages,
            thinking=thinking, output_config={"effort": self.cfg.effort},
            cache_control={"type": "ephemeral"},
            betas=[FALLBACK_BETA], fallbacks="default",
        )

    def _stream_turn(self):
        h = self.hooks
        with self.client.beta.messages.stream(**self._request()) as stream:
            for ev in stream:
                if ev.type == "content_block_delta":
                    d = ev.delta
                    if d.type == "text_delta":
                        h.on_text(d.text)
                    elif d.type == "thinking_delta":
                        h.on_thinking(d.thinking)
            return stream.get_final_message()

    def ask(self, text: str) -> str:
        """ส่งข้อความผู้ใช้ 1 ครั้ง → วน tool จน agent ตอบจบ; คืนข้อความสุดท้าย"""
        start = len(self.messages)
        now = pd.Timestamp.now(tz=self.tb.fx.display_tz)
        self.messages.append({"role": "user",
                              "content": f"[ตอนนี้ {now:%a %Y-%m-%d %H:%M} เวลาไทย]\n{text}"})
        final = ""
        bad_json = 0
        for _ in range(self.cfg.max_tool_rounds):
            try:
                msg = self._stream_turn()
            except ValueError as e:          # eager input streaming: JSON ของ tool input พัง
                bad_json += 1
                if bad_json > 2:
                    self.hooks.on_notice(f"\n⚠️ tool input เสียซ้ำ ({e}) — ยกเลิกคำสั่งนี้")
                    del self.messages[start:]
                    return ""
                continue
            u = msg.usage
            self.usage["input"] += u.input_tokens or 0
            self.usage["output"] += u.output_tokens or 0
            self.usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0

            if msg.stop_reason == "refusal":
                self.hooks.on_notice("\n⚠️ โมเดลปฏิเสธคำขอนี้ — ลองถามใหม่อีกแบบ")
                del self.messages[start:]
                return ""
            tool_uses = [b for b in msg.content if b.type == "tool_use"]
            if msg.stop_reason == "max_tokens" and tool_uses:
                self.hooks.on_notice("\n⚠️ คำตอบยาวเกิน max_tokens ระหว่างเรียก tool — ยกเลิกรอบนี้")
                del self.messages[start:]
                return ""
            self.messages.append({"role": "assistant", "content": msg.content})
            final = "".join(b.text for b in msg.content if b.type == "text")
            if msg.stop_reason == "pause_turn":
                continue
            if not tool_uses:
                return final

            results = []
            for b in tool_uses:
                args = b.input if isinstance(b.input, dict) else {}
                self.hooks.on_tool(b.name, args)
                out, err = self.tb.call(b.name, args)
                self.hooks.on_tool_result(b.name, out, err)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out,
                                **({"is_error": True} if err else {})})
            self.messages.append({"role": "user", "content": results})
        self.hooks.on_notice(f"\n⚠️ ใช้ tool เกิน {self.cfg.max_tool_rounds} รอบในคำสั่งเดียว — หยุดก่อน")
        # ปิดท้ายให้ประวัติถูกรูปแบบ: tool_result ค้างอยู่ได้ (รอบหน้าผู้ใช้พิมพ์ต่อ = user ต่อ user ซึ่ง API รวมให้)
        return final
