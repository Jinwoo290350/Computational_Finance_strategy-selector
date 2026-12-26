"""Critic อิสระ — "risk manager สายระวัง" ตรวจแผนเทรดก่อนถึงมือคน (แนว TradingAgents risk team)

เป็นการเรียก Claude แยกอีกครั้ง โดย *ไม่เห็นบทสนทนา* กับผู้ใช้ — เห็นแค่แผน + ข้อเท็จจริงจาก tools
จึงไม่ติดอารมณ์ร่วม/การโน้มน้าวในแชท; ผลเป็น JSON ตาม schema (structured outputs)
critic แนะนำได้อย่างเดียว: คนเป็นผู้ตัดสินสุดท้าย (เว้นตั้ง critic.block_on_reject: true)
"""

from __future__ import annotations

import json
from typing import Any

import anthropic

from cfl.agent.agent import FALLBACK_BETA

SYSTEM = """คุณคือ risk manager สายระวังของโต๊ะเทรด FX/ทองระยะสั้น (บัญชี paper)
หน้าที่: หาเหตุผลที่แผนนี้จะผิด ก่อนเงินเข้าเสี่ยง — คุณไม่ใช่คนเสนอแผน ไม่ต้องเชียร์
ตัดสินจาก FACTS ที่ให้มาเท่านั้น ห้ามใช้ความจำของตัวเองเรื่องราคาหรือข่าวในอดีต (ไม่น่าเชื่อถือและอาจผิดยุค)

เกณฑ์ที่ให้น้ำหนัก:
- แผนมี edge ที่วัดได้ไหม (กลยุทธ์/กฎที่ backtest แล้วบวกหลังหัก spread) หรือเป็นแค่ความรู้สึก
- bear case ที่ผู้เสนอเขียนเองถูกตอบหรือยัง; จุด invalidation สอดคล้องกับ SL ไหม
- ต้นทุน: spread กินกี่ R, RR สมเหตุสมผลไหม
- บริบท: session, ข่าวแรงใกล้ๆ, ความผันผวนสุดโต่ง, วิ่งเกิน ADR, คำตัดสิน advisor
- regime: กลยุทธ์นี้เคยทำผลอย่างไรใน regime ปัจจุบัน (ดู regime_t_needed ก่อนให้น้ำหนัก), ต้นทุนของชั่วโมงนี้
- exposure ซ้ำ: correlation กับไม้ที่เปิดอยู่ (corr_h1_90d) และทิศต่อ USD
- ความเสี่ยงรวม: ไม้ที่เปิดอยู่ทิศเดียวกัน/สกุลเงินซ้ำ, ขาดทุนวันนี้
- บทเรียน/กฎส่วนตัวในอดีตที่แผนนี้ขัด

stance: approve = ไม่มีข้อกังวลสำคัญ, reduce = ทำได้แต่ควรลดความเสี่ยง (ใส่ suggested_risk_pct),
reject = มีเหตุผลหนักพอที่ไม่ควรเข้า; concerns ไม่เกิน 4 ข้อ สั้น เจาะจง เป็นภาษาไทย"""

SCHEMA = {
    "type": "object",
    "properties": {
        "stance": {"type": "string", "enum": ["approve", "reduce", "reject"]},
        "concerns": {"type": "array", "items": {"type": "string"}},
        "suggested_risk_pct": {"type": "number"},
        "summary": {"type": "string"},
    },
    "required": ["stance", "concerns", "suggested_risk_pct", "summary"],
    "additionalProperties": False,
}

UNAVAILABLE = {"stance": "unavailable", "concerns": [], "suggested_risk_pct": None,
               "summary": "critic ไม่พร้อม — ตัดสินจาก RiskGuard + ตัวคุณเอง"}


class Critic:
    def __init__(self, client: Any, model: str = "claude-opus-5-5", effort: str = "low"):
        self.client, self.model, self.effort = client, model, effort

    def review(self, plan: dict, facts: dict) -> dict:
        prompt = ("PLAN (จากผู้เสนอ):\n" + json.dumps(plan, ensure_ascii=False, indent=1)
                  + "\n\nFACTS (จาก tools ของระบบ):\n" + json.dumps(facts, ensure_ascii=False, indent=1))
        try:
            msg = self.client.beta.messages.create(
                model=self.model, max_tokens=16000, system=SYSTEM,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": SCHEMA}},
                betas=[FALLBACK_BETA], fallbacks="default",
            )
        except (anthropic.APIError, TypeError) as e:     # TypeError = ไม่มี credentials
            return {**UNAVAILABLE, "summary": f"critic error: {type(e).__name__}"}
        if msg.stop_reason in ("refusal", "max_tokens"):
            return UNAVAILABLE
        text = next((b.text for b in msg.content if b.type == "text"), "")
        try:
            out = json.loads(text)
        except json.JSONDecodeError:
            return UNAVAILABLE
        if out.get("stance") not in ("approve", "reduce", "reject"):
            return UNAVAILABLE
        out["concerns"] = [str(c) for c in out.get("concerns", [])][:4]
        return out
