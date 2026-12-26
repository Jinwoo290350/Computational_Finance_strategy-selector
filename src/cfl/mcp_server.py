"""MCP server ของ lab — ให้ Claude Code (subscription) เป็น "Vibe" agent ได้เลย ไม่ต้องจ่าย API เพิ่ม

tools = ชุดเดียวกับ Vibe agent (src/cfl/agent/tools.py) + ยืนยัน order แบบ 2 ขั้น:
  place_paper_order / close_paper_position → ผ่าน RiskGuard แล้วคืน {"status": "needs_confirmation", "token", "card"}
  confirm_order(token) → ส่งจริง (ตรวจ RiskGuard ซ้ำด้วยราคาใหม่) — Claude ต้องเรียกหลังผู้ใช้พิมพ์ยืนยันในแชทเท่านั้น
  token หมดอายุใน 5 นาที; broker ตาม config/agent.yaml (paper ถ้า MT5 ไม่เปิด)

stdout ใช้คุย MCP — ห้าม print; log ไป stderr
ลงทะเบียน: .mcp.json ที่ root ของ repo (Claude Code ถามอนุมัติครั้งแรกที่เปิดโปรเจกต์)
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid

import anyio
import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from cfl.agent.agent import SYSTEM
from cfl.agent.tools import MUTATING, TOOL_SPECS, AgentConfig, Toolbox, dumps

logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
TOKEN_TTL_S = 300

INSTRUCTIONS = SYSTEM.replace(
    "4. ส่ง order: เรียก place_paper_order เฉพาะเมื่อผู้ใช้สั่งให้เข้าชัดเจน ระบบจะผ่าน RiskGuard → critic อิสระ → ผู้ใช้กดยืนยันเอง",
    "4. ส่ง order: เรียก place_paper_order เฉพาะเมื่อผู้ใช้สั่งให้เข้าชัดเจน → ได้ needs_confirmation + card\n"
    "   แสดง card ให้ผู้ใช้ดูทั้งใบ แล้ว *หยุดรอ* — เรียก confirm_order(token) เฉพาะเมื่อผู้ใช้พิมพ์ยืนยันในข้อความถัดไปเท่านั้น\n"
    "   (คำว่า 'เข้าเลย' ก่อนเห็น card ไม่นับเป็นการยืนยัน card) ถ้า token หมดอายุให้เรียก place_paper_order ใหม่") + """

ใน Claude Code: ไม่มี critic อัตโนมัติ (ประหยัด API) — ก่อนแสดง card ให้คุณเขียนส่วน "ฝั่งค้าน" อย่างจริงจังเองในข้อความ
โดยใช้ regime_now / instrument_profile / trade_reviews เป็นข้อเท็จจริง"""

CONFIRM_SPEC = {
    "name": "confirm_order",
    "description": "ส่ง order/ปิดไม้ที่รอยืนยันจริง — เรียกได้เฉพาะหลังผู้ใช้เห็น card แล้วพิมพ์ยืนยันในแชท "
                   "(ระบบตรวจ RiskGuard ซ้ำด้วยราคาล่าสุด)",
    "input_schema": {"type": "object", "properties": {"token": {"type": "string"}},
                     "required": ["token"], "additionalProperties": False},
}
READ_ONLY = {s["name"] for s in TOOL_SPECS} - MUTATING - {"journal_note"}


class LabServer:
    def __init__(self, acfg: AgentConfig | None = None, toolbox: Toolbox | None = None):
        acfg = acfg or AgentConfig.load()
        acfg.critic = {**acfg.critic, "enabled": False}
        self.pending: dict[str, dict] = {}
        self._confirming = False
        self.tb = toolbox or Toolbox(acfg, approve=self._approve)
        self.tb.approve = self._approve
        self.tb.critic = None

    def _approve(self, card: str, info: dict | None = None):
        return True if self._confirming else "defer"

    def tools(self) -> list[types.Tool]:
        out = []
        for s in [*TOOL_SPECS, CONFIRM_SPEC]:
            ro = s["name"] in READ_ONLY
            out.append(types.Tool(name=s["name"], description=s["description"], input_schema=s["input_schema"],
                                  annotations=types.ToolAnnotations(read_only_hint=ro,
                                                                    destructive_hint=s["name"] in MUTATING
                                                                    or s["name"] == "confirm_order")))
        return out

    def call(self, name: str, args: dict) -> tuple[str, bool]:
        if name == "confirm_order":
            return self._confirm(args.get("token", ""))
        out, err = self.tb.call(name, args)
        if not err and name in MUTATING:
            res = json.loads(out)
            if res.get("status") == "needs_confirmation":
                tok = uuid.uuid4().hex[:8]
                self.pending[tok] = {"name": name, "args": args, "t": time.time()}
                res["token"] = tok
                res["next"] = "แสดง card ให้ผู้ใช้ แล้วรอผู้ใช้ยืนยันในแชทก่อนเรียก confirm_order"
                return dumps(res), False
        return out, err

    def _confirm(self, token: str) -> tuple[str, bool]:
        p = self.pending.pop(token, None)
        if p is None:
            return dumps({"error": "ไม่พบ token (ใช้แล้ว/ไม่ถูก) — เรียก place_paper_order ใหม่"}), True
        if time.time() - p["t"] > TOKEN_TTL_S:
            return dumps({"error": "token หมดอายุ (5 นาที) — ราคาอาจเปลี่ยน เรียก place_paper_order ใหม่"}), True
        self._confirming = True
        try:
            return self.tb.call(p["name"], p["args"])     # RiskGuard/ราคาคำนวณใหม่ทั้งหมด
        finally:
            self._confirming = False


def build_server(lab: LabServer) -> Server:
    async def list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=lab.tools())

    async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        out, err = await anyio.to_thread.run_sync(lab.call, params.name, dict(params.arguments or {}))
        return types.CallToolResult(content=[types.TextContent(type="text", text=out)], is_error=err)

    return Server("cfl-lab", version="0.1.0", instructions=INSTRUCTIONS,
                  on_list_tools=list_tools, on_call_tool=call_tool)


async def amain() -> None:
    server = build_server(LabServer())
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


def main() -> None:
    anyio.run(amain)


if __name__ == "__main__":
    main()
