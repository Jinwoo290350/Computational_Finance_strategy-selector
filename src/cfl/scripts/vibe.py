"""Vibe Trading — คุยกับ agent ใน terminal

python -m cfl.scripts.vibe                       # โหมดคุย
python -m cfl.scripts.vibe --effort high
python -m cfl.scripts.vibe --once "ทองตอนนี้น่าเล่นไหม"

คำสั่งพิเศษ: /account  /journal  /reviews  /reset  /effort <low|medium|high|xhigh|max>  /usage  /quit
credentials: `ant auth login` หรือ ANTHROPIC_API_KEY ใน .env
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from dotenv import load_dotenv

from cfl.config import PROJECT_ROOT

DIM, YEL, CYN, RED, RST = "\033[2m", "\033[33m", "\033[36m", "\033[31m", "\033[0m"


def approve_in_terminal(card: str, info: dict | None = None) -> bool:
    print(f"\n{YEL}┌─ ขออนุมัติ (บัญชี paper) ─────────────────\n│ "
          + card.replace("\n", "\n│ ") + f"\n└──────────────────────────────────────{RST}")
    try:
        ans = input(f"{YEL}ยืนยัน? พิมพ์ y เพื่อส่ง / อย่างอื่น = ยกเลิก: {RST}").strip().lower()
    except EOFError:
        return False
    return ans in ("y", "yes", "ใช่", "ส่ง")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", help="ถามครั้งเดียวแล้วจบ")
    ap.add_argument("--effort")
    ap.add_argument("--model")
    ap.add_argument("--no-thinking", action="store_true")
    a = ap.parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    logging.basicConfig(level=logging.ERROR)

    import anthropic

    from cfl.agent.agent import Hooks, VibeAgent
    from cfl.agent.tools import AgentConfig, Toolbox

    cfg = AgentConfig.load()
    if a.effort:
        cfg.effort = a.effort
    if a.model:
        cfg.model = a.model
    if a.no_thinking:
        cfg.show_thinking = False

    state = {"thinking": False}

    def on_text(s: str) -> None:
        if state["thinking"]:
            print(RST + "\n", end="")
            state["thinking"] = False
        print(s, end="", flush=True)

    def on_thinking(s: str) -> None:
        if not state["thinking"]:
            print(f"\n{DIM}💭 ", end="")
            state["thinking"] = True
        print(s, end="", flush=True)

    def on_tool(name: str, args: dict) -> None:
        if state["thinking"]:
            print(RST, end="")
            state["thinking"] = False
        short = json.dumps(args, ensure_ascii=False)
        print(f"\n{CYN}🔧 {name} {short[:160]}{'…' if len(short) > 160 else ''}{RST}", flush=True)

    def on_tool_result(name: str, out: str, err: bool) -> None:
        if err:
            print(f"{RED}   ✗ {out[:300]}{RST}")

    from cfl.agent.critic import Critic

    client = anthropic.Anthropic()
    critic = Critic(client, cfg.model, cfg.critic.get("effort", "low"))

    def critic_with_notice(plan: dict, facts: dict) -> dict:
        print(f"{DIM}   🧐 critic อิสระกำลังตรวจแผน…{RST}", flush=True)
        return critic.review(plan, facts)

    tb = Toolbox(cfg, approve=approve_in_terminal, critic=critic_with_notice)
    agent = VibeAgent(tb, cfg, client=client, hooks=Hooks(on_text, on_thinking if cfg.show_thinking else (lambda s: None),
                                           on_tool, on_tool_result))

    def run(text: str) -> None:
        try:
            agent.ask(text)
        except anthropic.AuthenticationError:
            print(f"\n{RED}credentials ใช้ไม่ได้ — รัน `ant auth login` ใหม่ หรือเช็ก ANTHROPIC_API_KEY ใน .env{RST}")
            sys.exit(1)
        except TypeError as e:
            if "authentication method" not in str(e):
                raise
            print(f"\n{RED}ยังไม่มี credentials — รัน `ant auth login` หรือใส่ ANTHROPIC_API_KEY ใน .env{RST}")
            sys.exit(1)
        except anthropic.RateLimitError:
            print(f"\n{RED}โดน rate limit (retry แล้ว) — รอสักครู่แล้วลองใหม่{RST}")
        except anthropic.APIConnectionError:
            print(f"\n{RED}ต่อ API ไม่ได้ — เช็กอินเทอร์เน็ต{RST}")
        except anthropic.APIStatusError as e:
            print(f"\n{RED}API error {e.status_code}: {e.message}{RST}")
        print()

    if a.once:
        run(a.once)
        return

    print(f"🎧 Vibe Trading — {cfg.model} (effort {cfg.effort}) | บัญชี paper "
          f"${tb.broker.balance:,.0f} | /quit เพื่อออก")
    print(f"{DIM}ลองพิมพ์: 'ตอนนี้ตลาดเป็นไง', 'ทองน่าเล่นไหม', "
          f"'ลองไอเดีย buy เมื่อ RSI ต่ำกว่า 30 ตอนเอเชียกับ EURUSD'{RST}")
    while True:
        try:
            text = input(f"\n{YEL}คุณ ▸ {RST}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/quit", "/exit", "/q"):
            break
        if text == "/reset":
            agent.reset()
            print("เริ่มบทสนทนาใหม่ (journal/บัญชี paper ยังอยู่)")
            continue
        if text == "/account":
            print(tb.call("paper_account", {})[0])
            continue
        if text == "/reviews":
            print(tb.call("trade_reviews", {})[0])
            continue
        if text == "/journal":
            print(tb.call("read_journal", {"n": 15})[0])
            continue
        if text == "/usage":
            print(agent.usage)
            continue
        if text.startswith("/effort"):
            parts = text.split()
            if len(parts) == 2:
                cfg.effort = parts[1]
            print(f"effort = {cfg.effort}")
            continue
        print(f"{CYN}Vibe ▸{RST} ", end="")
        run(text)


if __name__ == "__main__":
    main()
