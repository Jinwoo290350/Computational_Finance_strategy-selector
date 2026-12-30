"""ให้ macOS (launchd) รันบอทกฎ และ dashboard เองเบื้องหลัง — ไม่ผูกกับ terminal หรือ session ของ Claude

python -m cfl.scripts.bot_service install              # บอท: ติดตั้ง + เริ่มทันที (default --broker paper)
python -m cfl.scripts.bot_service install --broker mt5 # บอทกับบัญชี MT5 demo (EA ต้องรันอยู่)
python -m cfl.scripts.bot_service install dashboard    # dashboard ที่ http://localhost:8501 (เฉพาะเครื่องนี้)
python -m cfl.scripts.bot_service status [all]         # รันอยู่ไหม + log ล่าสุด
python -m cfl.scripts.bot_service restart [dashboard]  # โหลดโค้ด/config/กลยุทธ์ในเครื่องใหม่
python -m cfl.scripts.bot_service uninstall [dashboard|all]

- เริ่มเองเมื่อ login, รันใหม่เองถ้าตาย; บอทกันเครื่อง idle sleep ด้วย caffeinate
- ปิดฝาโน้ตบุ๊ก (หรือแบตใกล้หมด) = เครื่องหลับ ทุกอย่างหยุดชั่วคราวจนกว่าเครื่องจะตื่น
- log: data/agent/bot.log, data/agent/dashboard.log
"""

from __future__ import annotations

import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path

from cfl.config import PROJECT_ROOT

AGENTS = Path.home() / "Library/LaunchAgents"
ENV = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin", "PYTHONUNBUFFERED": "1"}
DASH_PORT = 8501

# บอท (ชื่อเดิมยังใช้ได้ — หน้า dashboard อ้างถึง)
LABEL = "com.cfl.rulebot"
PLIST = AGENTS / f"{LABEL}.plist"
LOG = PROJECT_ROOT / "data/agent/bot.log"

SERVICES = {
    "bot": {"label": LABEL, "log": LOG},
    "dashboard": {"label": "com.cfl.dashboard", "log": PROJECT_ROOT / "data/agent/dashboard.log"},
}


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _launchctl(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, check=check)


def _plist_path(name: str) -> Path:
    return AGENTS / f"{SERVICES[name]['label']}.plist"


def plist(name: str = "bot", broker: str = "paper") -> dict:
    venv = PROJECT_ROOT / ".venv/bin"
    s = SERVICES[name]
    if name == "bot":
        args = ["/usr/bin/caffeinate", "-i", str(venv / "python"), "-u", "-m", "cfl.scripts.bot", "--broker", broker]
        keep = {"SuccessfulExit": False}      # ตาย (exit ≠ 0) = รันใหม่; ปิดปกติ/มีตัวอื่นรันอยู่ = ไม่วน
    else:
        args = [str(venv / "streamlit"), "run", "app.py", "--server.headless", "true",
                "--server.address", "127.0.0.1",          # เปิดเฉพาะในเครื่อง ไม่ให้คนในวง Wi-Fi เข้า
                "--server.port", str(DASH_PORT), "--browser.gatherUsageStats", "false"]
        keep = True
    return {
        "Label": s["label"],
        "ProgramArguments": args,
        "WorkingDirectory": str(PROJECT_ROOT),
        "RunAtLoad": True,
        "KeepAlive": keep,
        "ThrottleInterval": 60 if name == "bot" else 30,
        "ProcessType": "Background",
        "StandardOutPath": str(s["log"]),
        "StandardErrorPath": str(s["log"]),
        "EnvironmentVariables": ENV,
    }


def running_pid(name: str = "bot") -> int | None:
    r = _launchctl("print", f"{_domain()}/{SERVICES[name]['label']}")
    if r.returncode != 0:
        return None
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("pid = "):
            return int(line.split("=")[1])
    return None


def install(name: str = "bot", broker: str = "paper") -> None:
    if not (PROJECT_ROOT / ".venv/bin/python").exists():
        sys.exit("ไม่เจอ .venv/bin/python")
    s = SERVICES[name]
    s["log"].parent.mkdir(parents=True, exist_ok=True)
    uninstall(name, quiet=True)
    p = _plist_path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(plistlib.dumps(plist(name, broker)))
    _launchctl("bootstrap", _domain(), str(p), check=True)
    extra = f"broker={broker}" if name == "bot" else f"http://localhost:{DASH_PORT}"
    print(f"ติดตั้งแล้ว: {p}\n{extra} | log: {s['log']}")


def uninstall(name: str = "bot", quiet: bool = False) -> None:
    _launchctl("bootout", f"{_domain()}/{SERVICES[name]['label']}")
    p = _plist_path(name)
    if p.exists():
        p.unlink()
        if not quiet:
            print(f"เอาออกแล้ว: {p}")
    elif not quiet:
        print(f"{name}: ยังไม่ได้ติดตั้ง")


def status(name: str = "bot") -> None:
    s, pid = SERVICES[name], running_pid(name)
    state = f"รันอยู่ pid {pid}" if pid else ("ติดตั้งแล้วแต่ไม่ได้รัน" if _plist_path(name).exists() else "ยังไม่ได้ติดตั้ง")
    print(f"{s['label']}: {state}" + (f" → http://localhost:{DASH_PORT}" if name == "dashboard" and pid else ""))
    if s["log"].exists():
        print(f"--- {s['log']} (ท้าย 10 บรรทัด)")
        print("\n".join(s["log"].read_text(errors="replace").splitlines()[-10:]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["install", "uninstall", "status", "restart"])
    ap.add_argument("target", nargs="?", default="bot", choices=["bot", "dashboard", "all"])
    ap.add_argument("--broker", choices=["paper", "mt5"], default="paper")
    a = ap.parse_args()
    if sys.platform != "darwin":
        sys.exit("ใช้ได้เฉพาะ macOS (launchd)")
    for name in (list(SERVICES) if a.target == "all" else [a.target]):
        if a.cmd == "install":
            install(name, a.broker)
        elif a.cmd == "uninstall":
            uninstall(name)
        elif a.cmd == "restart":
            r = _launchctl("kickstart", "-k", f"{_domain()}/{SERVICES[name]['label']}")
            print(f"{name}: " + ("รีสตาร์ทแล้ว" if r.returncode == 0 else f"รีสตาร์ทไม่ได้: {r.stderr.strip() or 'ยังไม่ได้ติดตั้ง'}"))
        else:
            status(name)


if __name__ == "__main__":
    main()
