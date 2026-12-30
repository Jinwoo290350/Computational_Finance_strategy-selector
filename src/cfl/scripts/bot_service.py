"""ให้ macOS (launchd) รันบอทกฎเองเบื้องหลัง — ไม่ผูกกับ terminal หรือ session ของ Claude

python -m cfl.scripts.bot_service install              # ติดตั้ง + เริ่มทันที (default --broker paper)
python -m cfl.scripts.bot_service install --broker mt5 # บัญชี MT5 demo (EA ต้องรันอยู่)
python -m cfl.scripts.bot_service status               # รันอยู่ไหม + log ล่าสุด
python -m cfl.scripts.bot_service restart              # โหลดโค้ด/config/กลยุทธ์ในเครื่องใหม่
python -m cfl.scripts.bot_service uninstall            # หยุดและเอาออก

- เริ่มเองเมื่อ login, รันใหม่เองถ้าบอทตาย (ไม่ใช่ตอนปิดตามปกติ), กันเครื่อง idle sleep ด้วย caffeinate
- ปิดฝาโน้ตบุ๊ก (หรือแบตใกล้หมด) = เครื่องหลับ บอทหยุดชั่วคราวจนกว่าเครื่องจะตื่น
- log: data/agent/bot.log
"""

from __future__ import annotations

import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path

from cfl.config import PROJECT_ROOT

LABEL = "com.cfl.rulebot"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
LOG = PROJECT_ROOT / "data/agent/bot.log"


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _launchctl(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, check=check)


def plist(broker: str) -> dict:
    py = PROJECT_ROOT / ".venv/bin/python"
    return {
        "Label": LABEL,
        "ProgramArguments": ["/usr/bin/caffeinate", "-i", str(py), "-u", "-m", "cfl.scripts.bot", "--broker", broker],
        "WorkingDirectory": str(PROJECT_ROOT),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},      # ตาย (exit ≠ 0) = รันใหม่; ปิดปกติ/มีตัวอื่นรันอยู่ = ไม่วน
        "ThrottleInterval": 60,
        "ProcessType": "Background",
        "StandardOutPath": str(LOG),
        "StandardErrorPath": str(LOG),
        "EnvironmentVariables": {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin",
                                 "PYTHONUNBUFFERED": "1"},
    }


def running_pid() -> int | None:
    r = _launchctl("print", f"{_domain()}/{LABEL}")
    if r.returncode != 0:
        return None
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("pid = "):
            return int(line.split("=")[1])
    return None


def install(broker: str) -> None:
    if not (PROJECT_ROOT / ".venv/bin/python").exists():
        sys.exit("ไม่เจอ .venv/bin/python")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    uninstall(quiet=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps(plist(broker)))
    _launchctl("bootstrap", _domain(), str(PLIST), check=True)
    print(f"ติดตั้งแล้ว: {PLIST}\nbroker={broker} | log: {LOG}")


def uninstall(quiet: bool = False) -> None:
    _launchctl("bootout", f"{_domain()}/{LABEL}")
    if PLIST.exists():
        PLIST.unlink()
        if not quiet:
            print(f"เอาออกแล้ว: {PLIST}")
    elif not quiet:
        print("ยังไม่ได้ติดตั้ง")


def status() -> None:
    pid = running_pid()
    print(f"{LABEL}: " + (f"รันอยู่ pid {pid}" if pid else ("ติดตั้งแล้วแต่ไม่ได้รัน" if PLIST.exists() else "ยังไม่ได้ติดตั้ง")))
    if LOG.exists():
        print(f"--- {LOG} (ท้าย 10 บรรทัด)")
        print("\n".join(LOG.read_text(errors="replace").splitlines()[-10:]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["install", "uninstall", "status", "restart"])
    ap.add_argument("--broker", choices=["paper", "mt5"], default="paper")
    a = ap.parse_args()
    if sys.platform != "darwin":
        sys.exit("ใช้ได้เฉพาะ macOS (launchd)")
    if a.cmd == "install":
        install(a.broker)
    elif a.cmd == "uninstall":
        uninstall()
    elif a.cmd == "restart":
        r = _launchctl("kickstart", "-k", f"{_domain()}/{LABEL}")
        print("รีสตาร์ทแล้ว" if r.returncode == 0 else f"รีสตาร์ทไม่ได้: {r.stderr.strip() or 'ยังไม่ได้ติดตั้ง'}")
    else:
        status()


if __name__ == "__main__":
    main()
