"""กลยุทธ์ในเครื่อง — ไฟล์ .py ในโฟลเดอร์ที่ gitignore (default local/strategies/) ที่บอทโหลดเพิ่มจากคลัง

ใช้กับไอเดียที่ภาษากฎเขียนไม่ได้ (เช่นต้องใช้แท่ง H1/กรอบรายวัน) หรือไอเดียที่ยังไม่ควรขึ้น repo สาธารณะ
ไฟล์ต้องมี STRATEGIES = [obj, ...] โดย obj มี:
    key: str, label: str, hypothesis: str (ไม่บังคับ)
    setup(df_m15) -> cfl.fx.engine.Setup    (index เดียวกับ df, signal ณ close ของแท่ง M15 — ห้ามมองอนาคต)

ไฟล์ในโฟลเดอร์นี้ถูกรันเป็นโค้ด Python — ใส่เฉพาะไฟล์ที่เขียนเอง/อ่านแล้ว
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


class LocalStrategyError(RuntimeError):
    pass


def load(folder: Path) -> list:
    if not folder.is_dir():
        return []
    out, seen = [], set()
    for f in sorted(folder.glob("*.py")):
        if f.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(f"cfl_local_{f.stem}", f)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as e:  # noqa: BLE001
            raise LocalStrategyError(f"{f.name}: โหลดไม่ได้ — {e}") from e
        for obj in getattr(mod, "STRATEGIES", []):
            for attr in ("key", "label", "setup"):
                if not hasattr(obj, attr):
                    raise LocalStrategyError(f"{f.name}: {obj!r} ไม่มี {attr}")
            if obj.key in seen:
                raise LocalStrategyError(f"{f.name}: key {obj.key} ซ้ำ")
            seen.add(obj.key)
            out.append(obj)
    return out
