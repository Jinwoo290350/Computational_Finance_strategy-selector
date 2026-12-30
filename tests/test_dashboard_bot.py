"""หน้า Bot Paper แสดงไม้ที่เปิด/ปิด, equity, ผลต่อกลยุทธ์ — โดยไม่แตะไฟล์บัญชีจริงและไม่ดึงราคาจากเน็ต"""

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from cfl.agent import tools  # noqa: E402
from cfl.agent.paper import PaperBroker  # noqa: E402
from cfl.fx import instruments  # noqa: E402
from cfl.scripts import bot_service  # noqa: E402

PAGE = str(Path(__file__).resolve().parents[1] / "pages/2_Bot_Paper.py")


def test_bot_page_renders_positions(tmp_path, monkeypatch):
    fx = instruments.load()
    inst = fx.instruments["XAUUSD"]
    b = PaperBroker(tmp_path / "paper.json")
    t0 = pd.Timestamp("2026-12-29 14:00", tz="UTC")
    p = b.open(inst, 1, 0.1, 3500, 0.35, sl=3490, tp=3520, now=t0, strategy="gold_a",
               plan={"bot": True, "expected_r": 0.12})
    b.close(inst, p, 3520, t0 + pd.Timedelta(hours=2), "tp")
    b.open(inst, -1, 0.2, 3560, 0.35, sl=3570, tp=3540, now=t0 + pd.Timedelta(hours=20), strategy="ema_ny_trend")

    cfg = tools.AgentConfig(paper={"start_balance": 10_000, "state_file": str(b.path)},
                            bot={"governor": {"state_file": str(tmp_path / "gov.json")},
                                 "stop_file": str(tmp_path / "STOP")})
    monkeypatch.setattr(tools.AgentConfig, "load", classmethod(lambda cls, path=None: cfg))
    monkeypatch.setattr(tools.Market, "live_prices",
                        lambda self, i: pd.DataFrame({"close": [3555.0]}, index=[pd.Timestamp.now(tz="UTC")]))
    monkeypatch.setattr(bot_service, "running_pid", lambda: 4242)
    monkeypatch.setattr(bot_service, "LOG", tmp_path / "bot.log")
    (tmp_path / "bot.log").write_text("[Wed 15:42] แท่งใหม่ XAUUSD 15:15\n")

    at = AppTest.from_file(PAGE, default_timeout=30).run()
    assert not at.exception
    assert "pid 4242" in at.success[0].value
    m = {x.label: x.value for x in at.metric}
    closed_pnl = b.positions[0].pnl_usd
    assert closed_pnl > 0
    assert m["Balance"] == f"${10_000 + closed_pnl:,.2f}"
    open_pnl = b.positions[1].pnl_at(inst, 3555.0)                 # sell 3559.825 → 3555 = กำไร
    assert m["Unrealized"] == f"${open_pnl:+,.2f}"
    tables = [d.value for d in at.dataframe]
    assert tables[0]["กลยุทธ์"].tolist() == ["ema_ny_trend"]          # ไม้เปิด
    assert "gold_a" in tables[1].index                               # ผลต่อกลยุทธ์
    assert tables[2]["ออกด้วย"].tolist() == ["tp"]                    # ไม้ที่ปิด
    assert PaperBroker(b.path).balance == b.balance                  # หน้าเว็บไม่เขียนไฟล์บัญชี
