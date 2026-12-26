"""ภาษากฎเล็กๆ ให้ agent แปลง "ไอเดียเป็นภาษาคน" → strategy ที่ backtest ได้ทันที

ตัวอย่าง rule (dict ที่ agent ส่งมา):
    {"long":  "crossover(ema20, ema50) and rsi > 50 and hour_ldn >= 8",
     "short": "crossunder(ema20, ema50) and rsi < 50 and hour_ldn >= 8",
     "sl_atr": 1.5, "tp_r": 2.0, "max_bars": 48}

ความปลอดภัย: ไม่ใช้ eval — parse ด้วย ast แล้วยอมเฉพาะ node/ชื่อ/ฟังก์ชันใน whitelist
ไม่มี look-ahead: ทุกฟีเจอร์/ฟังก์ชันมองย้อนหลังอย่างเดียว (shift บวก, rolling, ewm) และ engine
เข้าที่ open ของแท่งถัดไป — tests/test_agent.py มี mutation test ยืนยัน
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cfl.fx.engine import Setup
from cfl.fx.strategies import atr, ema, rsi, weekend_exit

MAX_WINDOW = 1000


# ------------------------------------------------------------------ ฟีเจอร์พื้นฐาน
def features(df: pd.DataFrame) -> dict[str, pd.Series]:
    c, h, lo = df["close"], df["high"], df["low"]
    idx = df.index
    sma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    f = {
        "open": df["open"], "high": h, "low": lo, "close": c,
        "ema9": ema(c, 9), "ema20": ema(c, 20), "ema50": ema(c, 50), "ema200": ema(c, 200),
        "sma20": sma20, "sma50": c.rolling(50).mean(),
        "rsi": rsi(c, 14), "atr": atr(df, 14),
        "bb_up": sma20 + 2 * sd20, "bb_mid": sma20, "bb_low": sma20 - 2 * sd20,
        # กรอบ N แท่ง "ก่อนหน้า" (ไม่รวมแท่งปัจจุบัน) — ใช้เช็ก breakout ได้ตรงๆ
        "hh20": h.shift(1).rolling(20).max(), "ll20": lo.shift(1).rolling(20).min(),
        "body": c - df["open"], "range": h - lo,
    }
    for name, tz in (("ny", "America/New_York"), ("ldn", "Europe/London"),
                     ("bkk", "Asia/Bangkok"), ("tky", "Asia/Tokyo")):
        t = idx.tz_convert(tz)
        f[f"hour_{name}"] = pd.Series(t.hour + t.minute / 60, index=idx)
    f["weekday"] = pd.Series(idx.tz_convert("America/New_York").weekday, index=idx)  # 0=จันทร์
    return f


FEATURE_DOC = {
    "open/high/low/close": "ราคาแท่ง M15 ปัจจุบัน",
    "ema9/ema20/ema50/ema200, sma20/sma50": "ค่าเฉลี่ยเคลื่อนที่ของ close",
    "rsi": "RSI(14)", "atr": "ATR(14) หน่วยราคา",
    "bb_up/bb_mid/bb_low": "Bollinger(20, 2)",
    "hh20/ll20": "high สูงสุด / low ต่ำสุด ของ 20 แท่งก่อนหน้า (ไม่รวมแท่งนี้)",
    "body/range": "close-open / high-low ของแท่งนี้",
    "hour_ny/hour_ldn/hour_bkk/hour_tky": "ชั่วโมงท้องถิ่นแบบทศนิยม (8.5 = 08:30)",
    "weekday": "0=จันทร์ … 4=ศุกร์ (เวลา NY)",
}
FUNC_DOC = {
    "lag(x, n)": "ค่า x เมื่อ n แท่งก่อน (n ≥ 1)",
    "highest(x, n) / lowest(x, n)": "max/min ของ x ใน n แท่งล่าสุด (รวมแท่งนี้)",
    "sma(x, n) / ema(x, n) / rsi(x, n) / atr(n)": "indicator ที่ปรับคาบเอง",
    "crossover(a, b) / crossunder(a, b)": "a ตัดขึ้น/ลง b ที่แท่งนี้",
    "abs(x), min(a, b), max(a, b)": "คณิตพื้นฐาน",
}


# ------------------------------------------------------------------ evaluator
class RuleError(ValueError):
    pass


def _int(v, name: str, lo: int = 1) -> int:
    if not isinstance(v, (int, float)) or isinstance(v, bool) or int(v) != v or not lo <= v <= MAX_WINDOW:
        raise RuleError(f"{name}: ต้องเป็นจำนวนเต็ม {lo}..{MAX_WINDOW}")
    return int(v)


def _series(v, idx) -> pd.Series:
    return v if isinstance(v, pd.Series) else pd.Series(v, index=idx, dtype=float)


class _Eval:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.idx = df.index
        self.names = features(df)
        self.funcs = {
            "lag": lambda x, n: _series(x, self.idx).shift(_int(n, "lag")),
            "highest": lambda x, n: _series(x, self.idx).rolling(_int(n, "highest")).max(),
            "lowest": lambda x, n: _series(x, self.idx).rolling(_int(n, "lowest")).min(),
            "sma": lambda x, n: _series(x, self.idx).rolling(_int(n, "sma")).mean(),
            "ema": lambda x, n: ema(_series(x, self.idx), _int(n, "ema")),
            "rsi": lambda x, n: rsi(_series(x, self.idx), _int(n, "rsi", 2)),
            "atr": lambda n: atr(self.df, _int(n, "atr")),
            "crossover": lambda a, b: self._cross(a, b, 1),
            "crossunder": lambda a, b: self._cross(a, b, -1),
            "abs": lambda x: abs(x),
            "min": lambda a, b: np.minimum(a, b),
            "max": lambda a, b: np.maximum(a, b),
        }

    def _cross(self, a, b, d):
        a, b = _series(a, self.idx), _series(b, self.idx)
        diff = (a - b) * d
        return (diff > 0) & (diff.shift(1) <= 0)

    def run(self, expr: str) -> pd.Series:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as e:
            raise RuleError(f"syntax error: {e.msg}") from None
        if not any(isinstance(x, ast.Name) and x.id in self.names for x in ast.walk(tree)):
            raise RuleError("expression ต้องอ้างถึงข้อมูลราคา/indicator อย่างน้อยหนึ่งตัว")
        out = self.visit(tree.body)
        if not isinstance(out, pd.Series):
            raise RuleError("expression ต้องให้ผลเป็นเงื่อนไขต่อแท่ง (ไม่ใช่ค่าคงที่)")
        return out.fillna(False).astype(bool)

    def visit(self, n):
        if isinstance(n, ast.BoolOp):
            vals = [self._bool(self.visit(v)) for v in n.values]
            out = vals[0]
            for v in vals[1:]:
                out = (out & v) if isinstance(n.op, ast.And) else (out | v)
            return out
        if isinstance(n, ast.UnaryOp):
            v = self.visit(n.operand)
            if isinstance(n.op, ast.Not):
                return ~self._bool(v)
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return v
        if isinstance(n, ast.BinOp):
            ops = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}
            f = ops.get(type(n.op))
            if f is not None:
                return f(self.visit(n.left), self.visit(n.right))
        if isinstance(n, ast.Compare):
            cmp = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater,
                   ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}
            left, out = self.visit(n.left), None
            for op, rc in zip(n.ops, n.comparators):
                f = cmp.get(type(op))
                if f is None:
                    raise RuleError(f"ไม่รองรับตัวเปรียบเทียบ {type(op).__name__}")
                right = self.visit(rc)
                r = self._bool(f(left, right))
                out = r if out is None else out & r
                left = right
            return out
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in self.funcs or n.keywords:
                raise RuleError(f"ฟังก์ชันที่ใช้ได้: {', '.join(self.funcs)}")
            try:
                return self.funcs[n.func.id](*[self.visit(a) for a in n.args])
            except TypeError:
                raise RuleError(f"{n.func.id}: จำนวน argument ไม่ถูก") from None
        if isinstance(n, ast.Name):
            if n.id in self.names:
                return self.names[n.id]
            if n.id in ("True", "False"):
                return n.id == "True"
            raise RuleError(f"ไม่รู้จักชื่อ '{n.id}' — ใช้ได้: {', '.join(self.names)}")
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, bool)):
            return n.value
        raise RuleError(f"ไม่รองรับ syntax: {type(n).__name__}")

    def _bool(self, v):
        if isinstance(v, pd.Series):
            return v.fillna(False).astype(bool) if v.dtype != bool else v
        if isinstance(v, np.ndarray):
            return pd.Series(v, index=self.idx).fillna(False).astype(bool)
        return pd.Series(bool(v), index=self.idx)


# ------------------------------------------------------------------ วินัยการค้นไอเดีย (แนว AlphaAgent)
MAX_COMPLEXITY = 40      # จำนวน node ของ AST รวม long+short — เกินนี้มักเป็นการ fit noise


def _exprs(rule: dict) -> list[str]:
    return [rule[k] for k in ("long", "short") if rule.get(k)]


def complexity(rule: dict) -> int:
    n = 0
    for e in _exprs(rule):
        try:
            n += sum(1 for x in ast.walk(ast.parse(e, mode="eval"))
                     if not isinstance(x, (ast.Load, ast.expr_context, ast.boolop, ast.cmpop,
                                           ast.operator, ast.unaryop, ast.Expression)))
        except SyntaxError:
            return MAX_COMPLEXITY + 1
    return n


def fingerprint(rule: dict) -> set[str]:
    """ชุด token ของกฎ (ชื่อ/ฟังก์ชัน/ตัวดำเนินการ/ค่าคงที่ปัดเศษ) แยกฝั่ง long/short — ไว้วัดว่าซ้ำไอเดียเดิมไหม"""
    out: set[str] = set()
    for side in ("long", "short"):
        e = rule.get(side)
        if not e:
            continue
        try:
            tree = ast.parse(e, mode="eval")
        except SyntaxError:
            continue
        for x in ast.walk(tree):
            if isinstance(x, ast.Name):
                out.add(f"{side}:n:{x.id}")
            elif isinstance(x, ast.Constant) and isinstance(x.value, (int, float)):
                out.add(f"{side}:c:{float(x.value):.3g}")
            elif isinstance(x, (ast.cmpop, ast.operator, ast.boolop)):
                out.add(f"{side}:o:{type(x).__name__}")
    for k in ("sl_atr", "tp_r"):
        if k in rule:
            out.add(f"{k}:{float(rule[k]):.2g}")
    return out


def similarity(a: dict, b: dict) -> float:
    fa, fb = fingerprint(a), fingerprint(b)
    return len(fa & fb) / len(fa | fb) if fa | fb else 0.0


# ------------------------------------------------------------------ rule → Setup
@dataclass
class Rule:
    long: str | None = None
    short: str | None = None
    sl_atr: float = 1.5
    tp_r: float = 2.0
    max_bars: int = 48
    edge: bool = True            # เข้าเฉพาะแท่งแรกที่เงื่อนไขเปลี่ยนเป็นจริง
    one_per_day: bool = False
    exit_on_reverse: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "Rule":
        known = set(cls.__dataclass_fields__)
        extra = set(d) - known
        if extra:
            raise RuleError(f"field ไม่รู้จัก: {sorted(extra)}")
        r = cls(**d)
        if not (r.long or r.short):
            raise RuleError("ต้องมี long หรือ short อย่างน้อยหนึ่งข้อ")
        if not 0.1 <= r.sl_atr <= 10 or not 0.2 <= r.tp_r <= 20 or not 1 <= r.max_bars <= 2000:
            raise RuleError("sl_atr 0.1–10, tp_r 0.2–20, max_bars 1–2000")
        return r


def build_setup(df: pd.DataFrame, rule: Rule) -> Setup:
    ev = _Eval(df)
    zero = pd.Series(False, index=df.index)
    lg = ev.run(rule.long) if rule.long else zero
    sh = ev.run(rule.short) if rule.short else zero
    if rule.edge:
        lg = lg & ~lg.shift(1, fill_value=False)
        sh = sh & ~sh.shift(1, fill_value=False)
    sig = lg.astype(int) - sh.astype(int)          # จริงทั้งคู่ = 0 (ไม่ชัด ไม่เข้า)
    if rule.one_per_day:
        day = np.asarray(df.index.tz_convert("America/New_York").date)
        trig = sig != 0
        sig = sig.where(trig & (trig.astype(int).groupby(day).cumsum() == 1), 0)
    sl = ev.names["atr"] * rule.sl_atr
    return Setup(sig, sl, tp_r=rule.tp_r, max_bars=rule.max_bars,
                 exit_mask=weekend_exit(df.index), exit_on_reverse=rule.exit_on_reverse)
