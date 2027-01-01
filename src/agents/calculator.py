"""All arithmetic of the agent system (agent layer, step 2).

The LLM never does maths.  Every result is a ``Calculation`` that keeps its
operation and inputs, so the verifier can redo it with ``recompute()``.

Rules
-----
* Money inputs are USD millions; per-share inputs are USD per share.
* growth / CAGR need a positive starting value; a ratio needs a positive
  denominator.  Anything else raises CalcError instead of returning a number
  that would look right and mean nothing.
* No rounding here.  Rounding happens only when the writer prints.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

MONEY = "USD_millions"
PER_SHARE = "USD_per_share"
PERCENT = "percent"
POINTS = "percentage_points"


class CalcError(ValueError):
    """The calculation is not meaningful for these inputs."""


@dataclass(frozen=True)
class Operand:
    ticker: str
    metric: str
    fiscal_year: int
    value: float
    unit: str

    @classmethod
    def from_evidence(cls, ev) -> "Operand":
        return cls(ev.ticker, ev.metric, ev.fiscal_year, ev.value, ev.unit)


@dataclass(frozen=True)
class Calculation:
    op: str                       # growth | cagr | ratio | difference
    operands: Tuple[Operand, ...]
    value: float
    unit: str


@dataclass(frozen=True)
class Comparison:
    winner: Optional[str]         # ticker with the larger value; None if equal
    difference: float             # absolute gap
    unit: str                     # unit of the gap
    values: Tuple[Tuple[str, float], ...]


def _finite(*ops: Operand) -> None:
    for o in ops:
        if not math.isfinite(o.value):
            raise CalcError(f"non-finite input: {o}")


def _compute(op: str, a: Operand, b: Operand) -> Tuple[float, str]:
    _finite(a, b)
    if a.unit != b.unit:
        raise CalcError(f"unit mismatch: {a.unit} vs {b.unit}")
    if op == "difference":                      # a - b
        return a.value - b.value, POINTS if a.unit == PERCENT else a.unit
    if op == "ratio":                           # a as % of b
        if b.value <= 0:
            raise CalcError("denominator must be positive")
        return a.value / b.value * 100, PERCENT
    # growth and cagr: a = earlier year, b = later year, same company and metric
    if (a.ticker, a.metric) != (b.ticker, b.metric):
        raise CalcError("growth needs the same company and metric")
    years = b.fiscal_year - a.fiscal_year
    if years <= 0:
        raise CalcError("the first value must be from an earlier year")
    if a.value <= 0:
        raise CalcError("starting value must be positive")
    if op == "growth":
        return (b.value / a.value - 1) * 100, PERCENT
    if op == "cagr":
        if b.value < 0:
            raise CalcError("CAGR is undefined for a negative end value")
        return ((b.value / a.value) ** (1 / years) - 1) * 100, PERCENT
    raise CalcError(f"unknown operation: {op}")


def _make(op: str, a: Operand, b: Operand) -> Calculation:
    value, unit = _compute(op, a, b)
    return Calculation(op, (a, b), value, unit)


def growth(earlier: Operand, later: Operand) -> Calculation:
    """Percentage change from earlier to later (negative = decline)."""
    return _make("growth", earlier, later)


def cagr(first: Operand, last: Operand) -> Calculation:
    """Compound annual growth rate, in percent."""
    return _make("cagr", first, last)


def ratio(part: Operand, whole: Operand) -> Calculation:
    """part as a percentage of whole (margins, tax rate, R&D intensity).
    Both must belong to the same company and fiscal year."""
    if (part.ticker, part.fiscal_year) != (whole.ticker, whole.fiscal_year):
        raise CalcError("a ratio needs the same company and fiscal year")
    return _make("ratio", part, whole)


def difference(a: Operand, b: Operand) -> Calculation:
    """a - b (signed)."""
    return _make("difference", a, b)


def recompute(calc: Calculation) -> float:
    """Redo a calculation from its inputs (used by the verifier)."""
    return _compute(calc.op, *calc.operands)[0]


def compare(a, b) -> Comparison:
    """Which of two companies is larger, and by how much.  Accepts two Operands
    (money or per-share) or two ratio/growth Calculations (gap in points)."""
    def parts(x):
        if isinstance(x, Operand):
            return x.ticker, x.value, x.unit, x.unit
        return x.operands[0].ticker, x.value, x.unit, POINTS if x.unit == PERCENT else x.unit

    ta, va, ua, gap_unit = parts(a)
    tb, vb, ub, _ = parts(b)
    if ua != ub:
        raise CalcError(f"unit mismatch: {ua} vs {ub}")
    if ta == tb:
        raise CalcError("a comparison needs two different companies")
    if not (math.isfinite(va) and math.isfinite(vb)):
        raise CalcError("non-finite input")
    winner = None if va == vb else (ta if va > vb else tb)
    return Comparison(winner, abs(va - vb), gap_unit, ((ta, va), (tb, vb)))


def trend(operands: Sequence[Operand]) -> Tuple[Operand, ...]:
    """The same company and metric over several years, oldest first."""
    ops = tuple(sorted(operands, key=lambda o: o.fiscal_year))
    if len(ops) < 2:
        raise CalcError("a trend needs at least two years")
    if len({(o.ticker, o.metric, o.unit) for o in ops}) != 1:
        raise CalcError("a trend needs one company, metric and unit")
    if len({o.fiscal_year for o in ops}) != len(ops):
        raise CalcError("duplicate year in trend")
    _finite(*ops)
    return ops
