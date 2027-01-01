"""Evidence-returning table-row lookup (agent layer, step 1).

Same row-selection logic as ``crag_pipeline._direct_value`` (proved identical by
tests/test_evidence.py), but instead of a bare number it returns an ``Evidence``
record: the value, every number in the row, the exact row text, which chunk it
came from and which column was used.  The verifier needs that provenance.

Nothing here calls an LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------- row parsing
GENERIC_TAILS = ("net sales", "revenues", "revenue", "expenses", "expense", "sales")
_REV_ALIASES = ["total net sales", "total revenue", "total revenues", "net sales"]
_GENERIC_REV = ("revenue", "revenues", "sales", "net sales", "net revenue",
                "total sales", "total revenue", "total revenues")
_NUMTOK = re.compile(r"[ \t\r\n|$(]*(\d[\d,]*\.?\d*)[ \t]*\)?[ \t]*(%?)")


def core_key(sq: str) -> str:
    k = sq.strip()
    for g in GENERIC_TAILS:
        if k.endswith(" " + g):
            rest = k[: -len(g)].strip()
            if rest and rest not in ("total", "net") and not rest.endswith(" of"):
                return rest
            break
    return k


def key_candidates(sq: str) -> List[str]:
    base = sq.strip()
    if base in _GENERIC_REV:
        return _REV_ALIASES + [base]
    out: List[str] = []
    for k in (base, core_key(sq)):
        if k and k not in out:
            out.append(k)
    return out


def parse_row(text: str, start: int) -> Tuple[List[float], int]:
    """Read up to 4 numbers after ``start``; stop at a % token.
    A number written in parentheses, e.g. "(5,001)", is returned negative.
    Returns (values, index just after the last accepted number)."""
    vals: List[float] = []
    i = start
    end = start
    while len(vals) < 4:
        m = _NUMTOK.match(text, i)
        if not m or m.group(2) == "%":
            break
        raw = m.group(1).rstrip(".,")
        try:
            number = float(raw.replace(",", ""))
        except ValueError:
            break
        vals.append(-number if _in_parentheses(text, m.start(1), m.end(1)) else number)
        i = m.end()
        end = i
    return vals, end


def _in_parentheses(text: str, first: int, last: int) -> bool:
    """True if text[first:last] is wrapped as "( 5,001 )".  Looks backwards from
    the number because the label pattern may already have consumed the "("."""
    i = first - 1
    while i >= 0 and text[i] in " \t\r\n$|":
        i -= 1
    if i < 0 or text[i] != "(":
        return False
    return text[last:].lstrip(" \t").startswith(")")


# ----------------------------------------------------------------- records
@dataclass(frozen=True)
class Row:
    label: str                 # label key that matched, e.g. "total net sales"
    values: Tuple[float, ...]  # every number parsed from the row, left to right
    column: int                # index used (0 = latest fiscal year)
    value: float               # values[column]
    row_text: str              # exact text: label + numbers as they appear
    doc_id: object
    rank: int                  # position of the chunk in the retrieval list
    section: str               # chunk metadata type ("table" / "text")


@dataclass(frozen=True)
class Evidence:
    ticker: str
    metric: str                # cleaned metric phrase that was searched
    fiscal_year: int
    unit: str                  # "USD_millions" | "USD_per_share"
    row: Row

    @property
    def value(self) -> float:
        return self.row.value


@dataclass(frozen=True)
class FetchResult:
    evidence: Optional[Evidence]
    reason: str                # "ok" | "year_out_of_range" | "no_row"


def lookup_row(chunks: Sequence[dict], sq: str, idx: int, n: int = 20) -> Optional[Row]:
    """Same selection rule as crag_pipeline._direct_value (which ignores signs,
    so rows are ranked by magnitude; the returned values keep their sign):
    among rows whose label matches and that have more than ``idx`` numbers,
    the largest first number wins (consolidated total before segments); ties go
    to the better-ranked chunk, then to the smaller selected value."""
    for key in key_candidates(sq):
        row = _lookup_key(chunks, key, idx, n)
        if row is not None:
            return row
    return None


def _lookup_key(chunks, key: str, idx: int, n: int) -> Optional[Row]:
    words = key.split()
    if not words or max(len(w) for w in words) < 3:
        return None
    body = r"\W+".join(re.escape(w) for w in words)
    pat = re.compile(r"(?<![A-Za-z])" + body + r"[ \t\r\n|:$(]*(?=\d)", re.I)
    cands = []
    for rank, c in enumerate(chunks[:n]):
        text = c.get("text", "")
        for m in pat.finditer(text):
            vals, end = parse_row(text, m.end())
            if len(vals) >= 2 and len(vals) > idx:
                order = (-abs(vals[0]), rank, abs(vals[idx]))
                cands.append((order, m.start(), vals, end, c, rank))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0])
    _, start, vals, end, c, rank = cands[0]
    text = c.get("text", "")
    row_text = re.sub(r"\s+", " ", text[start:end]).strip()
    if row_text.count("(") > row_text.count(")"):
        row_text += ")"                     # keep the closing bracket in the quote
    return Row(label=key, values=tuple(vals), column=idx, value=vals[idx],
               row_text=row_text,
               doc_id=c.get("doc_id"), rank=rank,
               section=(c.get("metadata") or {}).get("type", ""))


# ----------------------------------------------------------------- retriever
class EvidenceRetriever:
    """Fetch one number (ticker, metric phrase, fiscal year) with provenance.

    ``hybrid`` is anything with ``retrieve(query, top_k, ticker_filter)`` (the
    HybridRetriever in production, a fake in tests).  ``latest_fy(ticker)``
    tells which fiscal year is the first column of the filing's tables.
    """

    def __init__(self, hybrid, latest_fy: Callable[[str], int], top_k: int = 50):
        self.hybrid = hybrid
        self.latest_fy = latest_fy
        self.top_k = top_k

    def fetch(self, ticker: str, metric: str, fiscal_year: int) -> FetchResult:
        ticker = ticker.upper()
        gap = self.latest_fy(ticker) - fiscal_year
        if not 0 <= gap <= 2:
            return FetchResult(None, "year_out_of_range")
        chunks = self.hybrid.retrieve(query=metric, top_k=self.top_k, ticker_filter=ticker)
        if "pro forma" not in metric.lower():
            chunks = [c for c in chunks if "pro forma" not in c.get("text", "").lower()]
        row = lookup_row(chunks, metric, gap, self.top_k)
        if row is None:
            return FetchResult(None, "no_row")
        unit = "USD_per_share" if re.search(r"per share|earnings per|eps", metric.lower()) \
            else "USD_millions"
        return FetchResult(Evidence(ticker, metric, fiscal_year, unit, row), "ok")
