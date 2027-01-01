"""Read numeric facts from an SEC inline-XBRL (iXBRL) 10-K filing.

This is the *independent* source of truth used by the verifier and by the
test-set builder.  It never touches the RAG index: it parses the tagged
numbers straight out of the raw filing HTML.

Main entry points
-----------------
Filing.from_file(path)                  parse a filing
Filing.fiscal_years()                   {fiscal_year: period_end_date}
Filing.value(concept, fy, dims=None)    raw value (USD, shares ...) or None
Filing.reported(concept, fy, dims=None) USD -> millions, per-share -> dollars
Filing.metric(name, fy, dims=None)      (concept, value in reported units) via
                                        the priority list in concepts.CONCEPTS
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup

from src.validation.concepts import CONCEPTS

Dims = Tuple[Tuple[str, str], ...]


class AmbiguousFact(Exception):
    """Two different values were tagged for the same concept/period/dimensions."""


@dataclass(frozen=True)
class Fact:
    concept: str            # e.g. "us-gaap:Revenues"
    value: float            # raw value after scale and sign (dollars, shares ...)
    start: Optional[date]   # None for instant facts
    end: date               # period end (or the instant)
    instant: bool
    dims: Dims              # sorted ((axis, member), ...) ; () = consolidated
    unit: str               # 'usd', 'usd_per_share', 'shares', 'pure', ...
    decimals: int = 0       # XBRL precision: -6 = millions, 2 = cents; INF -> 99

    @property
    def days(self) -> Optional[int]:
        return None if self.instant else (self.end - self.start).days


_ZERO_WORDS = {"", "-", "\u2013", "\u2014", "no", "none", "nil"}
_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


def _decimals(text: Optional[str]) -> int:
    try:
        return int(text)
    except (TypeError, ValueError):
        return 99          # "INF" or missing: treat as exact


def _parse_date(text: str) -> date:
    return datetime.strptime(text.strip(), "%Y-%m-%d").date()


def _number(text: str, fmt: str) -> Optional[float]:
    """Parse the visible text of a nonFraction tag. None if unparseable."""
    fmt = (fmt or "").lower()
    t = text.strip()
    if t.lower() in _WORDS:
        return float(_WORDS[t.lower()])
    if "fixed-zero" in fmt or "zerodash" in fmt or t.lower() in _ZERO_WORDS:
        return 0.0
    t = t.replace("\u00a0", "").replace(" ", "")
    if "comma-decimal" in fmt or "numcommadecimal" in fmt:
        t = t.replace(".", "").replace(",", ".")
    else:
        t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def _parse_contexts(soup) -> Dict[str, dict]:
    out = {}
    for c in soup.find_all("xbrli:context"):
        cid = c.get("id")
        per = c.find("xbrli:period")
        if not cid or per is None:
            continue
        inst = per.find("xbrli:instant")
        dims = []
        seg = c.find("xbrli:segment")
        if seg is not None:
            for m in seg.find_all(["xbrldi:explicitmember", "xbrldi:typedmember"]):
                dims.append((m.get("dimension", ""), m.get_text(strip=True)))
        d = tuple(sorted(dims))
        if inst is not None:
            e = _parse_date(inst.get_text())
            out[cid] = dict(start=None, end=e, instant=True, dims=d)
        else:
            s, e = per.find("xbrli:startdate"), per.find("xbrli:enddate")
            if s is None or e is None:
                continue
            out[cid] = dict(start=_parse_date(s.get_text()),
                            end=_parse_date(e.get_text()), instant=False, dims=d)
    return out


def _parse_units(soup) -> Dict[str, str]:
    out = {}
    for u in soup.find_all("xbrli:unit"):
        uid = u.get("id")
        if not uid:
            continue
        if u.find("xbrli:divide") is not None:
            kind = "usd_per_share"
        else:
            m = u.find("xbrli:measure")
            txt = (m.get_text(strip=True) if m else "").lower()
            kind = ("usd" if txt.endswith("usd") else
                    "shares" if txt.endswith("shares") else
                    "pure" if txt.endswith("pure") else txt or uid)
        out[uid] = kind
    return out


def _norm(concept: str) -> str:
    return concept if ":" in concept else f"us-gaap:{concept}"


class Filing:
    def __init__(self, facts: List[Fact], dei_end: date, dei_fy: int,
                 skipped: List[str]):
        self.facts = facts
        self.dei_end = dei_end
        self.dei_fy = dei_fy
        self.skipped = skipped          # unparseable tags (should be empty)
        self._fy_end = self._build_fiscal_years()
        self._index: Dict[str, List[Fact]] = {}
        for f in facts:
            self._index.setdefault(f.concept, []).append(f)

    # ---------- construction ----------
    @classmethod
    def from_html(cls, html: str) -> "Filing":
        soup = BeautifulSoup(html, "html.parser")
        ctxs, units = _parse_contexts(soup), _parse_units(soup)

        # dei: fiscal-year focus and the period end of the reporting context
        dei_fy = dei_end = None
        for t in soup.find_all("ix:nonnumeric"):
            if t.get("name") == "dei:DocumentFiscalYearFocus":
                m = re.search(r"\d{4}", t.get_text())
                c = ctxs.get(t.get("contextref"))
                if m and c:
                    dei_fy, dei_end = int(m.group()), c["end"]
                    break
        if dei_fy is None:
            raise ValueError("DocumentFiscalYearFocus not found - not an iXBRL 10-K?")

        facts: List[Fact] = []
        skipped: List[str] = []
        for t in soup.find_all("ix:nonfraction"):
            if (t.get("xsi:nil") or "").lower() == "true":
                continue
            c = ctxs.get(t.get("contextref"))
            if c is None:
                skipped.append(f"{t.get('name')}: unknown context")
                continue
            num = _number(t.get_text(), t.get("format", ""))
            if num is None:
                skipped.append(f"{t.get('name')}: {t.get_text()[:20]!r}")
                continue
            try:
                scale = int(t.get("scale", "0") or 0)
            except ValueError:
                scale = 0
            val = num * (10 ** scale)
            if t.get("sign") == "-":
                val = -val
            facts.append(Fact(t.get("name", ""), val, c["start"], c["end"],
                              c["instant"], c["dims"],
                              units.get(t.get("unitref"), t.get("unitref", "")),
                              _decimals(t.get("decimals"))))
        return cls(facts, dei_end, dei_fy, skipped)

    @classmethod
    def from_file(cls, path) -> "Filing":
        return cls.from_html(Path(path).read_text(encoding="utf-8", errors="replace"))

    # ---------- fiscal years ----------
    def _build_fiscal_years(self) -> Dict[int, date]:
        """Annual (350-380 day), undimensioned duration facts ending on or
        before the reporting date define the fiscal years.  Years are keyed
        relative to DocumentFiscalYearFocus, counting back by ~365.25 days
        (tolerance 12 days, which covers Apple's 52/53-week years)."""
        ends = {f.end for f in self.facts
                if not f.instant and not f.dims and 350 <= f.days <= 380
                and f.end <= self.dei_end}
        out: Dict[int, date] = {}
        for e in sorted(ends, reverse=True):
            back = (self.dei_end - e).days
            k = round(back / 365.25)
            if abs(back - k * 365.25) <= 12 and (self.dei_fy - k) not in out:
                out[self.dei_fy - k] = e
        return out

    def fiscal_years(self) -> Dict[int, date]:
        return dict(self._fy_end)

    @property
    def latest_fy(self) -> int:
        return self.dei_fy

    def fiscal_year_end(self, fy: int) -> date:
        if fy not in self._fy_end:
            raise KeyError(f"fiscal year {fy} not present in this filing "
                           f"(have {sorted(self._fy_end)})")
        return self._fy_end[fy]

    # ---------- lookups ----------
    def facts_for(self, concept: str, fy: int, dims: Optional[dict] = None) -> List[Fact]:
        """Facts for `concept` in fiscal year `fy`.  dims=None -> consolidated
        (no dimensions); dims={axis: member} -> exactly those dimensions."""
        if fy not in self._fy_end:
            return []
        end = self._fy_end[fy]
        want: Dims = tuple(sorted((dims or {}).items()))
        out = []
        for f in self._index.get(_norm(concept), []):
            if f.dims != want or f.end != end:
                continue
            if f.instant or 350 <= f.days <= 380:
                out.append(f)
        return out

    def value(self, concept: str, fy: int, dims: Optional[dict] = None) -> Optional[float]:
        fs = self.facts_for(concept, fy, dims)
        if not fs:
            return None
        # A narrative "$1.42 billion" is tagged coarser (decimals -7) than the
        # statement figure (-6).  Keep only the most precise facts.
        best = max(f.decimals for f in fs)
        vals = {f.value for f in fs if f.decimals == best}
        if len(vals) > 1:
            raise AmbiguousFact(f"{concept} FY{fy} dims={dims}: {sorted(vals)}")
        return vals.pop()

    def reported(self, concept: str, fy: int, dims: Optional[dict] = None) -> Optional[float]:
        """USD -> millions; per-share -> dollars; anything else raw."""
        fs = self.facts_for(concept, fy, dims)
        if not fs:
            return None
        v = self.value(concept, fy, dims)
        return v / 1e6 if fs[0].unit == "usd" else v

    def metric(self, name: str, fy: int, dims: Optional[dict] = None
               ) -> Optional[Tuple[str, float]]:
        """First concept in CONCEPTS[name] that has a value -> (concept, value)."""
        for concept in CONCEPTS[name]:
            v = self.reported(concept, fy, dims)
            if v is not None:
                return concept, v
        return None
