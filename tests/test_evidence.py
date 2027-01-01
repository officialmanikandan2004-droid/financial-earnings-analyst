"""Tests for src/agents/evidence.py.

1. The new lookup must pick the same number as the old
   crag_pipeline._direct_value, on hand-made edge cases and on real chunks.
   The one intended difference: numbers in parentheses are now negative, so
   magnitudes are compared here and signs are tested separately.
2. The extra provenance (row text, doc id, column) must be right.
Run from the project root:  python -m pytest tests -q
"""
import json
import re
from pathlib import Path

import pytest

from src.agents.evidence import (Evidence, EvidenceRetriever, FetchResult,
                                 lookup_row, parse_row)

ROOT = Path(__file__).resolve().parent.parent
old = pytest.importorskip("src.pipeline.crag_pipeline")   # needs ollama/qdrant installed


def C(text, doc_id="d", typ="table"):
    return {"doc_id": doc_id, "text": text, "metadata": {"type": typ}}


# --------------------------------------------------------------- 1a. synthetic
CASES = [
    # (name, chunks, key, idx)
    ("basic", [C("Total net sales $ 416,161 $ 391,035 $ 383,285")], "total net sales", 0),
    ("prior year", [C("Total net sales $ 416,161 $ 391,035 $ 383,285")], "total net sales", 1),
    ("two years back", [C("Total net sales $ 416,161 $ 391,035 $ 383,285")], "total net sales", 2),
    ("idx too large (balance sheet, 2 cols)", [C("Total assets $ 359,241 $ 364,980")], "total assets", 2),
    ("stops at percent", [C("Research and development $ 34,550 10 % $ 31,370 5 % $ 29,915")], "research and development", 0),
    ("consolidated beats segment", [C("Automotive sales 65,821 66,000 70,000"),
                                     C("Automotive sales 99,000 98,000 97,000")], "automotive sales", 0),
    ("segment smaller, later chunk", [C("Services 109,158 96,169 85,200"),
                                       C("Services 5,000 4,000 3,000")], "services", 0),
    ("tie on first number -> better rank, then smaller selected", [
        C("Widget 100 90 80"), C("Widget 100 70 60")], "widget", 1),
    ("tie same rank different rows", [C("Widget 100 90 80 Widget 100 70 60")], "widget", 1),
    ("generic revenue aliases", [C("Total net sales 1,000 900 800"), C("Net sales 5,000 4,000 3,000")], "revenue", 0),
    ("generic 'sales' key", [C("Total net sales 1,000 900 800")], "sales", 0),
    ("core key strips generic tail", [C("Research and development 34,550 31,370 29,915")],
     "research and development expense", 0),
    ("dollar and parens", [C("Provision for income taxes $ (1,423 ) 1,837 (5,001 )")], "provision for income taxes", 0),
    ("EPS decimals", [C("Diluted $ 7.46 $ 6.08 $ 6.13")], "diluted", 0),
    ("single number row ignored", [C("Total net sales 416,161")], "total net sales", 0),
    ("label inside longer word ignored", [C("Subtotal net sales 9 9 9")], "total net sales", 0),
    ("no match", [C("nothing here 1 2 3")], "total net sales", 0),
    ("too-short key", [C("a 1 2 3")], "a", 0),
    ("pipes and newlines", [C("Total liabilities |\n 285,508 |\n 308,030")], "total liabilities", 1),
    ("four numbers cap", [C("Item 1 2 3 4 5 6")], "item", 3),
    ("empty chunks", [], "total net sales", 0),
    ("window n cut-off", [C("filler")] * 25 + [C("Total net sales 1 1 1 ")], "total net sales", 0),
    ("row is the LAST chunk inside the window (index n-1)",
     [C("filler")] * 19 + [C("Total net sales 7 6 5")], "total net sales", 0),
    ("row is the FIRST chunk outside the window (index n)",
     [C("filler")] * 20 + [C("Total net sales 7 6 5")], "total net sales", 0),
]


@pytest.mark.parametrize("name,chunks,key,idx", CASES, ids=[c[0] for c in CASES])
def test_same_number_as_old_lookup_synthetic(name, chunks, key, idx):
    want = old._direct_value(chunks, key, idx, 20)
    row = lookup_row(chunks, key, idx, 20)
    got = None if row is None else abs(row.value)
    assert got == want, (name, got, want)


def test_parse_row_matches_old_parse_row():
    for text in ["1,234 5,678 9", "  $ 7.46 $ 6.08", "10 % 20", "abc", "5,000 ) 3,000 (", "1 2 3 4 5"]:
        vals, end = parse_row(text, 0)
        assert [abs(v) for v in vals] == old._parse_row(text, 0)
        assert 0 <= end <= len(text)


# --------------------------------------------------------------- 1b. real chunks
INDEX = ROOT / "data" / "cache" / "bm25_index.json"
needs_index = pytest.mark.skipif(not INDEX.exists(), reason="BM25 index not found")


def _questions():
    """Every benchmark question text we have: dev scripts + frozen set (as plain inputs)."""
    out = []
    for fn in ("run_benchmark", "heldout_benchmark", "fresh_benchmark", "stress_test"):
        p = ROOT / "scripts" / f"{fn}.py"
        if p.exists():
            for q in re.findall(r'"((?:What|How)[^"]*\?)"', p.read_text(encoding="utf-8-sig")):
                out.append(q)
    fs = ROOT / "eval" / "final_set_v1.json"
    if fs.exists():
        out += [q["question"] for q in json.loads(fs.read_text(encoding="utf-8"))["questions"]]
    return out


@needs_index
def test_same_number_as_old_lookup_on_real_chunks():
    from src.retrieval.bm25_retriever import BM25Retriever
    b = BM25Retriever()
    assert b.load()
    qs = _questions()
    assert len(qs) > 60
    compared = diff = nonnull = 0
    for q in qs:
        t = next((k for k, n in (("AAPL", "apple"), ("MSFT", "microsoft"), ("TSLA", "tesla"))
                  if n in q.lower()), None)
        tickers = [t] if t else ["AAPL", "MSFT", "TSLA"]
        sq = old._metric_query(q)
        for tk in tickers:
            chunks = b.retrieve(sq, top_k=50, ticker_filter=tk)
            for idx in (0, 1, 2):
                want = old._direct_value(chunks, sq, idx, 50)
                row = lookup_row(chunks, sq, idx, 50)
                got = None if row is None else abs(row.value)
                compared += 1
                nonnull += want is not None
                if got != want:
                    diff += 1
                    print("DIFF", tk, idx, sq, got, want)
    assert diff == 0
    assert compared > 200 and nonnull > 100     # the sweep really exercised matches


# --------------------------------------------------------------- 2. provenance
def test_row_provenance_fields():
    chunks = [C("noise"), C("Statement: Total net sales $ 416,161 $ 391,035 $ 383,285 Next item", "d7", "table")]
    r = lookup_row(chunks, "total net sales", 1, 20)
    assert r.values == (416161.0, 391035.0, 383285.0)
    assert (r.column, r.value, r.doc_id, r.rank, r.section) == (1, 391035.0, "d7", 1, "table")
    assert r.row_text == "Total net sales $ 416,161 $ 391,035 $ 383,285"
    for v in r.values:                      # every number is visible in the quoted row
        assert f"{int(v):,}" in r.row_text


class FakeHybrid:
    def __init__(self, chunks):
        self.chunks, self.calls = chunks, []

    def retrieve(self, query, top_k, ticker_filter):
        self.calls.append((query, top_k, ticker_filter))
        return self.chunks


def _retriever(chunks, latest=2025):
    return EvidenceRetriever(FakeHybrid(chunks), lambda t: latest)


def test_fetch_ok_and_unit():
    er = _retriever([C("Total net sales 416,161 391,035 383,285"),
                     C("Diluted earnings per share 7.46 6.08 6.13")])
    res = er.fetch("aapl", "total net sales", 2024)
    assert res.reason == "ok" and isinstance(res.evidence, Evidence)
    assert res.evidence.value == 391035 and res.evidence.unit == "USD_millions"
    assert res.evidence.ticker == "AAPL" and res.evidence.row.column == 1
    assert er.hybrid.calls == [("total net sales", 50, "AAPL")]
    eps = er.fetch("AAPL", "diluted earnings per share", 2025)
    assert eps.evidence.value == 7.46 and eps.evidence.unit == "USD_per_share"


def test_fetch_year_out_of_range_never_retrieves():
    er = _retriever([C("Total net sales 416,161 391,035 383,285")])
    for fy in (2026, 2022, 2019):
        res = er.fetch("AAPL", "total net sales", fy)
        assert (res.evidence, res.reason) == (None, "year_out_of_range")
    assert er.hybrid.calls == []


def test_fetch_no_row():
    res = _retriever([C("unrelated text 1 2 3")]).fetch("AAPL", "total net sales", 2025)
    assert (res.evidence, res.reason) == (None, "no_row")


def test_fetch_drops_pro_forma_chunks_like_the_old_pipeline():
    chunks = [C("Pro forma total net sales 999,999 888,888 777,777"),
              C("Total net sales 416,161 391,035 383,285")]
    assert _retriever(chunks).fetch("AAPL", "total net sales", 2025).evidence.value == 416161
    kept = _retriever(chunks).fetch("AAPL", "pro forma total net sales", 2025)
    assert kept.evidence.value == 999999


def test_fetch_latest_fy_is_used_for_column():
    er = EvidenceRetriever(FakeHybrid([C("Total net sales 300 200 100")]), lambda t: 2026)
    assert er.fetch("AAPL", "total net sales", 2025).evidence.value == 200


def test_window_boundary_is_exact():
    inside = lookup_row([C("x")] * 19 + [C("Total net sales 7 6 5")], "total net sales", 0, 20)
    outside = lookup_row([C("x")] * 20 + [C("Total net sales 7 6 5")], "total net sales", 0, 20)
    assert inside is not None and inside.rank == 19
    assert outside is None


# --------------------------------------------------------------- 3. negatives
TAX = "Provision for (benefit from) income taxes "
KEY = "provision for benefit from income taxes"


@pytest.mark.parametrize("row", [
    "$ 1,423 $ 1,837 $ (5,001) $ (414) (23)%",
    "1,423 1,837 ( 5,001 ) Net income",
    "$ 1,423 $ 1,837 $( 5,001 )",
])
def test_bracketed_numbers_are_negative(row):
    chunk = [C(TAX + row)]
    assert lookup_row(chunk, KEY, 2, 20).value == -5001
    assert lookup_row(chunk, KEY, 0, 20).value == 1423      # unbracketed stays positive


def test_bracketed_first_number_is_negative():
    # the label pattern consumes the "(" before the first number
    r = lookup_row([C("Other income (expense), net $ (321 ) 269 (565 )")],
                   "other income expense net", 0, 20)
    assert r.values == (-321.0, 269.0, -565.0) and r.value == -321
    assert r.row_text.endswith("(565 )")


def test_unmatched_bracket_is_not_a_negative():
    assert parse_row("(2025 compared with 2024) 10", 0)[0][0] == 2025


def test_losses_are_still_ranked_by_size():
    chunks = [C("Operating loss (5 ) (4 )"), C("Operating loss (900 ) (800 )")]
    assert lookup_row(chunks, "operating loss", 0, 20).value == -900


@needs_index
def test_tesla_2023_tax_benefit_from_real_filing_is_negative():
    from src.retrieval.bm25_retriever import BM25Retriever
    b = BM25Retriever()
    assert b.load()
    chunks = b.retrieve(KEY, top_k=50, ticker_filter="TSLA")
    assert lookup_row(chunks, KEY, 2, 50).value == -5001
