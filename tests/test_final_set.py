"""Structural + independent hand-check tests for the frozen final test set.

The expected numbers below are typed in by hand from the filings' statements
(NOT computed by the generator), so a generator bug cannot pass its own test.
Run from the project root:  python -m pytest tests -q
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

D = Path(__file__).resolve().parent.parent / "eval"
DOC = json.loads((D / "final_set_v1.json").read_text(encoding="utf-8"))
BY_Q = {q["question"]: q for q in DOC["questions"]}


def test_checksum_matches():
    canon = json.dumps(DOC, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert hashlib.sha256(canon.encode()).hexdigest() == (D / "final_set_v1.sha256").read_text().strip()


def test_shape_and_counts():
    qs = DOC["questions"]
    assert len(qs) == 64
    assert len({q["id"] for q in qs}) == 64
    assert len({q["question"] for q in qs}) == 64          # no duplicate questions
    assert Counter(q["category"] for q in qs) == {
        "lookup_own_wording": 10, "lookup": 24, "calculation": 12,
        "comparison": 6, "trend": 4, "should_refuse": 8}
    assert all(q["tickers"] and set(q["tickers"]) <= {"AAPL", "MSFT", "TSLA"} for q in qs)


def test_every_answerable_question_has_sources_and_refusals_have_none():
    for q in DOC["questions"]:
        if q["gold"]["kind"] == "refuse":
            assert q["sources"] == [] and q["gold"]["reason"]
        else:
            assert q["sources"], q["id"]


@pytest.mark.parametrize("text,value", [
    ("tesla operating income 2024", 7076),
    ("What gross profit did Tesla report for 2023?", 17660),
    ("apple total liabilities at fiscal 2024 year end?", 308030),
    ("How big were Microsoft's total assets at June 30, 2025?", 619003),
    ("What was Apple's basic earnings per share for fiscal 2025?", 7.49),
    ("What was Microsoft's net cash from operations in fiscal 2025?", 136162),
    ("By how many millions of dollars was Tesla's operating income lower in 2025 than in 2023?", 8891 - 4355),
])
def test_hand_checked_numbers(text, value):
    assert BY_Q[text]["gold"]["value"] == pytest.approx(value)


@pytest.mark.parametrize("text,value", [
    ("By what percentage did Apple's total net sales grow from fiscal 2024 to fiscal 2025?",
     (416161 / 391035 - 1) * 100),
    ("What was Apple's compound annual growth rate in net sales from fiscal 2023 to fiscal 2025?",
     ((416161 / 383285) ** 0.5 - 1) * 100),
    ("What was Microsoft's operating margin (operating income as a percent of revenue) in fiscal 2025?",
     128528 / 281724 * 100),
    ("By what percentage did Tesla's total revenues decline from 2024 to 2025?",
     (97690 - 94827) / 97690 * 100),
])
def test_hand_checked_percentages(text, value):
    assert BY_Q[text]["gold"]["value"] == pytest.approx(value, abs=1e-9)


def test_comparison_and_trend_gold():
    c = BY_Q["Which company had higher total revenue in its latest fiscal year, Apple or Microsoft, and by how many millions of dollars?"]["gold"]
    assert c["winner"] == "AAPL" and c["difference"] == 416161 - 281724
    t = BY_Q["List Microsoft's total revenue for fiscal 2023, fiscal 2024 and fiscal 2025, oldest first."]["gold"]
    assert t["values"] == [211915, 245122, 281724] and t["years"] == [2023, 2024, 2025]


def test_no_negative_gold_values():
    for q in DOC["questions"]:
        g = q["gold"]
        vals = g.get("values")
        vals = list(vals.values()) if isinstance(vals, dict) else (vals or [])
        if "value" in g:
            vals.append(g["value"])
        assert all(v >= 0 for v in vals), q["id"]
