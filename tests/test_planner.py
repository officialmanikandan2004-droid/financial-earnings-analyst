"""Planner tests on the DEVELOPMENT set (eval/planner_dev.json), plus safety
checks.  The frozen final set is deliberately not used here."""
import json
from pathlib import Path

import pytest

from src.agents.planner import plan

ROOT = Path(__file__).resolve().parent.parent
DEV = json.loads((ROOT / "eval" / "planner_dev.json").read_text(encoding="utf-8"))["questions"]


@pytest.mark.parametrize("case", DEV, ids=[c["question"][:45] for c in DEV])
def test_dev_question(case):
    p = plan(case["question"])
    got = (p.intent, p.op, [[f.ticker, f.metric, f.fiscal_year] for f in p.fetch])
    assert got == (case["intent"], case["op"], case["fetch"]), p.reason


def test_dev_set_shares_no_question_with_the_frozen_set():
    final = json.loads((ROOT / "eval" / "final_set_v1.json").read_text(encoding="utf-8"))
    norm = lambda s: " ".join(s.lower().rstrip("?.").split())
    assert not {norm(c["question"]) for c in DEV} & {norm(q["question"]) for q in final["questions"]}


def test_every_refusal_has_a_reason():
    for c in DEV:
        p = plan(c["question"])
        if p.intent == "refuse":
            assert p.reason and not p.fetch


@pytest.mark.parametrize("q", [
    "What was Apple's revenue from China in 2024?",
    "What was Apple's adjusted net income in 2024?",
    "What was Microsoft's cloud revenue in 2025?",
    "What was Tesla's energy generation revenue in 2025?",
    "How many iPhones did Apple sell in 2025?",
])
def test_unknown_qualifier_is_never_silently_dropped(q):
    assert plan(q).intent == "refuse"


@pytest.mark.parametrize("q", [
    "Did Apple revenue increase in 2025?",
    "Was Tesla net income lower in 2024?",
    "How much cash did Apple spend in 2024?",
    "How much did Tesla earn in assets in 2025?",
    "Compare Apple revenue in 2024",
    "Which is higher, Apple revenue or net income in 2024?",
    "Apple revenue excluding iPhone 2024",
    "Average Apple revenue 2023 to 2025",
])
def test_never_answers_a_simpler_question(q):
    assert plan(q).intent == "refuse", plan(q)
