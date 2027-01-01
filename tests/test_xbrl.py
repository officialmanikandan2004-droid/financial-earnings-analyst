"""Tests for src/validation/xbrl.py.

Part 1 uses a tiny synthetic iXBRL document (always runs).
Part 2 uses the real filings in data/raw_filings/ (skipped if absent).
Run from the project root:   python -m pytest tests -q
"""
import re
from pathlib import Path

import pytest

from src.validation.concepts import CONCEPTS
from src.validation.xbrl import AmbiguousFact, Filing

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_filings"


# ----------------------------------------------------------------- fixtures
def _doc(body_facts: str, contexts: str) -> str:
    return f"""<html><body>
<ix:header><ix:resources>
{contexts}
<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
<xbrli:unit id="shares"><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unit>
<xbrli:unit id="usdPerShare"><xbrli:divide><xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unitNumerator><xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unitDenominator></xbrli:divide></xbrli:unit>
</ix:resources></ix:header>
<ix:nonNumeric contextRef="cur" name="dei:DocumentFiscalYearFocus">2025</ix:nonNumeric>
{body_facts}
</body></html>"""


def _ctx(cid, start, end, dim=None):
    seg = (f'<xbrli:segment><xbrldi:explicitMember dimension="{dim[0]}">{dim[1]}'
           f'</xbrldi:explicitMember></xbrli:segment>') if dim else ""
    per = (f"<xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate>"
           if start else f"<xbrli:instant>{end}</xbrli:instant>")
    return (f'<xbrli:context id="{cid}"><xbrli:entity><xbrli:identifier scheme="x">1'
            f"</xbrli:identifier>{seg}</xbrli:entity><xbrli:period>{per}</xbrli:period>"
            f"</xbrli:context>")


CONTEXTS = "".join([
    # Apple-like 52/53 week years: 2025-09-27, 2024-09-28, 2023-09-30
    _ctx("cur", "2024-09-29", "2025-09-27"),
    _ctx("py", "2023-10-01", "2024-09-28"),
    _ctx("ppy", "2022-09-25", "2023-09-30"),
    _ctx("i25", None, "2025-09-27"),
    _ctx("i24", None, "2024-09-28"),
    _ctx("q", "2025-06-29", "2025-09-27"),                      # a quarter
    _ctx("seg", "2024-09-29", "2025-09-27",
         ("us-gaap:ProductOrServiceAxis", "aapl:IPhoneMember")),
])


def nf(name, ctx, text, scale=6, unit="usd", sign="", decimals="-6", extra=""):
    s = f' sign="{sign}"' if sign else ""
    return (f'<ix:nonFraction name="{name}" contextRef="{ctx}" unitRef="{unit}" '
            f'scale="{scale}" decimals="{decimals}"{s} {extra}>{text}</ix:nonFraction>')


FACTS = "\n".join([
    nf("us-gaap:Revenues", "cur", "1,000"),
    nf("us-gaap:Revenues", "py", "900"),
    nf("us-gaap:Revenues", "ppy", "800"),
    nf("us-gaap:Revenues", "q", "250"),                          # quarter: ignored
    nf("us-gaap:Revenues", "seg", "400"),                        # dimensioned
    nf("us-gaap:Assets", "i25", "5,000"),
    nf("us-gaap:Assets", "i24", "4,000"),
    nf("us-gaap:IncomeTaxExpenseBenefit", "cur", "20", sign="-"),  # negative
    nf("us-gaap:EarningsPerShareDiluted", "cur", "7.46", scale=0, unit="usdPerShare", decimals="2"),
    nf("us-gaap:NetIncomeLoss", "cur", "100"),
    nf("us-gaap:NetIncomeLoss", "cur", "99.6", decimals="-7"),    # coarser narrative copy
    nf("us-gaap:OperatingIncomeLoss", "cur", "50"),
    nf("us-gaap:OperatingIncomeLoss", "cur", "51"),               # equally precise conflict
    nf("us-gaap:Liabilities", "i25", "&#8212;", extra='format="ixt:fixed-zero"'),
    nf("aapl:NumberOfVendors", "cur", "two", scale=0, unit="shares"),
])


@pytest.fixture(scope="module")
def syn():
    return Filing.from_html(_doc(FACTS, CONTEXTS))


# ----------------------------------------------------------------- part 1
def test_fiscal_years_handle_52_53_week_years(syn):
    fy = syn.fiscal_years()
    assert {k: str(v) for k, v in fy.items()} == {
        2025: "2025-09-27", 2024: "2024-09-28", 2023: "2023-09-30"}
    assert syn.latest_fy == 2025


def test_scale_and_period_selection(syn):
    assert syn.value("us-gaap:Revenues", 2025) == 1_000e6
    assert syn.value("Revenues", 2024) == 900e6          # prefix optional
    assert syn.value("Revenues", 2023) == 800e6


def test_quarter_and_dimensioned_facts_are_not_consolidated(syn):
    assert syn.value("Revenues", 2025) == 1_000e6        # not 250, not 400
    seg = syn.value("Revenues", 2025,
                    {"us-gaap:ProductOrServiceAxis": "aapl:IPhoneMember"})
    assert seg == 400e6


def test_instant_facts_use_fiscal_year_end(syn):
    assert syn.value("Assets", 2025) == 5_000e6
    assert syn.value("Assets", 2024) == 4_000e6
    assert syn.value("Assets", 2023) is None             # not reported


def test_negative_sign(syn):
    assert syn.value("IncomeTaxExpenseBenefit", 2025) == -20e6


def test_reported_units(syn):
    assert syn.reported("Revenues", 2025) == 1000.0       # millions
    assert syn.reported("EarningsPerShareDiluted", 2025) == 7.46   # dollars/share


def test_more_precise_fact_wins_over_rounded_narrative(syn):
    assert syn.value("NetIncomeLoss", 2025) == 100e6


def test_equally_precise_conflict_raises(syn):
    with pytest.raises(AmbiguousFact):
        syn.value("OperatingIncomeLoss", 2025)


def test_fixed_zero_and_number_words(syn):
    assert syn.value("Liabilities", 2025) == 0.0
    assert syn.skipped == []


def test_unknown_year_and_concept(syn):
    assert syn.value("Revenues", 2019) is None
    assert syn.value("NoSuchConcept", 2025) is None
    with pytest.raises(KeyError):
        syn.fiscal_year_end(2019)


def test_metric_uses_priority_order():
    doc = _doc(nf("us-gaap:Revenues", "cur", "7") +
               nf("us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", "cur", "9"),
               CONTEXTS)
    f = Filing.from_html(doc)
    concept, v = f.metric("revenue", 2025)
    assert concept.endswith("RevenueFromContractWithCustomerExcludingAssessedTax")
    assert v == 9.0
    assert f.metric("gross_profit", 2025) is None


def test_non_ixbrl_document_is_rejected():
    with pytest.raises(ValueError):
        Filing.from_html("<html><body>hello</body></html>")


# ----------------------------------------------------------------- part 2
needs_real = pytest.mark.skipif(
    not all((RAW / f"{t}.html").exists() for t in ("AAPL", "MSFT", "TSLA")),
    reason="raw filings not present in data/raw_filings/")


@pytest.fixture(scope="module")
def real():
    return {t: Filing.from_file(RAW / f"{t}.html") for t in ("AAPL", "MSFT", "TSLA")}


GOLDEN = {  # (ticker, metric, fy): value in $ millions (EPS in dollars)
    ("AAPL", "revenue", 2025): 416161, ("AAPL", "revenue", 2024): 391035,
    ("AAPL", "revenue", 2023): 383285,
    ("MSFT", "revenue", 2025): 281724, ("MSFT", "revenue", 2024): 245122,
    ("MSFT", "revenue", 2023): 211915,
    ("TSLA", "revenue", 2025): 94827, ("TSLA", "revenue", 2024): 97690,
    ("TSLA", "revenue", 2023): 96773,
    ("AAPL", "eps_diluted", 2025): 7.46, ("MSFT", "eps_diluted", 2025): 13.64,
    ("MSFT", "net_income", 2025): 101832, ("AAPL", "net_income", 2025): 112010,
    ("TSLA", "income_tax", 2025): 1423,      # narrative "$1.42 billion" must lose
    ("TSLA", "income_tax", 2023): -5001,
    ("TSLA", "gross_profit", 2023): 17660,
}


@needs_real
@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_golden_values(real, key):
    t, m, fy = key
    got = real[t].metric(m, fy)
    assert got is not None, key
    assert got[1] == pytest.approx(GOLDEN[key], abs=1e-9)


@needs_real
def test_fiscal_years_of_real_filings(real):
    ends = {t: {k: str(v) for k, v in f.fiscal_years().items()} for t, f in real.items()}
    assert ends["AAPL"] == {2025: "2025-09-27", 2024: "2024-09-28", 2023: "2023-09-30"}
    assert ends["MSFT"] == {2025: "2025-06-30", 2024: "2024-06-30", 2023: "2023-06-30"}
    assert ends["TSLA"] == {2025: "2025-12-31", 2024: "2024-12-31", 2023: "2023-12-31"}
    assert all(f.latest_fy == 2025 for f in real.values())


@needs_real
def test_no_unparseable_tags_and_no_ambiguity(real):
    for t, f in real.items():
        assert f.skipped == [], (t, f.skipped[:5])
        for name in CONCEPTS:
            for fy in (2025, 2024, 2023):
                f.metric(name, fy)          # must not raise AmbiguousFact


# Metrics a company genuinely does not tag (documented, not failures).
NOT_TAGGED = {("MSFT", "sga_expense"), ("TSLA", "sales_marketing_expense"),
              ("TSLA", "ga_expense")}
# Balance-sheet items exist for two years only in a 10-K.
TWO_YEAR = {"total_assets", "total_liabilities", "cash"}


@needs_real
def test_every_metric_resolves_or_is_documented(real):
    for t, f in real.items():
        for name in CONCEPTS:
            for fy in (2025, 2024):
                r = f.metric(name, fy)
                if (t, name) in NOT_TAGGED:
                    assert r is None, (t, name, fy)
                else:
                    assert r is not None, (t, name, fy)


@needs_real
def test_statement_values_appear_in_filing_text(real):
    """Every resolved FY2025/2024 metric must be visible text in the filing
    (guards against reading a hidden or mis-scaled fact)."""
    for t, f in real.items():
        html = (RAW / f"{t}.html").read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"<[^>]+>", " ", html).replace("&#160;", " ")
        for name in CONCEPTS:
            for fy in (2025, 2024):
                r = f.metric(name, fy)
                if r is None:
                    continue
                v = abs(r[1])
                shown = f"{v:,.2f}" if name.startswith("eps") else f"{v:,.0f}"
                assert shown in text, (t, name, fy, shown)
