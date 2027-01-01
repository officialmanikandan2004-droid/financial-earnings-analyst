"""Tests for src/agents/calculator.py.  Expected values are worked by hand."""
import math

import pytest

from src.agents.calculator import (MONEY, PER_SHARE, PERCENT, POINTS, CalcError,
                                   Operand, cagr, compare, difference, growth,
                                   ratio, recompute, trend)


def O(value, year=2025, ticker="AAPL", metric="m", unit=MONEY):
    return Operand(ticker, metric, year, value, unit)


def test_growth_up_and_down():
    assert growth(O(200, 2024), O(250, 2025)).value == pytest.approx(25.0)
    down = growth(O(200, 2024), O(150, 2025))
    assert down.value == pytest.approx(-25.0) and down.unit == PERCENT
    assert growth(O(200, 2024), O(200, 2025)).value == 0


def test_growth_into_a_loss_is_allowed():
    assert growth(O(100, 2024), O(-50, 2025)).value == pytest.approx(-150.0)


@pytest.mark.parametrize("start", [0, -10])
def test_growth_from_zero_or_loss_is_refused(start):
    with pytest.raises(CalcError):
        growth(O(start, 2024), O(100, 2025))


def test_growth_rejects_wrong_order_company_metric_unit():
    for a, b in [(O(1, 2025), O(2, 2024)), (O(1, 2025), O(2, 2025)),
                 (O(1, 2024, "MSFT"), O(2, 2025)), (O(1, 2024, metric="x"), O(2, 2025)),
                 (O(1, 2024, unit=PER_SHARE), O(2, 2025))]:
        with pytest.raises(CalcError):
            growth(a, b)


def test_cagr():
    # 100 -> 121 over two years is exactly 10% a year
    assert cagr(O(100, 2023), O(121, 2025)).value == pytest.approx(10.0)
    assert cagr(O(100, 2024), O(121, 2025)).value == pytest.approx(21.0)
    with pytest.raises(CalcError):
        cagr(O(100, 2023), O(-1, 2025))


def test_ratio():
    r = ratio(O(45, metric="gross"), O(180, metric="rev"))
    assert r.value == pytest.approx(25.0) and r.unit == PERCENT
    assert ratio(O(-9, metric="ni"), O(90, metric="rev")).value == pytest.approx(-10.0)
    for part, whole in [(O(1), O(0)), (O(1), O(-5)), (O(1, 2024), O(5, 2025)),
                        (O(1, ticker="MSFT"), O(5))]:
        with pytest.raises(CalcError):
            ratio(part, whole)


def test_difference_is_signed_and_keeps_unit():
    d = difference(O(8891, 2023), O(4355, 2025))
    assert d.value == 4536 and d.unit == MONEY
    assert difference(O(4355), O(8891)).value == -4536
    assert difference(O(30, unit=PERCENT), O(20, unit=PERCENT)).unit == POINTS


def test_compare_money():
    c = compare(O(500, ticker="AAPL"), O(300, ticker="MSFT"))
    assert (c.winner, c.difference, c.unit) == ("AAPL", 200, MONEY)
    swapped = compare(O(300, ticker="AAPL"), O(500, ticker="MSFT"))
    assert (swapped.winner, swapped.difference) == ("MSFT", 200)     # gap is never negative
    assert compare(O(5, ticker="AAPL"), O(5, ticker="MSFT")).winner is None


def test_compare_ratios_gives_percentage_points():
    a = ratio(O(40, ticker="MSFT", metric="oi"), O(100, ticker="MSFT", metric="rev"))
    t = ratio(O(5, ticker="TSLA", metric="oi"), O(100, ticker="TSLA", metric="rev"))
    c = compare(a, t)
    assert (c.winner, c.unit) == ("MSFT", POINTS) and c.difference == pytest.approx(35.0)


def test_compare_rejects_same_company_or_mixed_units():
    with pytest.raises(CalcError):
        compare(O(1), O(2))
    with pytest.raises(CalcError):
        compare(O(1), O(2, ticker="MSFT", unit=PER_SHARE))


def test_trend_sorts_oldest_first():
    t = trend([O(3, 2025), O(1, 2023), O(2, 2024)])
    assert [o.value for o in t] == [1, 2, 3]
    for bad in ([O(1, 2025)], [O(1, 2024), O(2, 2024)], [O(1, 2024), O(2, 2025, "MSFT")]):
        with pytest.raises(CalcError):
            trend(bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_inputs_are_refused(bad):
    with pytest.raises(CalcError):
        difference(O(bad), O(1))
    with pytest.raises(CalcError):
        compare(O(bad), O(1, ticker="MSFT"))


def test_recompute_matches_and_exposes_a_tampered_value():
    c = growth(O(200, 2024), O(250, 2025))
    assert recompute(c) == c.value
    forged = type(c)(c.op, c.operands, 99.0, c.unit)
    assert recompute(forged) != forged.value


def test_operand_from_evidence():
    from src.agents.evidence import Evidence, Row
    row = Row("total net sales", (10.0, 9.0), 1, 9.0, "r", "d", 0, "table")
    o = Operand.from_evidence(Evidence("AAPL", "total net sales", 2024, MONEY, row))
    assert o == Operand("AAPL", "total net sales", 2024, 9.0, MONEY)
