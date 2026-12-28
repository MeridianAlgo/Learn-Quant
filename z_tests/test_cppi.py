import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Portfolio Management - CPPI"))
from cppi import breach_return, cppi, max_drawdown


def test_worked_example_from_the_readme():
    result = cppi([-0.10, 0.0], floor=0.8, multiplier=3.0, initial=100.0)
    assert result["risky_weight"][0] == pytest.approx(0.60)
    assert result["wealth"][1] == pytest.approx(94.0)
    assert result["risky_weight"][1] == pytest.approx(42.0 / 94.0)


def test_floor_holds_for_falls_smaller_than_the_breach():
    result = cppi([-0.2] * 50, floor=0.8, multiplier=4.0)
    assert np.all(result["wealth"] >= result["floor"] - 1e-12)


def test_gap_beyond_breach_return_breaks_the_floor():
    limit = breach_return(4.0)
    assert limit == pytest.approx(-0.25)
    just_inside = cppi([limit + 0.01], floor=0.8, multiplier=4.0)
    just_outside = cppi([limit - 0.01], floor=0.8, multiplier=4.0)
    assert just_inside["wealth"][-1] > 0.8
    assert just_outside["wealth"][-1] < 0.8


def test_breach_return_with_safe_rate_lands_on_the_floor():
    rate = 0.01
    result = cppi([breach_return(5.0, rate)], floor=0.9, multiplier=5.0, safe_rate=rate)
    assert result["wealth"][-1] == pytest.approx(result["floor"][-1])


def test_cash_lock_after_the_cushion_is_gone():
    result = cppi([-0.5, 0.5, 0.5], floor=0.8, multiplier=4.0)
    assert np.all(result["risky_weight"][1:] == 0.0)
    assert result["wealth"][-1] == pytest.approx(result["wealth"][1])


def test_leverage_cap():
    capped = cppi([0.01], floor=0.0, multiplier=3.0)
    levered = cppi([0.01], floor=0.0, multiplier=3.0, max_leverage=2.0)
    assert capped["risky_weight"][0] == pytest.approx(1.0)
    assert levered["risky_weight"][0] == pytest.approx(2.0)


def test_full_floor_stays_in_cash():
    result = cppi([0.1, -0.1], floor=1.0, safe_rate=0.01)
    assert np.all(result["risky_weight"] == 0.0)
    assert result["wealth"][-1] == pytest.approx(1.01**2)


def test_max_drawdown():
    assert max_drawdown([1.0, 1.2, 0.9, 1.1]) == pytest.approx(0.25)


@pytest.mark.parametrize(
    "returns, kwargs",
    [
        ([], {}),
        ([-1.5], {}),
        ([float("nan")], {}),
        ([0.01], {"floor": 1.2}),
        ([0.01], {"multiplier": 0}),
        ([0.01], {"max_leverage": 0}),
        ([0.01], {"safe_rate": -1.0}),
    ],
)
def test_input_validation(returns, kwargs):
    with pytest.raises(ValueError):
        cppi(returns, **kwargs)
