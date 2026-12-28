import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Finance - Futures Curve"))
from futures_curve import (
    curve_shape,
    futures_price,
    implied_convenience_yield,
    return_decomposition,
    roll_yield,
)


def test_cost_of_carry():
    assert futures_price(100.0, 0.05, 1.0, 0.02, 0.01) == pytest.approx(100.0 * math.exp(0.06))
    assert futures_price(100.0, 0.05, 0.0) == 100.0


def test_convenience_yield_round_trip():
    price = futures_price(80.0, 0.04, 0.5, storage=0.02, convenience_yield=0.10)
    assert implied_convenience_yield(80.0, price, 0.04, 0.5, storage=0.02) == pytest.approx(0.10)


def test_roll_yield_sign():
    assert roll_yield(80.0, 82.0, 0.1, 0.5) < 0
    assert roll_yield(82.0, 80.0, 0.1, 0.5) > 0


def test_roll_yield_equals_minus_net_carry():
    near = futures_price(80.0, 0.04, 0.25, 0.06, 0.01)
    far = futures_price(80.0, 0.04, 0.75, 0.06, 0.01)
    assert roll_yield(near, far, 0.25, 0.75) == pytest.approx(-(0.04 + 0.06 - 0.01))


@pytest.mark.parametrize(
    "prices, shape",
    [
        ([80, 81, 82], "contango"),
        ([82, 81, 80], "backwardation"),
        ([80, 80, 80], "flat"),
        ([80, 82, 81], "mixed"),
    ],
)
def test_curve_shape(prices, shape):
    assert curve_shape([0.1, 0.5, 1.0], prices) == shape


def test_return_decomposition_adds_up():
    spot_part, roll_part = return_decomposition(80.0, 85.0, 84.0, 86.0)
    assert spot_part == pytest.approx(math.log(85 / 80))
    assert spot_part + roll_part == pytest.approx(math.log(86 / 84))


def test_input_validation():
    with pytest.raises(ValueError):
        futures_price(-1.0, 0.04, 1.0)
    with pytest.raises(ValueError):
        futures_price(80.0, 0.04, -1.0)
    with pytest.raises(ValueError):
        implied_convenience_yield(80.0, 82.0, 0.04, 0.0)
    with pytest.raises(ValueError):
        roll_yield(80.0, 82.0, 0.5, 0.5)
    with pytest.raises(ValueError):
        curve_shape([0.5, 0.1], [80.0, 81.0])
    with pytest.raises(ValueError):
        return_decomposition(80.0, 0.0, 84.0, 86.0)
