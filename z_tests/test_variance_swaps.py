import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Finance - Variance Swaps"))
from variance_swaps import (
    black_price,
    convexity_adjusted_vol,
    fair_variance_strike,
    mark_to_market,
    otm_strip,
    realized_variance,
    realized_volatility,
    simulate_gbm,
    skewed_vols,
    variance_notional,
    variance_swap_payoff,
)

F, T, R = 100.0, 0.25, 0.04
STRIKES = np.arange(40.0, 200.5, 1.0)


def _fair_vol(skew):
    vols = skewed_vols(STRIKES, F, 0.20, skew)
    q, k0 = otm_strip(F, T, R, STRIKES, vols)
    return math.sqrt(fair_variance_strike(F, T, R, STRIKES, q, k0))


def test_realized_variance_zero_mean_formula():
    prices = np.array([100.0, 101.0, 99.0, 100.0])
    r = np.diff(np.log(prices))
    assert realized_variance(prices) == pytest.approx(252 * np.mean(r**2))
    assert realized_volatility(prices) == pytest.approx(math.sqrt(252 * np.mean(r**2)))


def test_constant_prices_have_zero_variance():
    assert realized_variance([50.0] * 10) == 0.0


def test_realized_variance_validates():
    with pytest.raises(ValueError):
        realized_variance([100.0])
    with pytest.raises(ValueError):
        realized_variance([100.0, -1.0, 2.0])


def test_long_simulation_recovers_vol():
    path = simulate_gbm(100.0, 0.30, 252 * 20, seed=3)
    assert realized_volatility(path) == pytest.approx(0.30, abs=0.01)


def test_variance_notional_convention():
    assert variance_notional(100_000, 0.20) == pytest.approx(2_500)
    with pytest.raises(ValueError):
        variance_notional(100_000, 0.0)


def test_payoff_textbook_example():
    # 100k vega struck at 20, realised 25: 2,500 * (625 - 400) = 562,500.
    assert variance_swap_payoff(0.25, 0.20, 100_000) == pytest.approx(562_500)
    assert variance_swap_payoff(0.20, 0.20, 100_000) == pytest.approx(0.0)


def test_payoff_is_convex():
    up = variance_swap_payoff(0.25, 0.20, 100_000)
    down = variance_swap_payoff(0.15, 0.20, 100_000)
    assert up > -down > 0
    # Always above the linear vega approximation.
    for rv in [0.05, 0.1, 0.3, 0.5]:
        assert variance_swap_payoff(rv, 0.20, 100_000) >= 100_000 * (rv - 0.20) * 100 - 1e-6


def test_black_put_call_parity():
    k = np.array([80.0, 100.0, 120.0])
    c = black_price(F, k, T, R, 0.2, call=True)
    p = black_price(F, k, T, R, 0.2, call=False)
    assert np.allclose(c - p, math.exp(-R * T) * (F - k))


def test_otm_strip_uses_puts_below_and_calls_above():
    q, k0 = otm_strip(F, T, R, STRIKES, 0.2)
    assert k0 == 100.0
    i = np.searchsorted(STRIKES, 90.0)
    j = np.searchsorted(STRIKES, 110.0)
    assert q[i] == pytest.approx(black_price(F, 90.0, T, R, 0.2, call=False))
    assert q[j] == pytest.approx(black_price(F, 110.0, T, R, 0.2, call=True))
    assert np.all(q > 0)


def test_otm_strip_validates():
    with pytest.raises(ValueError):
        otm_strip(F, T, R, [110.0, 120.0, 130.0], 0.2)
    with pytest.raises(ValueError):
        otm_strip(F, T, R, [90.0, 80.0, 110.0], 0.2)
    with pytest.raises(ValueError):
        otm_strip(F, T, R, [90.0, 110.0], 0.2)


def test_flat_smile_fair_vol_equals_implied():
    assert _fair_vol(0.0) == pytest.approx(0.20, abs=0.002)


def test_k0_correction_when_forward_between_strikes():
    fwd = 100.4
    vols = skewed_vols(STRIKES, fwd, 0.25, 0.0)
    q, k0 = otm_strip(fwd, T, R, STRIKES, vols)
    assert k0 == 100.0
    assert math.sqrt(fair_variance_strike(fwd, T, R, STRIKES, q, k0)) == pytest.approx(0.25, abs=0.003)


def test_skew_raises_fair_variance():
    flat, mild, steep = _fair_vol(0.0), _fair_vol(-0.15), _fair_vol(-0.30)
    assert flat < mild < steep


def test_convexity_adjustment():
    assert convexity_adjusted_vol(0.04, 0.0) == pytest.approx(0.2)
    assert convexity_adjusted_vol(0.04, 1e-4) < 0.2
    with pytest.raises(ValueError):
        convexity_adjusted_vol(0.0, 0.0)
    with pytest.raises(ValueError):
        convexity_adjusted_vol(0.04, -1.0)


def test_mark_to_market_endpoints():
    vega = 100_000
    # At inception only implied vol matters.
    assert mark_to_market(0.5, 0.0, 0.25, 1.0, 0.20, vega) == pytest.approx(variance_swap_payoff(0.25, 0.20, vega))
    # At expiry only realised vol matters.
    assert mark_to_market(0.25, 1.0, 0.9, 1.0, 0.20, vega) == pytest.approx(variance_swap_payoff(0.25, 0.20, vega))
    # Everything at strike is worth nothing.
    assert mark_to_market(0.2, 0.4, 0.2, 1.0, 0.2, vega, rate=0.05) == pytest.approx(0.0, abs=1e-6)


def test_mark_to_market_discounting_and_validation():
    undiscounted = mark_to_market(0.3, 0.5, 0.25, 1.0, 0.2, 100_000)
    discounted = mark_to_market(0.3, 0.5, 0.25, 1.0, 0.2, 100_000, rate=0.05)
    assert discounted == pytest.approx(undiscounted * math.exp(-0.025))
    with pytest.raises(ValueError):
        mark_to_market(0.3, 1.5, 0.25, 1.0, 0.2, 100_000)
