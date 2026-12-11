import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Finance - Interest Rate Swaps"))
from swaps import (
    annuity,
    bootstrap_discount_factors,
    cashflow_table,
    dv01,
    forward_rates,
    interpolate_par_curve,
    par_swap_rate,
    payment_times,
    swap_value,
    zero_rates,
)

TENORS = [1, 2, 3, 5, 7, 10]
QUOTES = [0.0450, 0.0420, 0.0405, 0.0395, 0.0398, 0.0405]


def _curve(freq=1):
    _, par = interpolate_par_curve(TENORS, QUOTES, freq)
    return par, bootstrap_discount_factors(par, freq)


def test_payment_times_annual_and_semiannual():
    assert np.allclose(payment_times(3, 1), [1, 2, 3])
    assert np.allclose(payment_times(2, 2), [0.5, 1.0, 1.5, 2.0])


def test_payment_times_rejects_broken_period():
    with pytest.raises(ValueError):
        payment_times(1.3, 2)
    with pytest.raises(ValueError):
        payment_times(1, 0)


def test_interpolation_keeps_quoted_points():
    grid, par = interpolate_par_curve(TENORS, QUOTES, 1)
    assert len(grid) == 10
    for t, q in zip(TENORS, QUOTES):
        assert par[int(t) - 1] == pytest.approx(q)
    assert par[3] == pytest.approx(0.5 * (0.0405 + 0.0395))


def test_interpolation_validates_input():
    with pytest.raises(ValueError):
        interpolate_par_curve([2, 1], [0.01, 0.02])
    with pytest.raises(ValueError):
        interpolate_par_curve([1, 2], [0.01])


def test_flat_annual_curve_matches_compound_discounting():
    r = 0.05
    dfs = bootstrap_discount_factors([r] * 5, freq=1)
    expected = 1.0 / (1.0 + r) ** np.arange(1, 6)
    assert np.allclose(dfs, expected)


def test_bootstrap_reprices_every_par_swap():
    for freq in (1, 2):
        par, dfs = _curve(freq)
        for n in range(1, len(par) + 1):
            assert par_swap_rate(dfs[:n], freq) == pytest.approx(par[n - 1], abs=1e-12)
            assert swap_value(1e6, par[n - 1], dfs[:n], freq) == pytest.approx(0.0, abs=1e-6)


def test_discount_factors_decrease_with_positive_rates():
    _, dfs = _curve()
    assert np.all(np.diff(dfs) < 0)
    assert np.all((dfs > 0) & (dfs < 1))


def test_bootstrap_rejects_impossible_rates():
    with pytest.raises(ValueError):
        bootstrap_discount_factors([])
    with pytest.raises(ValueError):
        bootstrap_discount_factors([0.5, 5.0, 50.0])


def test_zero_rates_on_flat_continuous_curve():
    times = np.array([1.0, 2.0, 3.0])
    dfs = np.exp(-0.03 * times)
    assert np.allclose(zero_rates(dfs, times), 0.03)


def test_forward_rates_flat_and_first_equals_par():
    dfs = bootstrap_discount_factors([0.04] * 6, freq=2)
    assert np.allclose(forward_rates(dfs, 2), 0.04)
    par, dfs = _curve()
    assert forward_rates(dfs)[0] == pytest.approx(par[0])


def test_annuity_value():
    dfs = np.array([0.9, 0.8])
    assert annuity(dfs, 1) == pytest.approx(1.7)
    assert annuity(dfs, 2) == pytest.approx(0.85)


def test_payer_gains_when_struck_below_market():
    _, dfs = _curve()
    assert swap_value(1e7, 0.03, dfs) > 0
    assert swap_value(1e7, 0.05, dfs) < 0


def test_receiver_is_mirror_of_payer():
    _, dfs = _curve()
    assert swap_value(1e7, 0.035, dfs, payer=False) == pytest.approx(-swap_value(1e7, 0.035, dfs))


def test_value_is_linear_in_notional_and_rate():
    _, dfs = _curve()
    v1 = swap_value(1e6, 0.03, dfs)
    assert swap_value(2e6, 0.03, dfs) == pytest.approx(2 * v1)
    slope = swap_value(1e6, 0.031, dfs) - swap_value(1e6, 0.030, dfs)
    assert slope == pytest.approx(-1e6 * 0.001 * annuity(dfs))


def test_dv01_sign_and_size():
    par, dfs = _curve()
    d_pay = dv01(1e7, 0.035, par)
    d_rec = dv01(1e7, 0.035, par, payer=False)
    assert d_pay > 0
    assert d_rec == pytest.approx(-d_pay)
    # Close to annuity times notional times one basis point.
    assert d_pay == pytest.approx(annuity(dfs) * 1e7 * 1e-4, rel=0.05)


def test_dv01_of_par_swap_matches_bump_and_reprice():
    par, dfs = _curve()
    k = par_swap_rate(dfs)
    bumped = bootstrap_discount_factors(par + 1e-4)
    direct = swap_value(1e7, k, bumped)
    assert dv01(1e7, k, par) == pytest.approx(direct, rel=1e-3)


def test_cashflow_table_sums_to_swap_value():
    _, dfs = _curve()
    rows = cashflow_table(1e7, 0.035, dfs)
    assert len(rows) == len(dfs)
    assert sum(r["pv"] for r in rows) == pytest.approx(swap_value(1e7, 0.035, dfs), rel=1e-10)
    assert all(r["fixed"] == pytest.approx(350_000) for r in rows)
