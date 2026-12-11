import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Quantitative Methods - Fractional Differentiation"))
from fracdiff import (
    ADF_CRITICAL_5PCT,
    adf_statistic,
    fracdiff,
    fracdiff_weights,
    memory_correlation,
    min_stationary_d,
    scan_d,
    simulate_log_prices,
)


def test_integer_orders_give_finite_weights():
    assert np.allclose(fracdiff_weights(0.0), [1.0])
    assert np.allclose(fracdiff_weights(1.0), [1.0, -1.0])
    assert np.allclose(fracdiff_weights(2.0), [1.0, -2.0, 1.0])


def test_half_order_weights_match_binomial_series():
    w = fracdiff_weights(0.5)
    assert np.allclose(w[:4], [1.0, -0.5, -0.125, -0.0625])


def test_weights_stop_at_threshold_and_shrink():
    w = fracdiff_weights(0.4, threshold=1e-3)
    assert abs(w[-1]) >= 1e-3
    assert np.all(np.abs(np.diff(np.abs(w[1:]))) >= 0)
    assert len(fracdiff_weights(0.4, threshold=1e-5)) > len(w)


def test_weights_validate():
    with pytest.raises(ValueError):
        fracdiff_weights(-0.1)
    with pytest.raises(ValueError):
        fracdiff_weights(0.5, threshold=0)


def test_d_zero_returns_series_unchanged():
    x = np.arange(10.0)
    assert np.allclose(fracdiff(x, 0.0), x)


def test_d_one_is_first_difference():
    x = np.array([1.0, 4.0, 9.0, 16.0, 25.0])
    out = fracdiff(x, 1.0)
    assert math.isnan(out[0])
    assert np.allclose(out[1:], np.diff(x))


def test_fracdiff_matches_explicit_sum():
    x = simulate_log_prices(300, seed=4)
    d = 0.35
    w = fracdiff_weights(d, 1e-3)
    out = fracdiff(x, d, 1e-3)
    t = 250
    manual = sum(w[k] * x[t - k] for k in range(len(w)))
    assert out[t] == pytest.approx(manual)
    assert np.all(np.isnan(out[: len(w) - 1]))
    assert not np.isnan(out[len(w) - 1])


def test_fracdiff_short_series_all_nan():
    assert np.all(np.isnan(fracdiff(np.ones(5), 0.3)))


def test_fracdiff_rejects_2d():
    with pytest.raises(ValueError):
        fracdiff(np.ones((3, 3)), 0.5)


def test_adf_random_walk_not_stationary():
    assert adf_statistic(simulate_log_prices(2000, seed=0)) > ADF_CRITICAL_5PCT


def test_adf_white_noise_stationary():
    rng = np.random.default_rng(1)
    assert adf_statistic(rng.standard_normal(1000)) < -10


def test_adf_ignores_nan_and_validates_length():
    rng = np.random.default_rng(2)
    x = np.concatenate([[np.nan] * 5, rng.standard_normal(500)])
    assert adf_statistic(x) == pytest.approx(adf_statistic(x[5:]))
    with pytest.raises(ValueError):
        adf_statistic(np.ones(5), lags=1)


def test_memory_correlation():
    x = np.arange(20.0)
    assert memory_correlation(x, 2 * x + 1) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        memory_correlation([1.0, np.nan], [np.nan, 1.0])


def test_memory_falls_and_stationarity_rises_with_d():
    logp = simulate_log_prices(2000, seed=0)
    rows = scan_d(logp, [0.1, 0.4, 1.0])
    corrs = [r["correlation"] for r in rows]
    adfs = [r["adf"] for r in rows]
    assert corrs[0] > corrs[1] > corrs[2]
    assert adfs[0] > adfs[1] > adfs[2]
    assert rows[2]["window"] == 2


def test_min_stationary_d_is_fractional_for_random_walk():
    d = min_stationary_d(simulate_log_prices(2000, seed=0))
    assert 0.0 < d < 1.0
    fd = fracdiff(simulate_log_prices(2000, seed=0), d)
    assert adf_statistic(fd) < ADF_CRITICAL_5PCT


def test_min_stationary_d_zero_for_stationary_input():
    rng = np.random.default_rng(5)
    assert min_stationary_d(rng.standard_normal(800)) == 0.0


def test_min_stationary_d_nan_when_nothing_passes():
    assert math.isnan(min_stationary_d(simulate_log_prices(2000, seed=0), d_values=[0.0]))
