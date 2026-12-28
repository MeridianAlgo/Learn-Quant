import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Quantitative Methods - Deflated Sharpe Ratio"))
from deflated_sharpe import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    return_moments,
)


def test_moments_of_a_symmetric_series():
    sharpe, skew, kurtosis, n = return_moments([-1.0, 0.0, 1.0, 2.0])
    r = np.array([-1.0, 0.0, 1.0, 2.0])
    assert sharpe == pytest.approx(r.mean() / r.std(ddof=1))
    assert skew == pytest.approx(0.0)
    assert kurtosis == pytest.approx(1.64)
    assert n == 4


def test_moments_validate():
    with pytest.raises(ValueError):
        return_moments([0.01, 0.02])
    with pytest.raises(ValueError):
        return_moments([0.01] * 10)
    with pytest.raises(ValueError):
        return_moments([0.01, float("nan"), 0.02])


def test_psr_is_half_at_the_benchmark():
    assert probabilistic_sharpe_ratio(0.1, 250, benchmark=0.1) == pytest.approx(0.5)


def test_psr_rises_with_data_and_falls_with_negative_skew():
    short = probabilistic_sharpe_ratio(0.1, 100)
    long = probabilistic_sharpe_ratio(0.1, 1000)
    skewed = probabilistic_sharpe_ratio(0.1, 100, skew=-2.0, kurtosis=10.0)
    assert long > short > skewed


def test_min_track_record_length_inverts_psr():
    n = min_track_record_length(0.1, skew=-0.5, kurtosis=5.0, confidence=0.95)
    assert probabilistic_sharpe_ratio(0.1, n, skew=-0.5, kurtosis=5.0) == pytest.approx(0.95)


def test_min_track_record_length_is_infinite_below_benchmark():
    assert min_track_record_length(0.05, benchmark=0.1) == math.inf


def test_expected_max_grows_with_trials():
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert 0 < expected_max_sharpe(10, 0.01) < expected_max_sharpe(1000, 0.01)


def test_expected_max_matches_simulation():
    rng = np.random.default_rng(0)
    simulated = rng.standard_normal((4000, 100)).max(axis=1).mean()
    assert expected_max_sharpe(100, 1.0) == pytest.approx(simulated, rel=0.03)


def test_deflation_discounts_a_lucky_winner():
    rng = np.random.default_rng(7)
    trials = rng.normal(0.0, 0.01, size=(200, 504))
    sharpes = trials.mean(axis=1) / trials.std(axis=1, ddof=1)
    best = trials[np.argmax(sharpes)]
    sharpe, skew, kurtosis, n = return_moments(best)
    assert probabilistic_sharpe_ratio(sharpe, n, skew, kurtosis) > 0.99
    assert deflated_sharpe_ratio(best, sharpes) < 0.9


def test_input_validation():
    with pytest.raises(ValueError):
        probabilistic_sharpe_ratio(0.1, 1)
    with pytest.raises(ValueError):
        probabilistic_sharpe_ratio(1.0, 100, skew=5.0, kurtosis=1.0)
    with pytest.raises(ValueError):
        expected_max_sharpe(0, 0.01)
    with pytest.raises(ValueError):
        expected_max_sharpe(10, -0.01)
    with pytest.raises(ValueError):
        deflated_sharpe_ratio([0.01, -0.01, 0.02], [0.1])
    with pytest.raises(ValueError):
        min_track_record_length(0.1, confidence=1.0)
