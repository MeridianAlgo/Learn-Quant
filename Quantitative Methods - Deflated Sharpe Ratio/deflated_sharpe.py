"""
Deflated Sharpe Ratio
---------------------
Try enough strategies on the same history and one of them will post a lovely
Sharpe ratio by luck alone. Bailey and Lopez de Prado give two corrections.
The probabilistic Sharpe ratio (PSR) asks how likely it is that the true
Sharpe beats a benchmark, given the length of the track record and the shape
of its returns. The deflated Sharpe ratio (DSR) is the PSR with the benchmark
set to the Sharpe you would expect from the luckiest of ``N`` skill-less trials.

Conventions: every Sharpe ratio here is per period (not annualised) and the
returns are already in excess of the risk free rate. ``kurtosis`` is the plain
fourth standardised moment, so a normal distribution has 3.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr, ndtri

EULER_GAMMA = 0.5772156649015329


def return_moments(returns) -> tuple[float, float, float, int]:
    """``(sharpe, skew, kurtosis, n_obs)`` of a return series."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or len(r) < 3:
        raise ValueError("need at least three returns")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns must be finite")
    if np.ptp(r) == 0:
        raise ValueError("returns must not be constant")
    dev = r - r.mean()
    sd = math.sqrt(np.mean(dev**2))
    skew = float(np.mean(dev**3) / sd**3)
    kurtosis = float(np.mean(dev**4) / sd**4)
    return float(r.mean() / r.std(ddof=1)), skew, kurtosis, len(r)


def _sharpe_variance_term(sharpe: float, skew: float, kurtosis: float) -> float:
    """``1 - skew * SR + (kurtosis - 1) / 4 * SR^2``.

    Divided by ``n - 1`` this is the variance of the Sharpe estimator. Negative
    skew and fat tails both make it larger.
    """
    term = 1.0 - skew * sharpe + (kurtosis - 1.0) / 4.0 * sharpe**2
    if term <= 0:
        raise ValueError("skew and kurtosis are not consistent with each other")
    return term


def probabilistic_sharpe_ratio(
    sharpe: float, n_obs: int, skew: float = 0.0, kurtosis: float = 3.0, benchmark: float = 0.0
) -> float:
    """Probability that the true Sharpe ratio is above ``benchmark``."""
    if n_obs < 2:
        raise ValueError("n_obs must be at least 2")
    term = _sharpe_variance_term(sharpe, skew, kurtosis)
    return float(ndtr((sharpe - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(term)))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Sharpe ratio the best of ``n_trials`` strategies with no skill should reach.

    ``sharpe_variance`` is the variance of the Sharpe ratios across the trials.
    With a single trial there was no selection, so the answer is zero.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if sharpe_variance < 0:
        raise ValueError("sharpe_variance cannot be negative")
    if n_trials == 1:
        return 0.0
    z = (1.0 - EULER_GAMMA) * ndtri(1.0 - 1.0 / n_trials) + EULER_GAMMA * ndtri(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(sharpe_variance) * z)


def deflated_sharpe_ratio(returns, trial_sharpes) -> float:
    """PSR of ``returns`` against the best Sharpe that luck would have produced.

    ``returns`` belong to the strategy you picked. ``trial_sharpes`` holds the
    per period Sharpe ratio of every strategy you tried, the winner included.
    """
    trials = np.asarray(trial_sharpes, dtype=float)
    if trials.ndim != 1 or len(trials) < 2:
        raise ValueError("need the Sharpe ratios of at least two trials")
    sharpe, skew, kurtosis, n_obs = return_moments(returns)
    hurdle = expected_max_sharpe(len(trials), float(trials.var(ddof=1)))
    return probabilistic_sharpe_ratio(sharpe, n_obs, skew, kurtosis, hurdle)


def min_track_record_length(
    sharpe: float, skew: float = 0.0, kurtosis: float = 3.0, benchmark: float = 0.0, confidence: float = 0.95
) -> float:
    """Number of observations needed for the PSR to reach ``confidence``.

    Returns ``inf`` when the observed Sharpe does not beat the benchmark,
    because no amount of the same performance would be enough.
    """
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")
    if sharpe <= benchmark:
        return math.inf
    term = _sharpe_variance_term(sharpe, skew, kurtosis)
    return float(1.0 + term * (ndtri(confidence) / (sharpe - benchmark)) ** 2)


def _demo() -> None:
    rng = np.random.default_rng(7)
    # 200 strategies with no edge at all, two years of daily returns each.
    trials = rng.normal(0.0, 0.01, size=(200, 504))
    sharpes = trials.mean(axis=1) / trials.std(axis=1, ddof=1)
    best = trials[np.argmax(sharpes)]
    sharpe, skew, kurtosis, n_obs = return_moments(best)

    print("Best of 200 strategies that have no edge")
    print(f"  annualised Sharpe      {sharpe * math.sqrt(252):.2f}")
    print(f"  PSR against zero       {probabilistic_sharpe_ratio(sharpe, n_obs, skew, kurtosis):.1%}")
    hurdle = expected_max_sharpe(len(sharpes), float(sharpes.var(ddof=1)))
    print(f"  luck hurdle, annual    {hurdle * math.sqrt(252):.2f}")
    print(f"  deflated Sharpe ratio  {deflated_sharpe_ratio(best, sharpes):.1%}")

    daily = 1.0 / math.sqrt(252)
    for annual in (0.5, 1.0, 2.0):
        years = min_track_record_length(annual * daily) / 252
        print(f"Sharpe {annual:.1f} needs {years:.1f} years of daily data to clear zero at 95%")


if __name__ == "__main__":
    _demo()
