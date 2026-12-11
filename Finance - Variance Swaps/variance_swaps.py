"""
Variance Swaps
--------------
A variance swap pays the difference between the variance a stock actually
realises over the life of the trade and a strike agreed on day one. There is
no option to exercise and no delta to hedge on the payoff itself. You are
buying or selling volatility directly.

The surprising part is that the fair strike can be read straight off the
option market. Carr and Madan, and Demeterfi, Derman, Kamal and Zou, showed
that a static portfolio of out of the money puts and calls, weighted by
``1 / K^2``, replicates the log contract, and the log contract pays realised
variance. This module builds that replication strike by strike.

Conventions: volatilities are decimals (0.20 for 20%), payoffs are quoted in
vol points the way dealers do, so a vega notional of $100,000 makes or loses
roughly $100,000 per vol point near the strike.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

TRADING_DAYS = 252


def realized_variance(prices, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised realised variance from a price path.

    Term sheets use the zero mean estimator, ``(252 / N) * sum(r_t^2)`` with
    log returns, not the sample variance. Dropping the mean makes the payoff
    additive across days, which is what makes replication work.
    """
    p = np.asarray(prices, dtype=float)
    if p.ndim != 1 or len(p) < 2:
        raise ValueError("need at least two prices")
    if np.any(p <= 0):
        raise ValueError("prices must be positive")
    r = np.diff(np.log(p))
    return float(periods_per_year * np.mean(r**2))


def realized_volatility(prices, periods_per_year: int = TRADING_DAYS) -> float:
    return math.sqrt(realized_variance(prices, periods_per_year))


def variance_notional(vega_notional: float, strike_vol: float) -> float:
    """Dollars per variance point, ``vega / (2 * K)`` with ``K`` in vol points."""
    if strike_vol <= 0:
        raise ValueError("strike_vol must be positive")
    return vega_notional / (2.0 * strike_vol * 100.0)


def variance_swap_payoff(realized_vol: float, strike_vol: float, vega_notional: float) -> float:
    """Payoff to the long side at expiry.

    ``N_var * (sigma_R^2 - K^2)`` with both in vol points. Because the payoff
    is quadratic in realised vol, a long position gains more from a move up
    than it loses from the same move down. That is the convexity a variance
    swap buyer pays for.
    """
    r_pts = realized_vol * 100.0
    k_pts = strike_vol * 100.0
    return float(variance_notional(vega_notional, strike_vol) * (r_pts**2 - k_pts**2))


def black_price(forward: float, strike, expiry: float, rate: float, vol, call: bool):
    """Black (1976) price of a European option on a forward.

    Accepts arrays for ``strike`` and ``vol`` so a whole strip prices at once.
    """
    k = np.asarray(strike, dtype=float)
    v = np.asarray(vol, dtype=float)
    sd = v * math.sqrt(expiry)
    d1 = (np.log(forward / k) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    df = math.exp(-rate * expiry)
    if call:
        return df * (forward * ndtr(d1) - k * ndtr(d2))
    return df * (k * ndtr(-d2) - forward * ndtr(-d1))


def otm_strip(forward: float, expiry: float, rate: float, strikes, vols) -> tuple[np.ndarray, float]:
    """Prices of the out of the money options used for replication.

    Puts below ``K0`` (the first strike at or under the forward), calls above
    it, and the average of the put and call at ``K0`` itself. Returns the
    prices and ``K0``.
    """
    k = np.asarray(strikes, dtype=float)
    v = np.broadcast_to(np.asarray(vols, dtype=float), k.shape)
    if k.ndim != 1 or len(k) < 3:
        raise ValueError("need at least three strikes")
    if np.any(np.diff(k) <= 0):
        raise ValueError("strikes must be strictly increasing")
    below = np.where(k <= forward)[0]
    if len(below) == 0 or below[-1] == len(k) - 1:
        raise ValueError("strikes must straddle the forward")
    i0 = below[-1]
    puts = black_price(forward, k, expiry, rate, v, call=False)
    calls = black_price(forward, k, expiry, rate, v, call=True)
    q = np.where(k < k[i0], puts, calls)
    q[i0] = 0.5 * (puts[i0] + calls[i0])
    return q, float(k[i0])


def fair_variance_strike(forward: float, expiry: float, rate: float, strikes, otm_prices, k0: float) -> float:
    """Fair variance from a discrete strip of option prices.

    The CBOE VIX formula, which is the discrete version of the replication
    result::

        K_var = (2 / T) * sum(dK_i / K_i^2 * e^{rT} * Q(K_i)) - (1 / T) * (F / K0 - 1)^2

    ``dK_i`` is half the gap between neighbouring strikes (one sided at the
    ends). The last term corrects for using ``K0`` instead of ``F`` as the
    point where puts switch to calls.
    """
    k = np.asarray(strikes, dtype=float)
    q = np.asarray(otm_prices, dtype=float)
    dk = np.empty_like(k)
    dk[1:-1] = 0.5 * (k[2:] - k[:-2])
    dk[0] = k[1] - k[0]
    dk[-1] = k[-1] - k[-2]
    total = np.sum(dk / k**2 * math.exp(rate * expiry) * q)
    return float(2.0 / expiry * total - (forward / k0 - 1.0) ** 2 / expiry)


def skewed_vols(strikes, forward: float, atm_vol: float, skew: float) -> np.ndarray:
    """A simple linear-in-log-moneyness smile, floored at 1% vol."""
    k = np.asarray(strikes, dtype=float)
    return np.maximum(atm_vol + skew * np.log(k / forward), 0.01)


def convexity_adjusted_vol(fair_variance: float, variance_of_variance: float) -> float:
    """Approximate fair volatility swap strike.

    ``E[sqrt(V)]`` is less than ``sqrt(E[V])`` by Jensen's inequality. A
    second order expansion gives ``sqrt(K_var) - Var(V) / (8 * K_var^1.5)``,
    so a vol swap always strikes below the square root of the variance strike.
    """
    if fair_variance <= 0:
        raise ValueError("fair_variance must be positive")
    if variance_of_variance < 0:
        raise ValueError("variance_of_variance must be non-negative")
    return float(math.sqrt(fair_variance) - variance_of_variance / (8.0 * fair_variance**1.5))


def mark_to_market(
    realized_vol_so_far: float,
    elapsed: float,
    implied_vol_remaining: float,
    expiry: float,
    strike_vol: float,
    vega_notional: float,
    rate: float = 0.0,
) -> float:
    """Value of a variance swap part way through its life.

    Variance is additive in time, so expected total variance is the time
    weighted blend of what has already happened and what the market now
    implies for the rest::

        E[V] = (t / T) * sigma_realised^2 + ((T - t) / T) * sigma_implied^2
    """
    if not 0 <= elapsed <= expiry:
        raise ValueError("elapsed must lie between 0 and expiry")
    w = elapsed / expiry
    expected_pts = 1e4 * (w * realized_vol_so_far**2 + (1 - w) * implied_vol_remaining**2)
    n_var = variance_notional(vega_notional, strike_vol)
    return float(n_var * math.exp(-rate * (expiry - elapsed)) * (expected_pts - (strike_vol * 100.0) ** 2))


def simulate_gbm(s0: float, vol: float, days: int, seed: int = 0, drift: float = 0.0) -> np.ndarray:
    """Daily geometric Brownian motion path with ``days + 1`` prices."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / TRADING_DAYS
    shocks = (drift - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * rng.standard_normal(days)
    return s0 * np.exp(np.concatenate([[0.0], np.cumsum(shocks)]))


if __name__ == "__main__":
    F, T, r = 100.0, 0.25, 0.04
    strikes = np.arange(40.0, 200.5, 1.0)

    print("Fair variance strike from a strip of out of the money options")
    print(f"{'smile':>10}{'ATM vol':>10}{'fair vol':>11}")
    for label, skew in [("flat", 0.0), ("skewed", -0.15), ("steep", -0.30)]:
        vols = skewed_vols(strikes, F, 0.20, skew)
        q, k0 = otm_strip(F, T, r, strikes, vols)
        k_var = fair_variance_strike(F, T, r, strikes, q, k0)
        print(f"{label:>10}{0.20:>10.2%}{math.sqrt(k_var):>11.2%}")
    print("A downside skew makes the puts dear, and the 1/K^2 weight leans on them.")

    vega = 100_000
    print(f"\nPayoff on ${vega:,} vega notional struck at 20 vol")
    for rv in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
        pay = variance_swap_payoff(rv, 0.20, vega)
        print(f"  realised {rv:>5.0%}: {pay:>12,.0f}   (linear vega approx {vega * (rv - 0.20) * 100:>12,.0f})")

    path = simulate_gbm(100.0, 0.25, 63, seed=7)
    print(f"\nOne simulated quarter at 25% vol realised {realized_volatility(path):.2%}")

    mtm = mark_to_market(0.30, 0.125, 0.22, 0.25, 0.20, vega, rate=r)
    print(f"Half way through, 30 vol realised and 22 implied: MTM = ${mtm:,.0f}")
