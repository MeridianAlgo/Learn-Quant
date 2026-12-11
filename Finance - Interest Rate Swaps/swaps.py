"""
Interest Rate Swaps
-------------------
A plain vanilla interest rate swap trades a fixed coupon for a floating one on
the same notional. Nobody exchanges the notional, only the coupons, so the
whole contract comes down to two streams of cash flows and one discount curve.

This module does the three jobs a swap desk does every morning.

1. Bootstrap discount factors from the par swap rates quoted in the market.
2. Price any swap off that curve: par rate, annuity, present value.
3. Measure risk by bumping the quotes one basis point and repricing (DV01).

It uses a single curve for both projection and discounting, which is how
swaps were priced before 2008 and is still the right first model to learn.
"""

from __future__ import annotations

import numpy as np


def payment_times(maturity: float, freq: int = 1) -> np.ndarray:
    """Coupon dates in years for a swap paying ``freq`` times a year."""
    if freq <= 0:
        raise ValueError("freq must be positive")
    n = round(maturity * freq)
    if n < 1 or not np.isclose(n / freq, maturity):
        raise ValueError("maturity must be a whole number of coupon periods")
    return np.arange(1, n + 1) / freq


def interpolate_par_curve(tenors, rates, freq: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Fill in a par rate for every coupon date by linear interpolation.

    Markets quote 1y, 2y, 3y, 5y, 7y, 10y and so on, but bootstrapping needs a
    rate at every coupon date. Linear interpolation in the par rate is the
    simplest scheme that keeps the quoted points exact.
    """
    tenors = np.asarray(tenors, dtype=float)
    rates = np.asarray(rates, dtype=float)
    if tenors.shape != rates.shape or tenors.ndim != 1 or len(tenors) == 0:
        raise ValueError("tenors and rates must be 1-D arrays of the same length")
    if np.any(np.diff(tenors) <= 0):
        raise ValueError("tenors must be strictly increasing")
    grid = payment_times(tenors[-1], freq)
    return grid, np.interp(grid, tenors, rates)


def bootstrap_discount_factors(par_rates, freq: int = 1) -> np.ndarray:
    """Discount factors that reprice every par swap to exactly zero.

    ``par_rates[i]`` is the par swap rate for maturity ``(i + 1) / freq``.
    A par swap has zero value, so its fixed leg must be worth the floating
    leg, and on a single curve the floating leg is worth ``1 - DF_n``::

        S_n * tau * (DF_1 + ... + DF_n) = 1 - DF_n

    Each new maturity adds one unknown, ``DF_n``, and the rest are already
    known from the shorter swaps, so we can solve for them one at a time.
    """
    par = np.asarray(par_rates, dtype=float)
    if par.ndim != 1 or len(par) == 0:
        raise ValueError("par_rates must be a non-empty 1-D array")
    tau = 1.0 / freq
    dfs = np.empty_like(par)
    running = 0.0
    for i, s in enumerate(par):
        dfs[i] = (1.0 - s * tau * running) / (1.0 + s * tau)
        if dfs[i] <= 0:
            raise ValueError("par rates imply a non-positive discount factor")
        running += dfs[i]
    return dfs


def zero_rates(dfs, times) -> np.ndarray:
    """Continuously compounded zero rates, ``-ln(DF) / t``."""
    dfs = np.asarray(dfs, dtype=float)
    times = np.asarray(times, dtype=float)
    return -np.log(dfs) / times


def forward_rates(dfs, freq: int = 1) -> np.ndarray:
    """Simple forward rate for each coupon period.

    The first period's forward is the rate from today to the first date.
    These are the rates the floating leg is expected to fix at.
    """
    dfs = np.asarray(dfs, dtype=float)
    tau = 1.0 / freq
    prev = np.concatenate([[1.0], dfs[:-1]])
    return (prev / dfs - 1.0) / tau


def annuity(dfs, freq: int = 1) -> float:
    """Present value of receiving 1 per year on every coupon date.

    Multiply by the notional and you get the value of one unit of fixed
    rate, which is why it is also called the PV01 of the fixed leg.
    """
    return float(np.sum(dfs) / freq)


def par_swap_rate(dfs, freq: int = 1) -> float:
    """Fixed rate that makes a new swap worth zero, ``(1 - DF_n) / annuity``."""
    dfs = np.asarray(dfs, dtype=float)
    return float((1.0 - dfs[-1]) / annuity(dfs, freq))


def swap_value(notional: float, fixed_rate: float, dfs, freq: int = 1, payer: bool = True) -> float:
    """Present value of a swap that starts today.

    A payer swap pays fixed and receives floating, so it gains when rates
    rise. Its value is ``N * (1 - DF_n) - N * K * annuity``. A receiver swap
    is the exact opposite trade.
    """
    dfs = np.asarray(dfs, dtype=float)
    floating = notional * (1.0 - dfs[-1])
    fixed = notional * fixed_rate * annuity(dfs, freq)
    value = floating - fixed
    return float(value if payer else -value)


def dv01(notional: float, fixed_rate: float, par_rates, freq: int = 1, payer: bool = True, bump: float = 1e-4) -> float:
    """Change in swap value for a one basis point parallel rise in par rates.

    The curve is rebuilt from bumped quotes rather than shifting the zero
    rates directly, because the quotes are what traders actually hedge with.
    A central difference keeps the answer accurate to second order.
    """
    par = np.asarray(par_rates, dtype=float)
    up = swap_value(notional, fixed_rate, bootstrap_discount_factors(par + bump, freq), freq, payer)
    down = swap_value(notional, fixed_rate, bootstrap_discount_factors(par - bump, freq), freq, payer)
    return float((up - down) / 2.0 * (1e-4 / bump))


def cashflow_table(notional: float, fixed_rate: float, dfs, freq: int = 1, payer: bool = True) -> list[dict]:
    """One row per coupon date with the projected floating and fixed flows."""
    dfs = np.asarray(dfs, dtype=float)
    times = np.arange(1, len(dfs) + 1) / freq
    fwd = forward_rates(dfs, freq)
    tau = 1.0 / freq
    sign = 1.0 if payer else -1.0
    rows = []
    for t, df, f in zip(times, dfs, fwd):
        flt = notional * f * tau
        fix = notional * fixed_rate * tau
        net = sign * (flt - fix)
        rows.append(
            {
                "time": float(t),
                "forward": float(f),
                "floating": float(flt),
                "fixed": float(fix),
                "net": float(net),
                "discount_factor": float(df),
                "pv": float(net * df),
            }
        )
    return rows


if __name__ == "__main__":
    # A rough upward sloping USD style curve, quoted annually.
    tenors = [1, 2, 3, 5, 7, 10]
    quotes = [0.0450, 0.0420, 0.0405, 0.0395, 0.0398, 0.0405]

    grid, par = interpolate_par_curve(tenors, quotes, freq=1)
    dfs = bootstrap_discount_factors(par, freq=1)

    print(f"{'T':>4}{'par %':>9}{'DF':>10}{'zero %':>9}{'fwd %':>9}")
    for t, s, df, z, f in zip(grid, par, dfs, zero_rates(dfs, grid), forward_rates(dfs)):
        print(f"{t:>4.0f}{s * 100:>9.3f}{df:>10.5f}{z * 100:>9.3f}{f * 100:>9.3f}")

    notional = 10_000_000
    print(f"\n10y par rate recovered from the curve: {par_swap_rate(dfs) * 100:.4f}%")

    # An old 10y payer swap struck at 3.50% is now in the money, rates are higher.
    k = 0.035
    print(f"Payer swap at {k:.2%} on $10m: PV = ${swap_value(notional, k, dfs):,.0f}")
    print(f"DV01 = ${dv01(notional, k, par):,.0f} per basis point")
    print(f"Annuity x notional x 1bp = ${annuity(dfs) * notional * 1e-4:,.0f} (close to the DV01)")

    print("\nProjected cash flows, payer side:")
    print(f"{'T':>4}{'float $':>12}{'fixed $':>12}{'net $':>12}{'PV $':>12}")
    for row in cashflow_table(notional, k, dfs):
        print(
            f"{row['time']:>4.0f}{row['floating']:>12,.0f}{row['fixed']:>12,.0f}{row['net']:>12,.0f}{row['pv']:>12,.0f}"
        )
