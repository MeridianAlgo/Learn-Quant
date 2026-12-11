"""
Fractional Differentiation
--------------------------
Prices are not stationary, so most statistical models cannot use them
directly. The usual fix is to take returns, which is a first difference, and
returns are stationary. But a first difference also throws away almost all of
the memory in the series. Today's return says nothing about where the price
level has been.

Fractional differentiation, popularised for finance by Marcos Lopez de Prado,
asks for a little less. Instead of differencing with ``d = 1`` it uses a
fractional ``d`` between 0 and 1, which removes just enough of the trend to
pass a stationarity test while keeping as much memory as possible.

Everything here, including the Augmented Dickey Fuller test, is written with
NumPy only so each step can be read.
"""

from __future__ import annotations

import numpy as np

# MacKinnon's 5% critical value for an ADF regression with a constant and no
# trend. Good enough for a few hundred observations or more.
ADF_CRITICAL_5PCT = -2.86


def fracdiff_weights(d: float, threshold: float = 1e-4, max_size: int = 10_000) -> np.ndarray:
    """Weights of the fractional difference operator ``(1 - B)^d``.

    Expanding the binomial series gives the recursion::

        w_0 = 1,    w_k = -w_{k-1} * (d - k + 1) / k

    For whole numbers the series stops: ``d = 1`` gives ``[1, -1]``. For
    fractional ``d`` it goes on forever with slowly shrinking weights, so we
    cut it off once a weight falls below ``threshold`` in absolute value.
    """
    if d < 0:
        raise ValueError("d must be non-negative")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    w = [1.0]
    k = 1
    while k < max_size:
        nxt = -w[-1] * (d - k + 1) / k
        if abs(nxt) < threshold:
            break
        w.append(nxt)
        k += 1
    return np.array(w)


def fracdiff(series, d: float, threshold: float = 1e-4) -> np.ndarray:
    """Fixed width window fractional difference.

    Every output point uses the same set of weights, so the transformed
    series has a stable distribution over time. The first ``len(w) - 1``
    points do not have enough history and come back as NaN.
    """
    x = np.asarray(series, dtype=float)
    if x.ndim != 1:
        raise ValueError("series must be 1-D")
    w = fracdiff_weights(d, threshold)
    width = len(w)
    out = np.full(len(x), np.nan)
    if width > len(x):
        return out
    # Convolution applies w_0 to the current value, w_1 to the one before, ...
    out[width - 1 :] = np.convolve(x, w, mode="valid")
    return out


def adf_statistic(series, lags: int = 1) -> float:
    """Augmented Dickey Fuller t statistic, constant and no trend.

    Regress ``dy_t`` on a constant, ``y_{t-1}`` and ``lags`` lagged
    differences. If the series has a unit root the coefficient on ``y_{t-1}``
    is zero. Its t statistic below the critical value (about -2.86 at 5%)
    rejects the unit root, meaning the series looks stationary.
    """
    y = np.asarray(series, dtype=float)
    y = y[~np.isnan(y)]
    if len(y) < lags + 10:
        raise ValueError("series too short for the requested lags")
    dy = np.diff(y)
    target = dy[lags:]
    cols = [np.ones_like(target), y[lags:-1]]
    for i in range(1, lags + 1):
        cols.append(dy[lags - i : -i])
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ beta
    dof = len(target) - X.shape[1]
    sigma2 = resid @ resid / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    return float(beta[1] / np.sqrt(cov[1, 1]))


def memory_correlation(original, transformed) -> float:
    """Correlation between the input and its transform on overlapping points.

    A quick read on how much of the original level survives. Returns are
    close to uncorrelated with prices, while a lightly differenced series
    still tracks them closely.
    """
    a = np.asarray(original, dtype=float)
    b = np.asarray(transformed, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    if mask.sum() < 3:
        raise ValueError("not enough overlapping points")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def scan_d(series, d_values, threshold: float = 1e-4, lags: int = 1) -> list[dict]:
    """ADF statistic and memory retained for each candidate ``d``."""
    rows = []
    for d in d_values:
        fd = fracdiff(series, d, threshold)
        rows.append(
            {
                "d": float(d),
                "adf": adf_statistic(fd, lags),
                "correlation": memory_correlation(series, fd),
                "window": len(fracdiff_weights(d, threshold)),
            }
        )
    return rows


def min_stationary_d(series, d_values=None, threshold: float = 1e-4, critical: float = ADF_CRITICAL_5PCT) -> float:
    """Smallest ``d`` whose fractional difference passes the ADF test.

    Returns ``nan`` if none of the candidates do.
    """
    if d_values is None:
        d_values = np.round(np.arange(0.0, 1.01, 0.05), 2)
    for row in scan_d(series, d_values, threshold):
        if row["adf"] < critical:
            return row["d"]
    return float("nan")


def simulate_log_prices(n: int = 2000, drift: float = 0.0003, vol: float = 0.01, seed: int = 0) -> np.ndarray:
    """Random walk with drift in log price space, starting at log(100)."""
    rng = np.random.default_rng(seed)
    return np.log(100.0) + np.cumsum(drift + vol * rng.standard_normal(n))


if __name__ == "__main__":
    logp = simulate_log_prices()

    print("Weights for a few values of d (first six):")
    for d in [0.0, 0.3, 0.5, 1.0]:
        w = fracdiff_weights(d)
        print(f"  d={d:<4} len={len(w):>4}  {np.round(w[:6], 4)}")

    print(f"\n{'d':>6}{'ADF':>9}{'corr':>8}{'window':>8}")
    for row in scan_d(logp, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]):
        flag = "  stationary" if row["adf"] < ADF_CRITICAL_5PCT else ""
        print(f"{row['d']:>6.2f}{row['adf']:>9.2f}{row['correlation']:>8.3f}{row['window']:>8}{flag}")

    d_star = min_stationary_d(logp)
    print(f"\nSmallest d that passes ADF at 5%: {d_star}")
    print("Returns (d = 1) pass easily but keep almost none of the price memory.")
