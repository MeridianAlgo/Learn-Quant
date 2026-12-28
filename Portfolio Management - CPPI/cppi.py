"""
Constant Proportion Portfolio Insurance (CPPI)
----------------------------------------------
CPPI protects a floor without buying an option. Each period you measure the
cushion, which is wealth minus the floor, and put a fixed multiple of it into
the risky asset. The rest earns the safe rate. Losses shrink the cushion, so
the strategy sells on the way down, and gains grow it, so it buys on the way up.

The guarantee holds only if you can trade before the cushion is gone. A single
period fall of roughly ``1 / multiplier`` blows through the floor. That is gap
risk.

Conventions: returns and the safe rate are simple per period numbers, and the
floor is a fraction of starting wealth that accretes at the safe rate.
"""

from __future__ import annotations

import numpy as np


def cppi(
    risky_returns,
    floor: float = 0.8,
    multiplier: float = 3.0,
    safe_rate: float = 0.0,
    max_leverage: float = 1.0,
    initial: float = 1.0,
) -> dict[str, np.ndarray]:
    """Run CPPI over a series of risky asset returns.

    Returns a dict with ``wealth`` and ``floor`` (one entry per date, including
    the start) and ``risky_weight`` (one entry per period, decided before that
    period's return is known). ``max_leverage`` caps the risky weight, so 1.0
    means no borrowing.
    """
    r = np.asarray(risky_returns, dtype=float)
    if r.ndim != 1 or len(r) == 0:
        raise ValueError("risky_returns must be a non empty one dimensional series")
    if not np.all(np.isfinite(r)) or np.any(r < -1.0):
        raise ValueError("returns must be finite and no worse than -100%")
    if not 0.0 <= floor <= 1.0:
        raise ValueError("floor must be between 0 and 1")
    if multiplier <= 0 or max_leverage <= 0 or initial <= 0:
        raise ValueError("multiplier, max_leverage and initial must be positive")
    if safe_rate <= -1.0:
        raise ValueError("safe_rate must be above -100%")

    wealth = np.empty(len(r) + 1)
    floors = floor * initial * (1.0 + safe_rate) ** np.arange(len(r) + 1)
    weights = np.zeros(len(r))
    wealth[0] = initial

    for t, ret in enumerate(r):
        w = wealth[t]
        cushion = max(w - floors[t], 0.0)
        exposure = min(multiplier * cushion, max_leverage * max(w, 0.0))
        weights[t] = exposure / w if w > 0 else 0.0
        wealth[t + 1] = w + exposure * ret + (w - exposure) * safe_rate

    return {"wealth": wealth, "floor": floors, "risky_weight": weights}


def breach_return(multiplier: float, safe_rate: float = 0.0) -> float:
    """One period risky return below which an uncapped CPPI ends under its floor.

    Next period's cushion is ``C * (1 + r + m * (R - r))``, which turns
    negative when ``R < r - (1 + r) / m``.
    """
    if multiplier <= 0:
        raise ValueError("multiplier must be positive")
    return safe_rate - (1.0 + safe_rate) / multiplier


def max_drawdown(wealth) -> float:
    """Largest peak to trough fall of a wealth path, as a positive fraction."""
    w = np.asarray(wealth, dtype=float)
    peak = np.maximum.accumulate(w)
    return float(np.max((peak - w) / peak))


def _demo() -> None:
    rng = np.random.default_rng(3)
    calm = rng.normal(0.0006, 0.009, 180)
    crash = rng.normal(-0.006, 0.025, 72)
    returns = np.concatenate([calm, crash])

    held = np.concatenate([[1.0], np.cumprod(1.0 + returns)])
    result = cppi(returns, floor=0.85, multiplier=4.0, safe_rate=0.04 / 252)

    print("One year with a crash at the end")
    print(f"  buy and hold  final {held[-1]:.3f}  max drawdown {max_drawdown(held):.1%}")
    print(
        f"  CPPI          final {result['wealth'][-1]:.3f}  max drawdown {max_drawdown(result['wealth']):.1%}"
        f"  floor {result['floor'][-1]:.3f}"
    )

    print(f"\nWith multiplier 4 a one day fall worse than {breach_return(4.0):.0%} breaks the floor")
    gap = cppi([-0.35], floor=0.85, multiplier=4.0)
    print(f"  after a 35% gap: wealth {gap['wealth'][-1]:.3f} against a floor of 0.850")


if __name__ == "__main__":
    _demo()
