"""
Futures Curve, Carry and Roll Yield
-----------------------------------
A futures price is not a forecast. For something you can store, arbitrage ties
it to spot: buy today, pay to finance and store it, and collect whatever
benefit comes from having it on hand (the convenience yield).

    F = S * exp((r + u - y) * T)

When ``F`` rises with maturity the curve is in contango, and when it falls the
curve is in backwardation. A long futures position that keeps rolling earns or
pays that slope, which is why a fund can lose money while spot goes nowhere.

Conventions: rates and yields are continuously compounded and annual, expiries
are in years.
"""

from __future__ import annotations

import math

import numpy as np


def _require_positive(**values: float) -> None:
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive number")


def futures_price(
    spot: float, rate: float, expiry: float, storage: float = 0.0, convenience_yield: float = 0.0
) -> float:
    """Cost of carry price ``S * exp((r + u - y) * T)``."""
    _require_positive(spot=spot)
    if expiry < 0:
        raise ValueError("expiry cannot be negative")
    return float(spot * math.exp((rate + storage - convenience_yield) * expiry))


def implied_convenience_yield(spot: float, futures: float, rate: float, expiry: float, storage: float = 0.0) -> float:
    """The convenience yield that makes the cost of carry price match the market."""
    _require_positive(spot=spot, futures=futures, expiry=expiry)
    return float(rate + storage - math.log(futures / spot) / expiry)


def roll_yield(near_price: float, far_price: float, near_expiry: float, far_expiry: float) -> float:
    """Annualised slope between two contracts, from the long's point of view.

    Positive in backwardation (the far contract is cheaper and drifts up if the
    curve holds its shape), negative in contango.
    """
    _require_positive(near_price=near_price, far_price=far_price)
    if far_expiry <= near_expiry:
        raise ValueError("far_expiry must be after near_expiry")
    return float(math.log(near_price / far_price) / (far_expiry - near_expiry))


def curve_shape(expiries, prices) -> str:
    """``"contango"``, ``"backwardation"``, ``"flat"`` or ``"mixed"``."""
    t = np.asarray(expiries, dtype=float)
    p = np.asarray(prices, dtype=float)
    if t.ndim != 1 or t.shape != p.shape or len(t) < 2:
        raise ValueError("need matching expiries and prices for at least two contracts")
    if np.any(np.diff(t) <= 0):
        raise ValueError("expiries must be strictly increasing")
    steps = np.diff(p)
    if np.all(steps == 0):
        return "flat"
    if np.all(steps >= 0):
        return "contango"
    if np.all(steps <= 0):
        return "backwardation"
    return "mixed"


def return_decomposition(
    spot_start: float, spot_end: float, futures_start: float, futures_end: float
) -> tuple[float, float]:
    """Split a long futures log return into ``(spot_return, roll_return)``.

    The two always add up to ``ln(futures_end / futures_start)``. The roll part
    is the change in the futures to spot basis over the holding period.
    """
    _require_positive(spot_start=spot_start, spot_end=spot_end, futures_start=futures_start, futures_end=futures_end)
    spot_return = math.log(spot_end / spot_start)
    roll_return = math.log(futures_end / futures_start) - spot_return
    return spot_return, roll_return


def _demo() -> None:
    spot, rate = 80.0, 0.04
    expiries = [1 / 12, 3 / 12, 6 / 12, 1.0]
    markets = {"glut, full tanks": (0.06, 0.01), "shortage": (0.02, 0.15)}

    for label, (storage, convenience) in markets.items():
        prices = [futures_price(spot, rate, t, storage, convenience) for t in expiries]
        print(f"{label}: {curve_shape(expiries, prices)}")
        print("  " + "  ".join(f"{t * 12:.0f}m {p:.2f}" for t, p in zip(expiries, prices)))
        print(f"  roll yield 1m to 3m: {roll_yield(prices[0], prices[1], expiries[0], expiries[1]):+.1%} a year")

    # Spot ends the year where it started and the long still loses in contango.
    start = futures_price(spot, rate, 1.0, storage=0.06, convenience_yield=0.01)
    spot_part, roll_part = return_decomposition(spot, spot, start, spot)
    print(f"\nFlat spot, one year contango contract: spot {spot_part:+.1%}, roll {roll_part:+.1%}")


if __name__ == "__main__":
    _demo()
