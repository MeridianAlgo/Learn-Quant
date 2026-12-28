# Finance, Futures Curve

<p class="lq-meta">Intermediate <span>/</span> Options, Derivatives & Finance <span>/</span> Python <span>/</span> <a href="https://github.com/MeridianAlgo/Learn-Quant/tree/main/Finance%20-%20Futures%20Curve">source</a></p>


A futures curve shows the price agreed today for delivery at each future date,
and its slope decides what a long position earns when spot goes nowhere. This
lesson covers cost of carry pricing, contango and backwardation, and the roll
yield that has surprised many commodity investors.

## The pieces

* `futures_price(spot, rate, expiry, storage, convenience_yield)` is the cost
  of carry price.
* `implied_convenience_yield(...)` backs the convenience yield out of a market
  price.
* `roll_yield(near_price, far_price, near_expiry, far_expiry)` annualises the
  slope between two contracts.
* `curve_shape(expiries, prices)` labels a curve contango, backwardation, flat
  or mixed.
* `return_decomposition(...)` splits a futures return into spot and roll.

## Cost of carry

```
F = S * exp((r + u - y) * T)
```

`r` is the financing rate, `u` the storage cost and `y` the convenience yield,
the benefit of holding the physical thing today, such as keeping a refinery
running. Stocks fit the same formula with the dividend yield as `y`.

| Market | Carry | Curve |
|---|---|---|
| Plenty of supply, full storage | `r + u > y` | contango, rising |
| Shortage, buyers need it now | `y > r + u` | backwardation, falling |

## Roll yield

A contract converges to spot as it expires. If the curve keeps its shape, a
long in contango buys high and drifts down, and a long in backwardation buys
low and drifts up.

```
roll yield = ln(F_near / F_far) / (T_far - T_near)

ln(F_end / F_start) = spot return + roll return
```

The second line is an identity, so nothing is left unexplained.

## Example

```python
from futures_curve import futures_price, implied_convenience_yield

f = futures_price(spot=80.0, rate=0.04, expiry=0.5, storage=0.02, convenience_yield=0.10)
print(f, implied_convenience_yield(80.0, f, 0.04, 0.5, storage=0.02))
```

## Things to watch

* A backwardated curve does not predict that prices will fall. It reflects how
  valuable the commodity is right now.
* Roll yield is what you earn only if the curve does not move. It usually does.
* Arbitrage pins the price tightly only for things that are cheap to store and
  possible to sell short. Electricity and live cattle stray much further.

## Where to go next

* For forwards on currencies see
  [`Finance - FX Tools`](Finance - FX Tools.md).
* For curves built from interest rates see
  [`Finance - Yield Curve`](Finance - Yield Curve.md).
* For options priced on a forward see
  [`Finance - Variance Swaps`](Finance - Variance Swaps.md).

---

## Running it

```bash
cd "Finance - Futures Curve"
python "futures_curve.py"
```

## More in Options, Derivatives & Finance

- [Advanced Options Pricing](Advanced Options Pricing.md): This module covers advanced mathematical techniques for pricing financial derivatives.
- [Black-Scholes Option Pricing](Black-Scholes Option Pricing.md): This module lets you price basic stock options (calls and puts) using the Black-Scholes formula, a foundation of modern financial analysis.
- [Bond Price and Yield](Bond Price and Yield.md): This utility lets you calculate the fair price of a bond or estimate its yield to maturity (YTM), two of the most basic (and important!) ideas in investing.
- [CAPM](CAPM.md): CAPM is the idea that won a Nobel Prize and still anchors how the industry thinks about return and risk.
- [Discounted Cash Flow (DCF)](Discounted Cash Flow (DCF).md): This tool calculates the present value of a series of future cash flows—the basic principle behind valuing businesses, real estate, projects, and stocks!
- [Dividend Tracker](Dividend Tracker.md): This tool lets you track upcoming dividends for a list of stocks, calculate expected income, and view a dividend calendar.

[Every module on one page](modules.md) or [suggested reading orders](learning-paths.md).
