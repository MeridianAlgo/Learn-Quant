# Finance, Variance Swaps

<p class="lq-meta">Intermediate <span>/</span> Options, Derivatives & Finance <span>/</span> Python <span>/</span> <a href="https://github.com/MeridianAlgo/Learn-Quant/tree/main/Finance%20-%20Variance%20Swaps">source</a></p>


A variance swap pays the difference between the variance a stock realises
over the life of the trade and a strike fixed on day one. It is the cleanest
way to trade volatility: no strike to pick, no delta to hedge, no exposure to
where the stock ends up. The fair strike, remarkably, can be read straight
off the listed option market, and this lesson does exactly that.

## The pieces

* `realized_variance(prices)` uses the term sheet estimator, the mean of
  squared log returns times 252, with no mean subtracted.
* `variance_notional(vega_notional, strike_vol)` converts the vega notional
  quoted by dealers into dollars per variance point.
* `variance_swap_payoff(realized_vol, strike_vol, vega_notional)` is the
  payoff to the long side at expiry.
* `black_price(...)` prices a European option on a forward.
* `otm_strip(forward, expiry, rate, strikes, vols)` prices the out of the
  money puts and calls used for replication.
* `fair_variance_strike(...)` is the discrete replication formula, the same
  one the CBOE uses for the VIX.
* `convexity_adjusted_vol(fair_variance, variance_of_variance)` approximates
  the fair strike of a volatility swap.
* `mark_to_market(...)` values a swap part way through its life.

## The payoff

```
payoff = N_var * (sigma_realised^2 - K^2)        (both in vol points)
N_var  = vega_notional / (2 * K)
```

With $100,000 vega struck at 20, a realised 25 pays
`2,500 * (625 - 400) = $562,500`, more than the $500,000 a linear vega
position would make. A realised 15 loses only $437,500. That asymmetry is
convexity, and it is why selling variance in a crash is so painful.

## Why options replicate variance

Under a diffusion, a delta hedged position in the log contract `-ln(S_T)`
earns exactly half the realised variance. The log contract cannot be bought,
but any smooth payoff can be built from a strip of calls and puts, and for
the log contract the weight on each option is `1 / K^2`. Discretise that
integral over listed strikes and you get:

```
K_var = (2 / T) * sum( dK_i / K_i^2 * e^{rT} * Q(K_i) ) - (1 / T) * (F / K0 - 1)^2
```

where `Q(K_i)` is the out of the money option price at strike `K_i` and
`K0` is the first strike at or below the forward.

The demo shows the result. On a flat 20% smile the fair strike comes out at
20%. Add a downside skew and it rises above the at the money vol, because
the `1 / K^2` weight leans hardest on the cheap looking, but actually dear,
low strike puts.

## Volatility swaps are cheaper

A vol swap pays realised vol, not variance. Since the square root is
concave, `E[sqrt(V)] < sqrt(E[V])`, and a second order expansion gives:

```
K_vol ~= sqrt(K_var) - Var(V) / (8 * K_var^1.5)
```

The more uncertain future variance is, the bigger the gap.

## Mark to market

Variance adds up over time, so half way through a trade the expected total
is a time weighted blend:

```
E[V] = (t / T) * realised^2 + ((T - t) / T) * implied_remaining^2
```

Plug that into the payoff and discount for the time left.

## Example

```python
import numpy as np
from variance_swaps import otm_strip, fair_variance_strike, skewed_vols

strikes = np.arange(40.0, 200.5, 1.0)
vols = skewed_vols(strikes, 100.0, 0.20, -0.15)
q, k0 = otm_strip(100.0, 0.25, 0.04, strikes, vols)
print(fair_variance_strike(100.0, 0.25, 0.04, strikes, q, k0) ** 0.5)
```

## Things to watch

* Replication needs strikes far into the wings. Truncating the strip
  understates fair variance, which is one reason index variance often
  trades above the VIX.
* Jumps break the exact replication. A crash adds realised variance the log
  contract does not fully capture, and single stock variance swaps usually
  carry a cap (often 2.5 times the strike) for that reason.
* Realised variance is computed from closing prices. Intraday moves that
  reverse before the close never count.

## Where to go next

* For the option prices behind the strip see
  [`Black-Scholes Option Pricing`](Black-Scholes Option Pricing.md) and
  [`Finance - Implied Volatility Surface`](Finance - Implied Volatility Surface.md).
* For the estimators of realised vol see
  [`Finance - Volatility Calculator`](Finance - Volatility Calculator.md).
* For forecasting the variance you are trading see
  [`Quantitative Methods - GARCH`](Quantitative Methods - GARCH.md).

---

## Running it

```bash
cd "Finance - Variance Swaps"
python "variance_swaps.py"
```

## More in Options, Derivatives & Finance

- [Advanced Options Pricing](Advanced Options Pricing.md): This module covers advanced mathematical techniques for pricing financial derivatives.
- [Black-Scholes Option Pricing](Black-Scholes Option Pricing.md): This module lets you price basic stock options (calls and puts) using the Black-Scholes formula, a foundation of modern financial analysis.
- [Bond Price and Yield](Bond Price and Yield.md): This utility lets you calculate the fair price of a bond or estimate its yield to maturity (YTM), two of the most basic (and important!) ideas in investing.
- [CAPM](CAPM.md): CAPM is the idea that won a Nobel Prize and still anchors how the industry thinks about return and risk.
- [Discounted Cash Flow (DCF)](Discounted Cash Flow (DCF).md): This tool calculates the present value of a series of future cash flows—the basic principle behind valuing businesses, real estate, projects, and stocks!
- [Dividend Tracker](Dividend Tracker.md): This tool lets you track upcoming dividends for a list of stocks, calculate expected income, and view a dividend calendar.

[Every module on one page](modules.md) or [suggested reading orders](learning-paths.md).
