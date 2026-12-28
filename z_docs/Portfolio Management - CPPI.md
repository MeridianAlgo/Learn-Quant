# Portfolio Management, CPPI

<p class="lq-meta">Advanced <span>/</span> Portfolio Management <span>/</span> Python <span>/</span> <a href="https://github.com/MeridianAlgo/Learn-Quant/tree/main/Portfolio%20Management%20-%20CPPI">source</a></p>


Constant proportion portfolio insurance keeps a portfolio above a floor without
buying a single option. You hold a multiple of your cushion in the risky asset
and the rest in cash, then repeat every period. It sits behind many capital
protected products, and it has a well known way of failing.

## The pieces

* `cppi(risky_returns, ...)` runs the strategy and returns the wealth path,
  the floor path and the risky weight held each period.
* `breach_return(multiplier, safe_rate)` is the one period fall that breaks
  the floor.
* `max_drawdown(wealth)` compares the path with buy and hold.

## The rule

```
cushion  = max(wealth - floor, 0)
risky    = min(multiplier * cushion, max_leverage * wealth)
safe     = wealth - risky
```

With wealth 100, a floor of 80 and a multiplier of 3, the cushion is 20 and 60
goes into the risky asset. After a 10% fall wealth is 94, the cushion is 14 and
the target drops to 42. The strategy sells into weakness and buys into
strength.

## Gap risk

The floor is safe only if you can rebalance before the cushion runs out. With
no leverage cap in the way, one period takes the cushion from `C` to:

```
C * (1 + r + m * (R - r))
```

which is negative when `R < r - (1 + r) / m`. At a multiplier of 4 and a zero
safe rate, a one day fall of more than 25% ends below the floor. Issuers who
guarantee the floor are short exactly that gap.

## Example

```python
from cppi import cppi

result = cppi([-0.10, -0.05, 0.08], floor=0.8, multiplier=3.0)
print(result["wealth"])
print(result["risky_weight"])
```

## Things to watch

* Cash lock. Once the cushion is gone the strategy holds only cash and takes no
  part in the recovery.
* Choppy markets cost money. Selling after falls and buying after rises loses
  to buy and hold when prices go up and down without a trend.
* A higher multiplier gives more upside and less room for a gap.
* The code ignores trading costs. Real products rebalance only when the weight
  drifts outside a band.

## Where to go next

* For weighting by risk instead of by floor see
  [`Portfolio Management - Risk Parity`](Portfolio Management - Risk Parity.md).
* For drawdown statistics see
  [`Risk Metrics - Drawdown Analysis`](Risk Metrics - Drawdown Analysis.md).
* For tail losses of the size that cause a breach see
  [`Quantitative Methods - Extreme Value Theory`](Quantitative Methods - Extreme Value Theory.md).

---

## Running it

```bash
cd "Portfolio Management - CPPI"
python "cppi.py"
```

## More in Portfolio Management

- [Monte Carlo Portfolio Simulator](Monte Carlo Portfolio Simulator.md): This utility helps you forecast possible futures for a portfolio using random simulations—a key idea in finance, risk management, and statistics!
- [Portfolio Analytics - JavaScript](Portfolio Analytics - JavaScript.md): A portfolio is not the sum of its holdings, and the whole of portfolio theory follows from that one fact.
- [Portfolio Management](Portfolio Management.md): This folder contains utilities for portfolio management, risk analysis, and investment optimization.
- [Portfolio Management - Black Litterman](Portfolio Management - Black Litterman.md): The Black-Litterman (1990) model addresses the instability of mean-variance optimization by blending market equilibrium returns with investor views using Bayesian updating.
- [Portfolio Management - Hierarchical Risk Parity](Portfolio Management - Hierarchical Risk Parity.md): Markowitz optimisation needs the inverse of the covariance matrix, and the inverse of a noisy matrix is mostly noise.
- [Portfolio Management - Risk Parity](Portfolio Management - Risk Parity.md): Risk parity builds a portfolio where every asset contributes the same amount of risk to the total — not the same amount of capital.

[Every module on one page](modules.md) or [suggested reading orders](learning-paths.md).
