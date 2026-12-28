# Quantitative Methods, Deflated Sharpe Ratio

<p class="lq-meta">Advanced <span>/</span> Quantitative Methods <span>/</span> Python <span>/</span> <a href="https://github.com/MeridianAlgo/Learn-Quant/tree/main/Quantitative%20Methods%20-%20Deflated%20Sharpe%20Ratio">source</a></p>


Test enough strategies on the same history and one of them will look brilliant
by luck alone. The deflated Sharpe ratio, from Bailey and Lopez de Prado,
measures how convincing a backtest still is once you account for how many
things you tried, how long the track record is, and how ugly the return
distribution looks.

## The pieces

* `return_moments(returns)` gives the per period Sharpe ratio, skew, kurtosis
  and number of observations.
* `probabilistic_sharpe_ratio(...)` is the probability that the true Sharpe is
  above a benchmark (PSR).
* `expected_max_sharpe(n_trials, sharpe_variance)` is the Sharpe the luckiest
  of `N` skill-less strategies should reach.
* `deflated_sharpe_ratio(returns, trial_sharpes)` is the PSR with that luck
  hurdle as the benchmark (DSR).
* `min_track_record_length(...)` is how much data a Sharpe needs before it
  means anything.

## Probabilistic Sharpe ratio

A Sharpe ratio is an estimate, so it has a standard error:

```
PSR(SR*) = Phi( (SR - SR*) * sqrt(n - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2) )
```

`g3` is skew and `g4` is kurtosis (3 for a normal). Negative skew and fat
tails widen the error, so a strategy that collects small premiums and
occasionally blows up gets less credit than its Sharpe suggests.

All Sharpe ratios are **per period**. Divide an annual figure by `sqrt(252)`
before using it with daily data.

## The luck hurdle

With `N` independent strategies that have no edge, the best Sharpe you expect
to see is about:

```
SR0 = sqrt(V) * ( (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N * e)) )
```

where `V` is the variance of the Sharpe ratios across the trials and `gamma`
is the Euler-Mascheroni constant. The deflated Sharpe ratio is `PSR(SR0)`.

The demo makes the point. It builds 200 strategies of pure noise, picks the
best, and shows a PSR against zero that looks convincing next to a deflated
figure that does not.

## Example

```python
import numpy as np
from deflated_sharpe import deflated_sharpe_ratio

rng = np.random.default_rng(7)
trials = rng.normal(0.0, 0.01, size=(200, 504))
sharpes = trials.mean(axis=1) / trials.std(axis=1, ddof=1)
print(deflated_sharpe_ratio(trials[np.argmax(sharpes)], sharpes))
```

## Things to watch

* Count every trial, including the parameter sweeps and ideas you threw away.
  Undercounting `N` is the easiest way to fool yourself.
* The formula assumes independent trials. Fifty variations of one moving
  average rule are closer to a handful of trials than to fifty.
* A DSR of 95% is evidence against luck, not proof of future returns. It says
  nothing about costs, capacity or look-ahead bias.

## Where to go next

* For a p value on a single strategy see
  [`Quantitative Methods - Hypothesis Testing`](Quantitative Methods - Hypothesis Testing.md).
* For confidence intervals without the formula see
  [`Quantitative Methods - Bootstrap`](Quantitative Methods - Bootstrap.md).
* For splits that do not leak see
  [`Machine Learning - Cross Validation`](Machine Learning - Cross Validation.md).

---

## Running it

```bash
cd "Quantitative Methods - Deflated Sharpe Ratio"
python "deflated_sharpe.py"
```

## More in Quantitative Methods

- [Quantitative Methods - Bayesian Inference](Quantitative Methods - Bayesian Inference.md): A strategy wins 7 of its first 10 trades.
- [Quantitative Methods - Bootstrap](Quantitative Methods - Bootstrap.md): The bootstrap estimates the sampling distribution of any statistic by resampling the observed data with replacement — no normality assumption required.
- [Quantitative Methods - Cointegration](Quantitative Methods - Cointegration.md): Cointegration: two non-stationary series whose linear combination is stationary.
- [Quantitative Methods - Copulas](Quantitative Methods - Copulas.md): This module demonstrates the concept of Copulas, specifically the Gaussian Copula, used in quantitative finance to model the dependency structure between multivariate random variables.
- [Quantitative Methods - Entropy](Quantitative Methods - Entropy.md): Entropy measures how surprised you should expect to be.
- [Quantitative Methods - Extreme Value Theory](Quantitative Methods - Extreme Value Theory.md): Most risk models assume returns are normally distributed.

[Every module on one page](modules.md) or [suggested reading orders](learning-paths.md).
