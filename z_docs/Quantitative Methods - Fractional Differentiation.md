# Quantitative Methods, Fractional Differentiation

<p class="lq-meta">Advanced <span>/</span> Quantitative Methods <span>/</span> Python <span>/</span> <a href="https://github.com/MeridianAlgo/Learn-Quant/tree/main/Quantitative%20Methods%20-%20Fractional%20Differentiation">source</a></p>


Prices are not stationary, so most models cannot use them as they are. The
standard fix is to work with returns, and returns are stationary. But taking
a first difference also wipes out nearly all the memory in the series: a
return tells you nothing about where the price level has been. Fractional
differentiation asks for less. It differences by a fraction `d` between 0
and 1, just enough to pass a stationarity test, and keeps as much of the
memory as it can.

The idea comes from long memory time series work in the 1980s and was
brought to trading by Marcos Lopez de Prado in "Advances in Financial
Machine Learning". Everything here, including the Augmented Dickey Fuller
test, is written with NumPy only.

## The pieces

* `fracdiff_weights(d, threshold)` expands `(1 - B)^d` into weights on past
  values and cuts the series off once a weight gets small.
* `fracdiff(series, d, threshold)` applies those weights over a fixed width
  window.
* `adf_statistic(series, lags)` is the ADF t statistic with a constant.
* `memory_correlation(original, transformed)` measures how much of the level
  survives.
* `scan_d(series, d_values)` tabulates both for a grid of `d`.
* `min_stationary_d(series)` finds the smallest `d` that passes ADF at 5%.

## The weights

`B` is the backshift operator, `B x_t = x_{t-1}`. A first difference is
`(1 - B) x_t`. For a fractional power the binomial series never ends:

```
w_0 = 1
w_k = -w_{k-1} * (d - k + 1) / k
```

With `d = 1` the weights are `[1, -1]` and you get returns. With `d = 0.5`
they are `[1, -0.5, -0.125, -0.0625, ...]`, a long, slowly fading tail that
still gives weight to prices many days back. That tail is the memory.

## Fixed width window

The weights never reach zero, so they have to be cut somewhere. Cutting at a
fixed threshold and applying the same weights at every point (rather than
expanding the window as data accumulates) keeps the output's distribution
stable over time. The price is a warm up period: the first `len(w) - 1`
points are NaN.

## Finding d

The demo simulates a random walk in log prices and scans `d`:

```
     d      ADF    corr
  0.00    -1.77   1.000
  0.20    -3.18   0.923  stationary
  0.50   -11.95   0.544  stationary
  1.00   -31.94   0.038  stationary
```

At `d = 0.2` the series already passes ADF and still has a 0.92 correlation
with the original prices. Returns pass by a mile and keep almost nothing.
That gap is the case for fractional differentiation.

## Example

```python
from fracdiff import simulate_log_prices, min_stationary_d, fracdiff

logp = simulate_log_prices(2000)
d = min_stationary_d(logp)
feature = fracdiff(logp, d)
```

## Things to watch

* Run it on log prices, not prices, or the scale of the series drifts with
  the price level.
* Small `d` needs a long window. With a threshold of `1e-4`, `d = 0.1` uses
  about 500 past points, so short samples lose most of their length to warm
  up.
* The 5% ADF critical value here (-2.86) assumes a constant and no trend
  and a reasonably long sample. For short samples use the exact MacKinnon
  tables.
* Choose `d` on the training period only. Picking it on the full sample is
  a mild form of look ahead.

## Where to go next

* For the plain stationarity tests see
  [`Quantitative Methods - Cointegration`](Quantitative Methods - Cointegration.md)
  and [`Quantitative Methods - Time Series`](Quantitative Methods - Time Series.md).
* For turning the result into model inputs see
  [`Machine Learning - Feature Engineering`](Machine Learning - Feature Engineering.md).
* For another measure of long memory see the Hurst exponent in
  [`Quantitative Methods - Performance Analysis`](Quantitative Methods - Performance Analysis.md).

---

## Running it

```bash
cd "Quantitative Methods - Fractional Differentiation"
python "fracdiff.py"
```

## More in Quantitative Methods

- [Quantitative Methods - Bayesian Inference](Quantitative Methods - Bayesian Inference.md): A strategy wins 7 of its first 10 trades.
- [Quantitative Methods - Bootstrap](Quantitative Methods - Bootstrap.md): The bootstrap estimates the sampling distribution of any statistic by resampling the observed data with replacement — no normality assumption required.
- [Quantitative Methods - Cointegration](Quantitative Methods - Cointegration.md): Cointegration: two non-stationary series whose linear combination is stationary.
- [Quantitative Methods - Copulas](Quantitative Methods - Copulas.md): This module demonstrates the concept of Copulas, specifically the Gaussian Copula, used in quantitative finance to model the dependency structure between multivariate random variables.
- [Quantitative Methods - Deflated Sharpe Ratio](Quantitative Methods - Deflated Sharpe Ratio.md): Test enough strategies on the same history and one of them will look brilliant by luck alone.
- [Quantitative Methods - Entropy](Quantitative Methods - Entropy.md): Entropy measures how surprised you should expect to be.

[Every module on one page](modules.md) or [suggested reading orders](learning-paths.md).
