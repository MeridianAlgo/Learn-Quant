# Finance, Interest Rate Swaps

An interest rate swap trades a fixed coupon for a floating one on the same
notional. It is the most traded derivative in the world, and pricing one
needs nothing more than a discount curve. This lesson builds that curve from
market quotes, prices swaps off it, and measures how much a swap moves when
rates move one basis point.

The model is the single curve setup: the same curve projects the floating
rates and discounts the cash flows. Desks have used separate projection and
discount curves since 2008, but every multi curve method is built on top of
this one, so it is the right place to start.

## The pieces

* `payment_times(maturity, freq)` lists the coupon dates.
* `interpolate_par_curve(tenors, rates, freq)` fills in a par rate for every
  coupon date from the handful of tenors the market actually quotes.
* `bootstrap_discount_factors(par_rates, freq)` solves for the discount
  factor at each date, shortest maturity first.
* `zero_rates` and `forward_rates` read the same curve two other ways.
* `annuity(dfs, freq)` is the value of one unit of fixed rate paid on every
  date.
* `par_swap_rate(dfs, freq)` is the fixed rate that makes a new swap worth
  nothing.
* `swap_value(notional, fixed_rate, dfs, freq, payer)` prices a swap.
* `dv01(notional, fixed_rate, par_rates, freq, payer)` bumps the quotes up and
  down one basis point, rebuilds the curve and reprices.
* `cashflow_table(...)` lays out the projected floating and fixed coupons.

## Why the floating leg is easy

A floating rate bond that resets to the market rate every period is worth
par on each reset date. So a stream of floating coupons, without the final
notional, is worth par minus the discounted notional:

```
PV(floating leg) = N * (1 - DF_n)
PV(fixed leg)    = N * K * tau * (DF_1 + ... + DF_n) = N * K * annuity
```

A payer swap (pay fixed, receive floating) is worth the difference. Setting
it to zero gives the par swap rate:

```
S_n = (1 - DF_n) / annuity_n
```

## Bootstrapping

Rearrange that identity for `DF_n` and every term on the right is already
known from the shorter swaps:

```
DF_n = (1 - S_n * tau * (DF_1 + ... + DF_{n-1})) / (1 + S_n * tau)
```

Start at the shortest maturity and walk out. The curve that comes out
reprices every input swap exactly, which the tests check to twelve decimal
places.

## Risk: DV01

DV01 is the change in value for a one basis point rise in rates. For a swap
near par it is very close to `annuity * notional * 0.0001`, which is why the
annuity is also called the PV01. The function here bumps the par quotes and
rebuilds, because quotes are what a trader hedges with. A payer swap has
positive DV01, a receiver negative.

## Example

```python
from swaps import interpolate_par_curve, bootstrap_discount_factors, swap_value, dv01

grid, par = interpolate_par_curve([1, 2, 5, 10], [0.045, 0.042, 0.0395, 0.0405])
dfs = bootstrap_discount_factors(par)
print(swap_value(10_000_000, 0.035, dfs))   # payer struck below market, positive
print(dv01(10_000_000, 0.035, par))         # roughly $8,000 per basis point
```

## Things to watch

* Linear interpolation in par rates is simple but gives a jagged forward
  curve, which the demo shows. Production curves interpolate log discount
  factors or use monotone splines.
* Real swaps have day count conventions (30/360 on the fixed leg, ACT/360 on
  the floating leg in USD) and business day adjustments. Here every period
  is exactly `1 / freq` years.
* After LIBOR, USD swaps float on compounded SOFR. The pricing identity is
  the same, the projection curve is built from SOFR swaps instead.
* A swap that started in the past has a floating coupon that has already
  fixed. That coupon is known and has to be valued separately.

## Where to go next

* For the bond side of the same maths see
  [`Bond Price and Yield`](../Bond%20Price%20and%20Yield/) and
  [`Finance - Duration Convexity`](../Finance%20-%20Duration%20Convexity/).
* For fitting a smooth curve instead of bootstrapping see
  [`Finance - Yield Curve`](../Finance%20-%20Yield%20Curve/).
* For models of how the short rate moves see
  [`Quantitative Methods - Interest Rate Models`](../Quantitative%20Methods%20-%20Interest%20Rate%20Models/).
