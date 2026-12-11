---
hide:
  - navigation
  - toc
---

# Learn-Quant

<p class="lq-lede">142 small, runnable lessons on quantitative finance and the
Python it is written in. Each folder covers one idea. The README explains it,
the code implements it without leaning on a library to do the hard part, and
a test checks the code does what the README says.</p>

<p class="lq-meta">154 Python files <span>/</span> 9 JavaScript files <span>/</span> MIT licence <span>/</span> <a href="https://github.com/MeridianAlgo/Learn-Quant">GitHub</a></p>

## Where to start

- **New to Python.** Begin with [Python Basics - Numbers](Python Basics - Numbers.md)
  and work down the Python Fundamentals tab.
- **Comfortable with Python, new to finance.** Read
  [Quantitative Methods - Statistics](Quantitative Methods - Statistics.md), then
  [Black-Scholes Option Pricing](Black-Scholes Option Pricing.md).
- **Looking for one topic.** Press <kbd>/</kbd> to search, or scan the
  [module index](modules.md).

There are also [reading orders](learning-paths.md) for a few common goals.

## Tracks

| Track | Lessons | Covers |
|---|---:|---|
| [Python Fundamentals](Python Basics - Comprehensions.md) | 10 | Numbers, strings, functions, NumPy and pandas, using market data as the running example. |
| [Data Structures](Data Structures - Arrays.md) | 4 | Arrays, lists, dicts and sets, and when each one is the right container. |
| [Algorithms](Algorithms - Backtracking.md) | 8 | Sorting, searching, graphs and dynamic programming applied to prices and orders. |
| [Advanced Python](Advanced Python - AsyncIO.md) | 6 | Async, OOP, multiprocessing and error handling for code that has to keep running. |
| [Quantitative Methods](Quantitative Methods - Bayesian Inference.md) | 28 | Statistics, time series, stochastic processes and numerical methods, built from scratch. |
| [Options, Derivatives & Finance](Advanced Options Pricing.md) | 29 | Option pricing and Greeks, bonds and yield curves, valuation and sizing. |
| [Risk & Performance](Finance - Calmar Ratio.md) | 12 | VaR, drawdowns and the ratios used to judge whether a track record is any good. |
| [Portfolio Management](Monte Carlo Portfolio Simulator.md) | 8 | Mean variance, risk parity, Black Litterman and other ways to size a book. |
| [Strategies](Order Execution Simulator.md) | 9 | Signals, backtests and execution for the standard strategy families. |
| [AI & Machine Learning](AI Development.md) | 15 | Classifiers, clustering, trees and reinforcement learning, with the leakage traps spelled out. |
| [Market Microstructure](High Frequency Trading.md) | 3 | Order books, spreads, liquidity and the cost of actually trading. |
| [Utilities & Tools](Core Utilities.md) | 10 | Data feeds, logging, FX conversion, calendars and other plumbing. |

## Recently added

- [Finance - Interest Rate Swaps](Finance - Interest Rate Swaps.md): An interest rate swap trades a fixed coupon for a floating one on the same notional.
- [Finance - Variance Swaps](Finance - Variance Swaps.md): A variance swap pays the difference between the variance a stock realises over the life of the trade and a strike fixed on day one.
- [Quantitative Methods - Fractional Differentiation](Quantitative Methods - Fractional Differentiation.md): Prices are not stationary, so most models cannot use them as they are.
- [Machine Learning - Neural Network](Machine Learning - Neural Network.md): A neural network is a stack of linear maps with a non linear function between each pair.

## Running a lesson

```bash
git clone https://github.com/MeridianAlgo/Learn-Quant
cd Learn-Quant
pip install -r requirements.txt

cd "Quantitative Methods - GARCH"
python garch.py
```

The [getting started page](getting-started.md) covers virtual environments,
the JavaScript lessons and running the tests.
