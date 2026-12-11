# Learn-Quant: Quantitative Finance & Python (v2.17.0)

[![Lint](https://github.com/MeridianAlgo/Learn-Quant/actions/workflows/lint.yml/badge.svg)](https://github.com/MeridianAlgo/Learn-Quant/actions/workflows/lint.yml)
[![Auto Format](https://github.com/MeridianAlgo/Learn-Quant/actions/workflows/autoformat.yml/badge.svg)](https://github.com/MeridianAlgo/Learn-Quant/actions/workflows/autoformat.yml)
[![Tests](https://github.com/MeridianAlgo/Learn-Quant/actions/workflows/tests.yml/badge.svg)](https://github.com/MeridianAlgo/Learn-Quant/actions/workflows/tests.yml)
[![CodeQL](https://github.com/MeridianAlgo/Learn-Quant/actions/workflows/codeql.yml/badge.svg)](https://github.com/MeridianAlgo/Learn-Quant/actions/workflows/codeql.yml)
[![Docs](https://github.com/MeridianAlgo/Learn-Quant/actions/workflows/pages.yml/badge.svg)](https://meridianalgo.github.io/Learn-Quant/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Modules](https://img.shields.io/badge/modules-142-0f6b4c.svg)](https://meridianalgo.github.io/Learn-Quant/modules/)
[![Tests](https://img.shields.io/badge/tests-904%20passing-0f6b4c.svg)](z_tests/)
[![Discussions](https://img.shields.io/github/discussions/MeridianAlgo/Learn-Quant?color=0f6b4c)](https://github.com/MeridianAlgo/Learn-Quant/discussions)

**Welcome to Learn-Quant**, your all-in-one, open-source toolkit for mastering algorithmic trading, quantitative finance theory, and professional Python engineering. Every folder is a fully self-contained lesson: run it, read it, extend it.

### Read the docs at **[meridianalgo.github.io/Learn-Quant](https://meridianalgo.github.io/Learn-Quant/)**

The documentation site is the best way to explore Learn-Quant, searchable, with
curated [learning paths](https://meridianalgo.github.io/Learn-Quant/learning-paths/),
a [glossary](https://meridianalgo.github.io/Learn-Quant/glossary/), per-module
difficulty badges and copy-paste run commands.

---

## What is New in v2.17.0

Four new lessons covering rates, volatility trading, feature preparation and neural networks, plus the full set of GitHub community and security tooling.

* **Finance, Interest Rate Swaps** bootstraps a discount curve from par swap quotes, prices payer and receiver swaps off it, and measures DV01 by bumping the quotes and rebuilding the curve.
* **Finance, Variance Swaps** replicates the fair variance strike from a strip of out of the money options with the same discrete formula behind the VIX, and shows how skew, convexity and mark to market work.
* **Quantitative Methods, Fractional Differentiation** differences a price series by a fraction, scans `d` against a hand written ADF test, and finds the smallest `d` that is stationary while keeping most of the memory.
* **Machine Learning, Neural Network** builds a multilayer perceptron with NumPy alone, with backpropagation, momentum, L2, and a finite difference gradient check, and solves a regime problem logistic regression cannot.
* **Repository tooling** adds a test workflow (Python 3.10 to 3.13 plus the JavaScript suites), CodeQL code scanning, Dependabot, issue and pull request templates, discussion templates, and contributing, security, code of conduct, citation and changelog files.
* **README directory** now lists every one of the 142 modules. Eighteen older lessons were missing from the tables.
* **Dependency fix**: `statsmodels` and `yfinance` are now in `requirements.txt`, so a clean install runs every Python test.
* **Test suite grows** with 65 new unit tests, bringing it to **904 passing**, up from 839.

### Previous Releases
| Version | Highlights |
|---|---|
| v2.16.0 | Hierarchical Risk Parity, Kernel Density Estimation, Liquidity Measures, Optimal Execution, docs redesign, suite to 839 tests |
| v2.15.0 | Fourier Analysis, Support Vector Machine, JavaScript Risk Metrics and Portfolio Analytics, suite to 763 tests |
| v2.14.0 | Jensen's Alpha, K Nearest Neighbors, Entropy, suite to 702 tests |
| v2.13.0 | Treynor Ratio, Interpolation, Naive Bayes, suite to 645 tests |
| v2.12.0 | Omega Ratio, Cross Validation, Monte Carlo Integration, suite to 612 tests |
| v2.11.0 | Hypothesis Testing, Gradient Descent, Calmar Ratio, suite to 578 tests |
| v2.10.0 | Imports and Modules, Essential Libraries lessons, suite to 551 tests |
| v2.9.0 | Binomial Tree pricing, Markov Chains, Logistic Regression, plus a cp1252 tutorial fix, suite to 533 tests |
| v2.8.0 | Dates and Times, Numerical Methods, Bayesian Inference, K-Means Clustering, suite to 505 tests |
| v2.7.0 | Backtesting Engine, Extreme Value Theory, Implied Vol Surface, Feature Engineering; docs site overhaul; suite repaired to 459 tests |
| v2.6.0 | Risk Parity, PCA, Bootstrap, Information Ratio modules |
| v2.5.0 | Full README coverage for all v2.4.0 modules; auto-format workflow; docs builder overhaul |
| v2.4.0 | NumPy, Pandas, Comprehensions tutorials; Black-Scholes JS, Monte Carlo JS |
| v2.3.0 | GARCH, Cointegration, Performance Attribution, Stress Testing, Trend Following |
| v2.2.0 | 13 quant finance modules: Kelly, FX, Exotic Options, Black-Litterman, Regime Detection |
| v2.1.0 | Four interactive quiz-based tutorials (statistics, options, risk, portfolio) |
| v2.0.0 | Performance Analysis utils: Hurst, Omega, Tail, Gain-Pain |

---

## Overview

Learn-Quant is a curated collection of **142 self-contained modules** designed to bridge the gap between academic theory and production-grade code. Whether you are a student, a software engineer moving into finance, or a trader learning to code, this repository gives you the building blocks to go from Python fundamentals all the way to HFT execution systems and ML-driven strategies.

### Key Learning Outcomes
- **Master Quant Strategies**: Pairs Trading, Momentum, Mean Reversion, Market Making, Statistical Arbitrage
- **Engineer Robust Systems**: AsyncIO, Context Managers, Decorators, Multiprocessing, Error Handling
- **Deep Dive into Math**: Kalman Filters, Stochastic Processes, GARCH, Cointegration, Copulas, Factor Models
- **Build Core Tools**: Option Pricers, Risk Engines, Portfolio Optimizers, Backtesting Simulators
- **CS Algorithms**: Sorting, Graph Theory, Dynamic Programming, Backtracking applied to market data
- **Modern ML**: Random Forests, Time-Series ML, Reinforcement Learning, Sentiment Analysis

---

## Complete Module Directory

### Level 1, Python Fundamentals
*Essential coding skills for financial analysis. Start here if you are new to Python.*

| Module | What you will learn |
|---|---|
| `Python Basics - Numbers` | Floating point precision, decimal module for currency math, compound interest |
| `Python Basics - Strings` | Ticker manipulation, string formatting, news headline parsing |
| `Python Basics - Control Flow` | Trading logic, conditional rules, loop patterns for time-series |
| `Python Basics - Functions` | Building reusable quant libraries, closures, type hints |
| `Python Basics - NumPy` | Arrays, vectorised returns, broadcasting, covariance, portfolio variance |
| `Python Basics - Pandas` | DataFrames, resampling, rolling windows, groupby, SMA crossover backtest |
| `Python Basics - Comprehensions` | List/dict/set comprehensions, generators, map/filter/reduce, accumulate |
| `Python Basics - Dates and Times` | Trading-day counting, T+N settlement, ACT/365, ACT/360 and 30/360 day-count conventions |
| `Python Basics - Imports and Modules` | `import` forms, safe optional imports, where a module was loaded from, `sys.path` and the standard library vs third party split |
| `Python Basics - Essential Libraries` | A guided tour of NumPy, pandas, SciPy, matplotlib and friends, with availability checks and a short demo of each |

---

### Level 2, Data Structures & Algorithms
*Optimising performance and implementing classical CS techniques on market data.*

**Data Structures**

| Module | What you will learn |
|---|---|
| `Data Structures - Arrays` | NumPy array ops, time-series slicing, OHLCV matrix manipulation |
| `Data Structures - Lists` | Dynamic portfolio lists, deque for order books, tick-by-tick storage |
| `Data Structures - Dictionaries` | Hash maps for symbol lookups, order routing tables, config stores |
| `Data Structures - Tuples and Sets` | Immutable records, set operations for universe filtering |

**Algorithms**

| Module | What you will learn |
|---|---|
| `Algorithms - Sorting` | Quicksort, Mergesort, Timsort benchmarks on market data |
| `Algorithms - Searching` | Binary search on sorted time-series, interpolation search |
| `Algorithms - Tree` | BST, heap-based priority queues for order books |
| `Algorithms - Graph` | Arbitrage detection via shortest paths (Bellman-Ford) |
| `Algorithms - Dynamic Programming` | Optimal execution paths, knapsack-style position sizing |
| `Algorithms - Backtracking` | Constraint-based portfolio construction, combinatorial search |
| `Algorithms - String` | Pattern matching on tick data, FIX message parsing helpers |
| `Algorithms - Machine Learning` | Classical ML algorithms from scratch: k-NN, decision trees, gradient descent |

---

### Level 3, Advanced Python Engineering
*Writing professional, production-ready financial systems.*

| Module | What you will learn |
|---|---|
| `Advanced Python - OOP` | Scalable Trading Engines and Portfolio Managers using classes and inheritance |
| `Advanced Python - AsyncIO` | High-throughput async data pipelines, concurrent order submission |
| `Advanced Python - Context Managers` | Database locks, atomic transactions, resource cleanup in trading systems |
| `Advanced Python - Decorators and Generators` | Custom logging wrappers, timing decorators, lazy price-stream generators |
| `Advanced Python - Error Handling` | Robust systems that never crash mid-trade: retry logic, circuit breakers |
| `Advanced Python - Multiprocessing` | Parallel Monte Carlo, parallel backtests, parameter sweeps across all CPU cores |

---

### Level 4, Quantitative Methods
*The mathematics underpinning modern finance.*

| Module | What you will learn |
|---|---|
| `Quantitative Methods - Statistics` | Hypothesis testing, stationarity tests, cointegration, Z-scores, fat tails, includes interactive quiz |
| `Quantitative Methods - Regression Analysis` | OLS, GLS, factor regressions, residual diagnostics |
| `Quantitative Methods - Linear Algebra` | Matrix decompositions for portfolio optimisation, PCA, eigenvalues |
| `Quantitative Methods - Factor Models` | Fama-French 3-factor, factor regression, alpha decomposition, performance attribution |
| `Quantitative Methods - Time Series` | ARIMA, ACF/PACF, stationarity, forecasting |
| `Quantitative Methods - Stochastic Processes` | GBM, Ornstein-Uhlenbeck, Brownian Bridge, Heston model |
| `Quantitative Methods - GARCH` | EWMA, GARCH(1,1) MLE fitting, multi-step volatility forecasting |
| `Quantitative Methods - Cointegration` | ADF unit-root, Engle-Granger two-step, OU half-life, rolling z-score for pairs |
| `Quantitative Methods - Kalman Filter` | Dynamic hedge ratios, noise filtering, state-space models |
| `Quantitative Methods - Optimization` | Convex optimisation, quadratic programming, scipy.optimize for portfolio problems |
| `Quantitative Methods - Performance Analysis` | Hurst Exponent, Omega Ratio, Tail Ratio, Gain-Pain, active return metrics |
| `Quantitative Methods - Copulas` | Gaussian and t-copulas, tail dependence, joint return simulation |
| `Quantitative Methods - Interest Rate Models` | Vasicek, CIR, Hull-White short rate models |
| `Quantitative Methods - Regime Detection` | Hidden Markov Models, changepoint detection, bull/bear regime classification |
| `Quantitative Methods - TVM` | Time Value of Money: PV, FV, NPV, IRR, bond pricing foundations |
| `Quantitative Methods - Principal Component Analysis` | PCA from scratch, yield-curve level/slope/curvature, factor extraction, covariance de-noising |
| `Quantitative Methods - Bootstrap` | i.i.d., block, and stationary bootstrap; confidence intervals for Sharpe and other backtest metrics |
| `Quantitative Methods - Extreme Value Theory` | Peaks-Over-Threshold GPD fitting, EVT VaR/ES for the deep tail, Hill tail-index estimator |
| `Quantitative Methods - Numerical Methods` | Bisection, Newton-Raphson, secant root finders; central differences; trapezoid and Simpson integration |
| `Quantitative Methods - Bayesian Inference` | Beta-Binomial and Normal-Normal conjugate updating, credible intervals, shrinkage of noisy estimates |
| `Quantitative Methods - Kernel Density Estimation` | Gaussian and Epanechnikov KDE, Silverman and Scott bandwidths, smoothed CDF, KDE VaR, smoothed bootstrap |
| `Quantitative Methods - Hypothesis Testing` | One sample and Welch two sample t tests, z test, confidence intervals, p values for telling a real edge from noise |
| `Quantitative Methods - Markov Chains` | Transition matrices, n step probabilities, stationary distribution, simulated regime paths, expected return times |
| `Quantitative Methods - Monte Carlo Integration` | Plain and antithetic Monte Carlo integration, error shrinking as 1/sqrt(n), pricing a European call by simulation |
| `Quantitative Methods - Interpolation` | Linear interpolation and natural cubic splines written out by hand, applied to yield and vol curves |
| `Quantitative Methods - Entropy` | Shannon entropy, normalised entropy, KL divergence and mutual information on discretised returns |
| `Quantitative Methods - Fourier Analysis` | Discrete Fourier transform, periodogram, low pass filtering, reconstruction and autocorrelation via the FFT |
| `Quantitative Methods - Fractional Differentiation` | Fractional difference weights, fixed width window, hand written ADF test, minimum stationary `d` and memory retained |

---

### Level 5, Options, Derivatives & Finance
*Pricing, Greeks, valuation, and core financial instruments.*

**Options & Derivatives**

| Module | What you will learn |
|---|---|
| `Black-Scholes Option Pricing` | European call/put pricing, all five Greeks, implied vol, includes interactive tutorial |
| `Advanced Options Pricing` | Binomial trees, finite-difference methods, American options |
| `Options Pricing - JavaScript` | Full Black-Scholes in pure JS: price, Greeks, IV bisection solver |
| `Options Pricing - Binomial Tree` | Cox-Ross-Rubinstein trees for European and American options, convergence to Black-Scholes, implied vol |
| `Finance - Greeks Calculator` | Delta, Gamma, Theta, Vega, Rho across a full options chain |
| `Finance - Exotic Options` | Barriers, Asian, Lookback, Digital, analytical and Monte Carlo pricing |
| `Finance - Implied Volatility Surface` | Black-Scholes IV inversion (Newton + bisection), bilinear vol surface, skew and term structure |
| `Finance - Options Strategies` | Spreads, straddles, strangles, condors, payoff diagrams and breakeven analysis |
| `Finance - Variance Swaps` | Realised variance, vega and variance notional, option strip replication of the fair strike, skew, vol swap convexity, mark to market |
| `Options Chain Simulator` | Synthetic options chain generation with vol surface interpolation |
| `Technical Indicators` | SMA, EMA, RSI (Wilder), MACD, Bollinger Bands, ATR, Python and JavaScript |
| `Monte Carlo Simulation - JavaScript` | GBM paths, correlated multi-asset portfolio MC, antithetic variates, VaR/CVaR |

**Fixed Income & Valuation**

| Module | What you will learn |
|---|---|
| `Bond Price and Yield` | Yield-to-maturity, duration, convexity, zero-coupon and coupon bonds |
| `Finance - Duration Convexity` | Modified/effective duration, convexity adjustment, immunisation |
| `Finance - Yield Curve` | Nelson-Siegel fitting, forward rate extraction, curve shape classification |
| `Finance - Interest Rate Swaps` | Par curve interpolation, discount factor bootstrapping, zero and forward rates, par swap rate, swap PV, DV01, cash flow tables |
| `Discounted Cash Flow (DCF)` | DCF valuation, terminal value, sensitivity analysis |
| `CAPM` | Capital Asset Pricing Model, beta estimation, security market line |
| `Finance - Beta Calculator` | Rolling beta, market beta vs. sector beta |
| `Finance - Correlation Analysis` | Pearson and Spearman correlation, rolling correlation, correlation heatmaps |
| `Finance - Covariance Estimation` | Sample, shrinkage (Ledoit-Wolf), and robust covariance estimators |
| `Finance - Credit Risk` | PD/LGD/EAD framework, Merton model, credit spreads |
| `Finance - Volatility Calculator` | Parkinson, Garman-Klass, EWMA volatility estimators |
| `Finance - Kelly Criterion` | Full Kelly, fractional Kelly, continuous Kelly for multi-asset portfolios |
| `Finance - Position Sizing` | Fixed fractional, volatility targeting, risk of ruin analysis |
| `Finance - Transaction Cost Analysis` | Implementation shortfall, VWAP slippage, market impact models |
| `Finance - FX Tools` | Spot/forward rates, PPP, interest rate parity, triangular arbitrage |
| `Finance - Expected Shortfall` | ES (CVaR) calculation, parametric and historical methods |
| `Dividend Tracker` | Dividend yield, growth rate modelling, dividend discount model |

---

### Level 6, Risk, Portfolio & Strategies
*Applied quantitative finance: measure risk, build portfolios, run strategies.*

**Risk & Performance**

| Module | What you will learn |
|---|---|
| `Risk Metrics` | VaR, CVaR, Drawdown, Sortino Ratio, includes interactive tutorial with quizzes |
| `Risk Metrics - Drawdown Analysis` | Max drawdown, drawdown duration, Calmar ratio, underwater equity curves |
| `Risk Metrics - Stress Testing` | 2008 GFC, 2020 COVID, 1987 crash, dotcom, 2022 scenarios; sensitivity analysis |
| `Value at Risk (VaR)` | Parametric, historical, and Monte Carlo VaR; backtesting and Kupiec test |
| `Sharpe and Sortino Ratio` | Risk-adjusted return metrics, annualisation, rolling Sharpe |
| `Finance - Calmar Ratio` | Compound annual growth over maximum drawdown, MAR ratio, drawdown adjusted scoring of a track record |
| `Finance - Performance Attribution` | Brinson-Hood-Beebower allocation/selection/interaction decomposition |
| `Finance - Information Ratio` | Active return, tracking error, Information Ratio, CAPM-based appraisal ratio |
| `Finance - Treynor Ratio` | Excess return per unit of beta, annualised Treynor, when it beats Sharpe for a sleeve inside a larger book |
| `Finance - Jensens Alpha` | CAPM expected return, Jensen's alpha, annualised alpha and its t statistic |
| `Finance - Omega Ratio` | Probability weighted gains over losses above a threshold, the Omega curve, converting annual thresholds to periodic |
| `Risk Metrics - JavaScript` | Volatility, max drawdown, Sharpe, Sortino, Calmar, historical VaR and CVaR in dependency free JavaScript |
| `Finance - Expected Shortfall` | ES/CVaR: parametric, historical, and Monte Carlo approaches |

**Portfolio Management**

| Module | What you will learn |
|---|---|
| `Portfolio Optimizer` | Efficient Frontier, max-Sharpe, min-variance, Markowitz, includes interactive tutorial |
| `Portfolio Tracker` | Position tracking, P&L attribution, multi-asset portfolio dashboard |
| `Portfolio Management` | Portfolio construction, rebalancing rules, turnover constraints |
| `Portfolio Management - Black Litterman` | Black-Litterman model, investor views, posterior allocation |
| `Portfolio Management - Risk Parity` | Inverse-volatility, Equal Risk Contribution (ERC), and custom risk-budget portfolios |
| `Portfolio Management - Hierarchical Risk Parity` | Correlation distance, single linkage clustering, quasi diagonalisation, recursive bisection |
| `Portfolio Analytics - JavaScript` | Covariance and correlation matrices, minimum variance and tangency weights, risk contributions, diversification ratio in JavaScript |
| `Monte Carlo Portfolio Simulator` | Multi-path portfolio simulation, probability-of-ruin, wealth distribution |

**Strategies**

| Module | What you will learn |
|---|---|
| `Strategies - Pairs Trading` | Cointegration-based stat arb, spread z-score entry/exit, hedge ratio |
| `Strategies - Momentum Trading` | Cross-sectional and time-series momentum, signal generation, backtest |
| `Strategies - Mean Reversion` | Bollinger Band + RSI signals, Ornstein-Uhlenbeck process, reversion-to-mean |
| `Strategies - Trend Following` | Donchian channel, MA crossover, ATR-based volatility position sizing |
| `Strategies - Market Making` | Bid/ask spread optimisation, inventory management, Avellaneda-Stoikov |
| `Strategies - Statistical Arbitrage` | Factor-neutral stat arb, residual momentum, cross-sectional z-score |
| `Strategies - Backtesting Engine` | Look-ahead-free, cost-aware vectorised backtester; CAGR, Sharpe, Sortino, drawdown, Calmar, turnover |
| `Strategies - Optimal Execution` | Almgren-Chriss trajectories, urgency and half life, expected cost and variance, efficient frontier |
| `Order Execution Simulator` | VWAP, TWAP, POV execution algorithms; market impact simulation |

---

### Level 7, AI, ML & Market Microstructure
*Modern data-driven approaches and low-latency market structure.*

**Machine Learning & AI**

| Module | What you will learn |
|---|---|
| `Machine Learning - Feature Engineering` | Stationary feature matrix, RSI/momentum/volatility, triple-barrier labels, leak-free purged split |
| `Machine Learning - K-Means Clustering` | k-means++ from scratch, inertia/elbow and silhouette to choose k, asset clustering |
| `Machine Learning - Gradient Descent` | Batch and stochastic gradient descent fitting a linear model on NumPy, learning rate and feature scaling intuition |
| `Machine Learning - Logistic Regression` | Sigmoid, log loss, gradient fitting, probability outputs and decision thresholds for up or down calls |
| `Machine Learning - Neural Network` | Multilayer perceptron from scratch: backpropagation, momentum, L2, He and Xavier initialisation, gradient checking |
| `Machine Learning - K Nearest Neighbors` | Distance based classification, feature scaling, choosing k, the curse of dimensionality |
| `Machine Learning - Naive Bayes` | Gaussian Naive Bayes from scratch, log posteriors, class probabilities |
| `Machine Learning - Support Vector Machine` | Linear SVM trained on the hinge loss, margins, regularisation strength |
| `Machine Learning - Cross Validation` | Train/test split, k fold, walk forward splits, why shuffled CV leaks on time series |
| `Machine Learning - Random Forest` | Random forests for return prediction, feature importance, walk-forward CV |
| `Machine Learning Time Series` | LSTM, gradient boosting on financial time-series, train/test discipline |
| `Reinforcement Learning Q Learning` | Q-learning trading agent, reward engineering, policy evaluation |
| `AI Development` | Integrating LLMs and ML models into trading pipelines |
| `Sentiment Analysis on News` | NLP for fundamental analysis, FinBERT, news-driven signals |

**Data & Connectivity**

| Module | What you will learn |
|---|---|
| `Market Data` | Historical and real-time data ingestion, cleaning, normalisation |
| `Historical Data` | JavaScript module for fetching and processing historical price data |
| `News Fetching` | JavaScript module for scraping and structuring financial news |
| `Websocket Connection` | Real-time market data streaming, reconnection logic |
| `Learning Platform` | Interactive CLI learning platform with progress tracking |

**Market Microstructure & HFT**

| Module | What you will learn |
|---|---|
| `Market Microstructure` | Order book implementation, spread analysis, market impact models |
| `Market Microstructure - Liquidity Measures` | Roll and Corwin-Schultz spreads, Amihud illiquidity, Kyle's lambda, effective and realised spreads |
| `High Frequency Trading` | Latency optimisation, co-location considerations, HFT execution strategies |

**Utilities & Tools**

| Module | What you will learn |
|---|---|
| `Core Utilities` | Shared helpers: date utils, config loaders, math primitives |
| `Data Processing` | Cleaning, normalising, resampling raw market data at scale |
| `Logging` | Structured logging for trading systems in Python and JavaScript |
| `System Utilities` | Process management, environment introspection, cross-platform helpers |
| `Currency Converter` | Real-time and historical FX conversion utilities |
| `Economic Calendar` | Macro event calendar parsing and impact classification |
| `Finance - Transaction Cost Analysis` | TCA pipeline: slippage measurement, benchmark comparison |

---

## Usage

### Installation
```bash
git clone https://github.com/MeridianAlgo/Learn-Quant
cd Learn-Quant
pip install -r requirements.txt
```

### Running a Module
Navigate to any directory and run the script directly. All modules are self-contained.

```bash
# Python Basics
cd "Python Basics - NumPy"
python numpy_tutorial.py

# Quantitative methods
cd "Quantitative Methods - GARCH"
python garch_model.py

# Options pricing
cd "Black-Scholes Option Pricing"
python black_scholes.py

# Strategies
cd "Strategies - Pairs Trading"
python pairs_trading.py

# Portfolio construction
cd "Portfolio Management - Risk Parity"
python risk_parity.py

# Bootstrap confidence intervals
cd "Quantitative Methods - Bootstrap"
python bootstrap.py

# Backtest a strategy
cd "Strategies - Backtesting Engine"
python backtest_engine.py

# Cluster assets with k-means (new in v2.8.0)
cd "Machine Learning - K-Means Clustering"
python kmeans_clustering.py

# JavaScript modules (requires Node.js)
cd "Options Pricing - JavaScript"
node blackScholes.js

cd "Monte Carlo Simulation - JavaScript"
node monteCarlo.js

# JavaScript risk and portfolio maths
cd "Risk Metrics - JavaScript"
node riskMetrics.js

cd "Portfolio Analytics - JavaScript"
node portfolioAnalytics.js

# Portfolio and execution (v2.16.0)
cd "Portfolio Management - Hierarchical Risk Parity"
python hrp.py

cd "Strategies - Optimal Execution"
python optimal_execution.py

# New in v2.17.0
cd "Finance - Interest Rate Swaps"
python swaps.py

cd "Finance - Variance Swaps"
python variance_swaps.py

cd "Quantitative Methods - Fractional Differentiation"
python fracdiff.py

cd "Machine Learning - Neural Network"
python neural_network.py
```

### Running the Tests
```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest z_tests -q                                  # Python suite
for f in z_tests/*_js.js; do node "$f"; done       # JavaScript suites
```

### Recommended Learning Path
```
Level 1 then Level 2 then Level 3 then Level 4 then Level 5 then Level 6 then Level 7
```

```mermaid
flowchart LR
    L1[Python<br/>Fundamentals] --> L2[Data Structures<br/>& Algorithms]
    L2 --> L3[Advanced<br/>Python]
    L3 --> L4[Quantitative<br/>Methods]
    L4 --> L5[Options &<br/>Finance]
    L5 --> L6[Risk, Portfolio<br/>& Strategies]
    L6 --> L7[AI/ML &<br/>Microstructure]
```

Each level builds on the last. Complete the interactive tutorials (files ending in `_tutorial.py`) inside each module for quizzes and worked examples.

Prefer a goal-driven route? The docs site has curated **[learning paths](https://meridianalgo.github.io/Learn-Quant/learning-paths/)** for options traders, quant researchers, ML engineers and portfolio managers.

---

## Repository Stats

| Category | Count |
|---|---|
| Total modules | 142 |
| Python lesson files | 154 |
| JavaScript modules | 9 |
| Modules with interactive tutorials | 4 |
| Test files | 100 |
| Tests passing | 904 |

---

## Community

* **Questions, ideas and show and tell** go in [Discussions](https://github.com/MeridianAlgo/Learn-Quant/discussions).
* **Found a bug or a wrong formula?** Open an [issue](https://github.com/MeridianAlgo/Learn-Quant/issues/new/choose).
* **Want a lesson that is not here?** Use the lesson request template, or vote on an existing one.
* **Security problem?** Please report it privately, see [SECURITY.md](SECURITY.md).

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for the lesson layout, the checks to run before a pull request, and the house style. Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Citing

If Learn-Quant helped your research or course, GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff).

---

### License
This project is open-sourced under the [MIT License](LICENSE). It is teaching material, not investment advice. See the [CHANGELOG](CHANGELOG.md) for release history.

---

**Learn-Quant v2.17.0**
*Quantitative Finance | Algorithmic Trading | Python Mastery*
**Maintained by MeridianAlgo**
