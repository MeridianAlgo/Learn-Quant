# Changelog

All notable changes to Learn-Quant are listed here. The project follows
[Semantic Versioning](https://semver.org/): a minor version adds lessons, a
patch version fixes them.

## [2.18.0] - 2026-12-27

### Added
- **Quantitative Methods - Deflated Sharpe Ratio**: probabilistic Sharpe ratio, expected best Sharpe
  across many trials, deflated Sharpe ratio, minimum track record length.
- **Portfolio Management - CPPI**: floor and cushion allocation, leverage cap, breach
  return, drawdown comparison against buy and hold.
- **Finance - Futures Curve**: cost of carry, implied convenience yield, curve shape,
  roll yield, spot and roll return decomposition.
- 35 new unit tests (939 passing).
- "Futures and commodities" learning path and new glossary entries.

## [2.17.0] - 2026-12-10

### Added
- **Finance - Interest Rate Swaps**: par curve interpolation, discount factor
  bootstrapping, zero and forward rates, par swap rate, swap valuation, DV01
  by bump and rebuild, cash flow tables.
- **Finance - Variance Swaps**: realised variance, vega and variance notional,
  fair strike replication from an out of the money option strip (the VIX
  formula), skew effect, vol swap convexity adjustment, mark to market.
- **Quantitative Methods - Fractional Differentiation**: fractional difference
  weights, fixed width window, hand written ADF test, minimum stationary `d`.
- **Machine Learning - Neural Network**: multilayer perceptron in NumPy with
  backpropagation, momentum, L2, He and Xavier initialisation and a numerical
  gradient check.
- 65 new unit tests (904 passing).
- `Tests` workflow: Python 3.10 to 3.13, Node 18 to 22, and a docs job that
  fails if `z_docs/` is stale and builds the site in strict mode.
- `CodeQL` workflow scanning Python, JavaScript and GitHub Actions.
- Dependabot for pip and GitHub Actions.
- Issue forms (bug, formula error, lesson request, improvement), pull request
  template, discussion templates for Q&A, Ideas and Show and tell, CODEOWNERS.
- `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`,
  `CITATION.cff` and this changelog.
- "Rates and fixed income" learning path and new glossary entries.

### Changed
- README module directory now lists all 142 modules (18 were missing).
- Minimum supported Python is now 3.10, matching the CI matrix.

### Fixed
- `statsmodels` and `yfinance` added to `requirements.txt`. The Time Series,
  Statistical Arbitrage and Portfolio Tracker lessons imported them, but a
  clean install did not include them.
- AI Development lesson: removed merge conflict markers left in
  `chatbot.js`, `package.json`, `package-lock.json` and `requirements.txt`
  since the initial import. `chatbot.js` reads `GEMINI_API_KEY` from the
  environment or a `.env` file.

### Security
- Upgraded `@google/genai` from 1.8 to 3.9 in the AI Development lesson,
  clearing 6 Dependabot alerts (4 high) in `ws`, `jws`, `zod` and `uuid`.
- `Market Data/api_utils.py` hashes API keys with PBKDF2-HMAC-SHA256
  (600,000 iterations) instead of a single SHA-256, and verifies them with a
  constant time comparison.
- Demos in Market Data and System Utilities no longer print API keys.
- The Learning Platform's Flask debugger is off unless `FLASK_DEBUG=1`.
- Workflows: explicit read-only token permissions for Lint, and Auto Format
  only checks out the pushed branch.
- Secret scanning, push protection and private vulnerability reporting
  enabled on the repository.

## [2.16.0] - 2026-11-06
- Hierarchical Risk Parity, Kernel Density Estimation, Liquidity Measures and
  Optimal Execution lessons. Docs site redesign. 839 tests.

## [2.15.0] - 2026-08-03
- Fourier Analysis, Support Vector Machine, JavaScript Risk Metrics and
  Portfolio Analytics. 763 tests.

## [2.14.0]
- Jensen's Alpha, K Nearest Neighbors, Entropy. 702 tests.

## [2.13.0]
- Treynor Ratio, Interpolation, Naive Bayes. 645 tests.

## [2.12.0]
- Omega Ratio, Cross Validation, Monte Carlo Integration. 612 tests.

## [2.11.0]
- Hypothesis Testing, Gradient Descent, Calmar Ratio. 578 tests.

## [2.10.0]
- Imports and Modules, Essential Libraries. 551 tests.

## [2.9.0]
- Binomial Tree pricing, Markov Chains, Logistic Regression, cp1252 tutorial
  fix. 533 tests.

## [2.8.0]
- Dates and Times, Numerical Methods, Bayesian Inference, K-Means Clustering.
  505 tests.

## [2.7.0]
- Backtesting Engine, Extreme Value Theory, Implied Vol Surface, Feature
  Engineering, docs site overhaul. 459 tests.

## [2.6.0]
- Risk Parity, PCA, Bootstrap, Information Ratio.

## [2.5.0]
- Full README coverage for v2.4.0 modules, auto-format workflow, docs builder
  overhaul.

## [2.4.0]
- NumPy, Pandas and Comprehensions tutorials, Black-Scholes and Monte Carlo
  in JavaScript.

## [2.3.0]
- GARCH, Cointegration, Performance Attribution, Stress Testing, Trend
  Following.

## [2.2.0]
- Thirteen quant finance modules including Kelly, FX, Exotic Options,
  Black-Litterman and Regime Detection.

## [2.1.0]
- Four interactive quiz based tutorials (statistics, options, risk,
  portfolio).

## [2.0.0]
- Performance Analysis utilities: Hurst, Omega, Tail, Gain-Pain.

[2.18.0]: https://github.com/MeridianAlgo/Learn-Quant/releases/tag/v2.18.0
[2.17.0]: https://github.com/MeridianAlgo/Learn-Quant/releases/tag/v2.17.0
[2.16.0]: https://github.com/MeridianAlgo/Learn-Quant/compare/v2.15.0...8e9ae65
[2.15.0]: https://github.com/MeridianAlgo/Learn-Quant/releases/tag/v2.15.0
