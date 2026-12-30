# Model card: Black-Litterman portfolios, He and Litterman (1999)

This card describes the portfolio method in this repository, what it was tested on, and where it should not be trusted. The numbers behind each statement are in `README.md` and the notebook.

## What it is

The Black-Litterman model as He and Litterman (1999) present it. The prior expected returns are the CAPM equilibrium returns implied by market weights and a covariance matrix (reverse optimisation with risk aversion δ = 2.5). Views are portfolios with an expected return and a confidence; the paper's rule sets each view's uncertainty to τ times the view portfolio's variance. The posterior mean blends the two, and the weights maximise mean-variance utility, unconstrained or under the risk, budget and beta constraints of the paper's Appendix C. The backtest adds a long-only, fully invested version with a 12-1 momentum view, rebalanced monthly.

## Intended use

- Teaching: seeing why Black-Litterman weights look the way they do, and checking the paper's formulas.
- Portfolio construction: turning a few views into a full set of expected returns that stay close to the market.
- A baseline for other ways of combining forecasts with a prior (shrinkage, Bayesian or machine-learning estimates).

## Out of scope

- Producing views. The model combines views with the market; it does not tell you whether a view has an edge. In the backtest a momentum view with none made the portfolio worse than the market.
- Long-only portfolios that should look like "market plus views". The paper's intuition holds exactly only without constraints; long-only, the view explained well under half of the monthly tilt on average.
- Small or illiquid markets where market-cap weights are a poor equilibrium, or where a 60-month covariance is unstable.

## Evaluation

- On the paper's example: every printed number and every measured chart bar, within the chart's precision; the paper's formulas checked against each other and against a numerical optimiser.
- On real data: a walk-forward test on seven country ETFs from April 2001, with no look-ahead (tested), costs of 10 bp per dollar traded, three baselines and a Sharpe-ratio test.

## Known limitations

- The equilibrium weights in the backtest are the paper's 1999 weights drifted with prices, not measured market caps.
- The confidence rule ties a view's uncertainty to its variance; other rules (Idzorek 2005) give different weights.
- The Sharpe-ratio test assumes roughly normal returns.

## References

- He, G. and Litterman, R. (1999). The Intuition Behind Black-Litterman Model Portfolios. Goldman Sachs Investment Management Research.
- Idzorek, T. (2005). A step-by-step guide to the Black-Litterman model. Zephyr Associates working paper.
