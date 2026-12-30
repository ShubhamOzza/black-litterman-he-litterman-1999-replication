# Proposal: rebuilding He and Litterman (1999) properly

Paper: Guangliang He and Robert Litterman, "The Intuition Behind Black-Litterman Model Portfolios", Goldman Sachs Investment Management Research, December 1999 (19 pages: an unnumbered summary page, 15 numbered pages and Appendices A to C on pages 16 to 18).

## What the paper is about

Markowitz optimisation needs an expected return for every asset, and its output swings wildly when those inputs move a little. Black and Litterman (1990, 1992) start instead from the returns that make the market portfolio optimal (reverse optimisation of the CAPM equilibrium) and blend in an investor's views, each with its own confidence.

He and Litterman do not propose a new model. They explain why Black-Litterman portfolios look the way they do, using one example of seven equity markets (Australia, Canada, France, Germany, Japan, the UK and the US) that is fully specified by two tables in Appendix A. Their claims:

- Without constraints, the optimal portfolio is the market portfolio plus a weighted sum of the view portfolios, and nothing else. A market with no view keeps its market weight.
- The weight on a view is positive when the view is more bullish than what the model already implies without it, and it grows with the strength of the view and with the confidence in it.
- Under a risk limit, a budget constraint and a beta constraint the solution is still a combination of a few known portfolios, given in closed form in Appendix C.

Everything is shown in twelve bar charts (1A to 7) and two appendices of formulas.

## Why I am rebuilding it

The October 2026 version in this repo was one notebook. It got the printed numbers right (Table 1 and the three weights quoted on page 3) and checked the central claim to machine precision. But:

- Every chart comparison was made by eye ("read off Chart 4 as best I can"), so most of the paper had no real target.
- It concluded that Chart 1B follows its data labels rather than the rules in the text. I can now test that properly (below), and it was wrong.
- It said the paper's charts were too coarse to tell whether the weights are optimised against the covariance Σ or against Σ plus the posterior uncertainty. Measured bars can tell.
- Appendix B items 6 and 7 (what happens when a view is added, and how a view's weight moves with its strength and confidence) were quoted but not checked.
- The constrained solutions were checked by regressing the optimiser's answer on the portfolios Appendix C names, not by solving for the coefficients.
- The backtest after the paper had no test of whether its differences in Sharpe ratio mean anything, and its covariance was a plain sample estimate.
- Numbers were typed into the prose, there were no tests, and the data files were committed.

## The new idea: measure the charts instead of reading them

The Goldman PDF draws its charts as vector graphics. Every bar is a filled rectangle and every axis tick is a text label, so the bars can be measured exactly. tools/digitize_charts.py fits each axis from its tick labels, finds the baseline and converts every bar into a value (paper/chart_values.json). Bars with known values (the equilibrium weights in Charts 1C, 2B, 3B and 5 to 7, the view portfolios in Chart 3A, the three quoted numbers in Chart 1A) tell me how precise the reading is, so each chart gets a tolerance from its own known bars before I compare anything unknown.

A first look, done while building the digitizer, already shows two things. Chart 4's bars give 0.412 for the Canada view in Example 3, so the weights are optimised against Σ (0.411), not Σ plus posterior uncertainty (0.398). And Chart 1B's bars move France and the UK by the same amount, which the October notebook said the chart did not do.

## What I plan to do

1. Digitize all twelve charts and transcribe every printed number (Tables 1 and 2, the three quoted weights, Chart 1B's labels, the view sizes and confidence rules) into paper/targets.json with page numbers.
2. Rebuild the example from Tables 1 and 2: the covariance, reverse optimisation (Table 1), the unstable mean-variance weights (Chart 1A), the hand-translated view (Charts 1B and 1C).
3. The Black-Litterman posterior with the paper's confidence rule ω/τ = p'Σp, for one view (Charts 2A to 2C) and two views (Charts 3A and 3B), with the view weights Λ found three ways: by projecting the deviation on the view portfolios, from the Appendix B item 5 formula, and by adding the second view to the first with the item 6 update formula.
4. Chart 4 and Appendix B item 7: the view weights as the view gets stronger and the confidence changes, on a grid as well as at the paper's three cases.
5. Charts 5 to 7: the risk, budget and beta constrained portfolios, solved in closed form by finding the coefficients of Appendix C from the constraints, and checked against a numerical optimiser.
6. Compare every exhibit with its measured bars, within the tolerance the chart's own known bars allow.
7. After the paper: the October walk-forward test on seven country ETFs (April 2001 to the latest month), kept as it was so the numbers can be compared, plus three things registered blind: a Sharpe-ratio difference test, a shrinkage covariance, and a view size estimated from the view's own past returns. I also measure how far the long-only constraint moves the real portfolio away from the paper's "market plus views" shape.

Pseudo code for the core:

```
Sigma = diag(vol) * Corr * diag(vol)                    # Appendix A
Pi    = delta * Sigma * w_eq                            # reverse optimisation, Table 1
for each set of views (P, Q), confidence Omega = diag(P tau Sigma P') / c:
    mu  = [(tau Sigma)^-1 + P' Omega^-1 P]^-1 [(tau Sigma)^-1 Pi + P' Omega^-1 Q]     # Appendix B item 4
    w*  = Sigma^-1 mu / delta                                                         # Appendix C item 1
    Lambda = projection of (w* - w_eq) on the columns of P'                           # should be exact
    compare Lambda with the item 5 formula and the item 6 update
constraints: w = a w* (+ b w_mv) (+ c w_eq), with a, b, c solved from the binding constraints   # Appendix C
```

## Problems I expect

- The paper's tables are rounded (volatilities to 0.1%, correlations to three decimals), so computed returns can differ from Table 1 in the second decimal. Table 1 itself prints one decimal.
- The charts are small, so measurement precision is a few tenths of a percentage point on the weight charts. The tolerance rule handles this, but a real disagreement smaller than that cannot be detected.
- Chart 4 has no labels at all, so its values exist only as measured bars.
- The backtest was run in October, so its settings are not blind. I say which settings are new.
