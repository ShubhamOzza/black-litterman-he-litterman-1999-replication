# Research log

I kept this log while working on the replication. Each entry matches one commit, so the commit history and this file tell the same story.

## 1. Starting point

The repo already held an October 2026 version: one notebook that rebuilt the paper's seven-country example from Tables 1 and 2, matched Table 1 and the three weights quoted on page 3, checked that the unconstrained Black-Litterman deviation is exactly a combination of the view portfolios, and then ran a monthly backtest on seven country ETFs from 2001 with a momentum view.

Its weak spot was the charts. The paper prints almost no numbers outside Table 1 and page 3, so everything from Chart 1B to Chart 7 was compared by eye, with bar heights I estimated myself. Two conclusions rested on that: that Chart 1B follows its data labels rather than the rules in the text, and that the charts are too coarse to say whether the weights are optimised against Σ or against Σ plus the posterior uncertainty.

This time I looked at how the PDF is built. Its charts are vector drawings, so every bar is a rectangle with exact coordinates and every axis tick is a text label. tools/digitize_charts.py fits each axis from its labels and measures every bar. Bars whose values are known (the equilibrium weights, the view portfolios, the three quoted weights) show how precise the reading is: within half a percentage point on the weight charts and a few hundredths of a point on the return charts.

The first measurements already change two October conclusions:

- Chart 4's Canada bar in Example 3 measures 0.412. Optimising against Σ gives 0.411 and against Σ plus the posterior uncertainty 0.398, so the paper used Σ. The charts are not too coarse to tell.
- Chart 1B's bars move France and the UK down by the same amount, 0.53 points, and Germany up by 1.68. That satisfies the text's second and third rules exactly. With those returns the weights match Chart 1C's bars to within 0.25 points, while the data labels (0.6, 1.7 and 0.4) miss by up to 4.5. So the chart follows the rules, not its labels, but with a 4% spread for Germany instead of the 5% in the text. October had this backwards.

I typed every printed number into paper/targets.json with its page and wrote the plan in docs/proposal.md. The old notebook moved to notebooks/_october_version.ipynb so its numbers can be compared with the new code. data/ is no longer tracked: the ETF, T-bill and World Bank files are downloaded by the code. The paper's PDF stays local because of its copyright; its URL goes in config.yaml. The tutor notes and LinkedIn draft stay local too.

## 2. Pre-registration

Before computing anything new I wrote every setting into config.yaml and committed it on its own: the model settings, the exactness tolerances, a rule for the measured charts, the backtest and its extensions, and 18 claims about the paper plus 6 about the extension, each with the test that decides it.

The chart rule is the important one. A measured bar can only be held to the precision of the measurement, and that differs by chart (Chart 1A spans 225 points of weight, Chart 2A 12 points of return). So each chart's tolerance is three times the largest error on the bars whose values are known, such as the equilibrium weights, with a floor of 0.1 point. Chart 4 has no known bar, so it gets a fixed 0.005, which I set after seeing its Canada bar in commit 1. The file says so.

The October notebook had computed most of the paper's examples and the whole backtest, and commit 1 showed me Chart 1B and Chart 4, so those tolerances and the backtest settings are marked as seen. New and blind: Appendix B items 6 and 7, solving the Appendix C coefficients from the constraints, the tolerance rule, a Sharpe-ratio test, a shrinkage covariance, a view size estimated from the view's own history and a check of how far the long-only constraint pulls the real portfolio away from the paper's "market plus views" shape. The backtest now runs to November 2026 instead of September.

## 3. The package and its tests

The October notebook did everything in one place. The code now lives in a package, src/hl99:

- model.py has the maths, all of it as plain functions: the covariance from Tables 1 and 2, reverse optimisation, the posterior of Appendix B item 4, the view weights found by projection, by the item 5 formula and by the item 6 update, and the Appendix C portfolios. For the risk-and-budget and the risk-budget-and-beta cases I solve the coefficients from the constraints: the equality constraints leave a line of possible coefficients, the risk limit is a quadratic along that line, and I keep the root with the higher expected return. A numerical optimiser checks the answer.
- replicate.py rebuilds every exhibit, compares it with the printed numbers and the measured bars, and decides the 18 registered claims.
- data.py downloads the ETFs, the T-bill rate and the World Bank capitalisations; backtest.py is the walk-forward test with the Sharpe-ratio test, the Ledoit-Wolf covariance and the estimated view size; figures.py and run_all.py write the figures and reports/results.json.

The tests check the maths (a view equal to what the model already implies changes nothing, τ cancels under the paper's confidence rule, the item 6 update equals the direct two-view answer, every constrained portfolio binds its constraints), the digitizer (known bars within half a point, and the committed values re-measured from the PDF when it is present), and the backtest (the momentum ranking skips the latest month, and changing returns after a month cannot change any earlier portfolio).

One thing I had to get right in model.py: when the weights are optimised against Σ plus the posterior uncertainty M, the portfolio with no views is not the market but the market divided by 1 + τ. Measuring the view weights from the market instead gives a deviation that is not a combination of the views at all, and a misleading Chart 4 comparison.

## 4. The full run

All 18 claims about the paper hold. The 1999 example comes back completely:

- Table 1 to its printed decimal, the three quoted Chart 1A weights within 0.04 of a point, and 181 measured bars from all twelve charts within each chart's tolerance. The largest tolerance, Chart 1A's, is 1.3 points because that chart spans 225 points of weight; most are below 0.4.
- The unconstrained deviation is a combination of the view portfolios to about 1e-15, the item 5 formula and the item 6 update give the same view weights, and item 7 holds in every cell of the grid: the weight on a view rises with q at every confidence and its size rises with confidence at every q.
- Chart 1B and 1C fit the text's three rules with a 4% Germany spread, and only with 4%. With the 5% the text states, France's weight would be -50% instead of the -33% the chart shows.
- Chart 4 fits weights optimised against Σ within 0.0005 and misses Σ + M by 0.017.

The backtest, now to November 2026 (308 months), tells the October story with one change. Market cap earned a Sharpe ratio of 0.50, BL + momentum 0.38 and naive mean-variance 0.52, and the momentum view again had no edge (t = -0.12). The new test says BL + momentum's shortfall against market cap is significant (p = 0.03), so the registered claim that it is not, e2, fails. October called the difference "trailing" without a test.

The other two blind extensions both helped. The Ledoit-Wolf covariance raised the BL Sharpe ratio by 0.049, just inside the 0.05 I registered. Estimating q from the view's own past returns raised it to 0.54, above the fixed 5% (claim e6 holds). That comes from the view getting smaller as momentum stopped paying: the estimated q fell from 14.6% at its highest to 1.5% at the end, and never went negative. Against market cap the difference is not significant (p = 0.43).

The long-only constraint matters a lot in practice. Unconstrained, the monthly tilt is exactly the view portfolio, as the paper says. Long-only, the view portfolio explains on average 43% of the tilt, and in 2015-2020 about 15%.

## 5. The write-up

The notebook, README, project page and model card are generated from results.json: tools/make_notebook.py writes the notebook's text with every number as a token, and tools/render.py does the same for the README and docs/index.html. A test fails if either falls out of date. The notebook reruns the paper's exhibits and the whole backtest live and checks the backtest against results.json.

Writing it up made me check every sentence against the tables, and three things changed:

- In entry 4 I wrote that the view explained about 15% of the long-only tilt in 2015-2020. The 12-month average in those years ran from about 10% to 25%, lowest in 2020. The notebook now gives the range from the data.
- A first draft said the paper's charts "look float-adjusted" and that the momentum ranking kept moving the US in and out. Neither is something I measured, so the first is now a possibility and the second is gone.
- The figure titles and the Chart 1B table had paper numbers typed into the code. They now come from paper/targets.json.

The humanizer pass took out a few closing lines that only restated the paragraph before them.
