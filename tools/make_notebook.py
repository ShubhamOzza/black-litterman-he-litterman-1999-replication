"""Write notebooks/He_Litterman_1999_Replication.ipynb (executed afterwards with nbconvert).

Every table is computed live in the notebook from the paper's inputs, the measured charts and the downloaded data.
Numbers in the prose are {{tokens}} filled from results.json, paper/targets.json and config.yaml by tools/render.py,
so no result is typed by hand.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "He_Litterman_1999_Replication.ipynb"

CELLS = [
("md", """# Is a Black-Litterman portfolio just the market plus your views? A replication of He & Litterman (1999)

Replication of Guangliang He and Robert Litterman, "The Intuition Behind Black-Litterman Model Portfolios", Goldman
Sachs Investment Management Research, December 1999. Built for my portfolio of paper replications.

Short version. The paper takes one small example, seven equity markets described by two tables, and uses it to show
why Black-Litterman portfolios look the way they do. Its answer: without constraints, the optimal portfolio is the
market portfolio plus a weighted sum of the portfolios the investor has views on, and nothing else. I rebuilt the
example from the two tables, and because the paper's twelve charts are vector drawings, I measured every bar in the
PDF instead of reading them by eye. Then I ran the model every month on seven country ETFs from
{{results.backtest.first_held}} to {{results.backtest.last_held}} with a momentum view.

Main results. {{results.prose.claims_held}} of the {{results.prose.claims_n}} claims I registered about the paper
hold. Table 1 comes back to its printed decimal, and all {{results.prose.bars_n}} measured bars match the replication
within the precision of the measurement. The central claim holds to {{results.prose.exact_max:.0e}}, and so do the two appendix formulas for the
view weights. Measuring the charts also settled two questions my October version got wrong. Chart 1B follows the
rules in the text, not its own data labels, but with a {{results.prose.chart1b_spread:.0%}} spread for Germany instead
of the {{targets.chart1b.view_spread:.0%}} the text states. And Chart 4 shows the weights were optimised against the covariance Σ, not Σ plus the
uncertainty of the mean. On real data the model did what the paper promises, but the momentum view had no edge
(t = {{results.backtest.view.t:.2f}}), so the Black-Litterman portfolio's Sharpe ratio of
{{results.backtest.stats.bl_momentum.sharpe:.2f}} fell short of the market's {{results.backtest.stats.market_cap.sharpe:.2f}},
significantly so (p = {{results.backtest.sharpe_tests.bl_momentum.p:.2f}}). Section 15 goes through all of it."""),

("md", """## 0. Setup

The package `hl99` holds the code: `model.py` the maths, `replicate.py` the paper's exhibits, `backtest.py` the test
after the paper. `config.yaml` holds every setting (committed before the run), `paper/targets.json` every number I
copied from the paper with its page, `paper/chart_values.json` the measured bars, and `reports/results.json`
everything the full run produced. The cell below loads all of them. If data/ is empty, run
`python -m hl99.run_all` from the project root first; it downloads the ETF prices, the T-bill rate and the World
Bank data."""),

("code", """import json, sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from IPython.display import Image, display

from hl99 import model, replicate, run_all
from hl99 import backtest as bt
from hl99.config import load_charts, load_config, load_targets

cfg, targets, measured = load_config(), load_targets(), load_charts()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
ex = replicate.Example(cfg, targets)
names = ex.names
FIG = ROOT / "figures"
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
print("results.json written on", res["run_date"], "| markets:", ", ".join(names))"""),

("md", """## 1. The paper in one page

Markowitz optimisation needs an expected return for every asset, and its output swings wildly when those inputs
move a little. Black and Litterman (1990, 1992) start instead from the returns that would make the market portfolio
optimal, found by reverse optimisation of the CAPM equilibrium, and blend in the investor's views, each with its own
confidence.

He and Litterman do not propose a new model. They explain the portfolios it produces, using seven equity markets
(Australia, Canada, France, Germany, Japan, the UK and the US) whose volatilities, market weights and correlations
are printed in Appendix A. Their argument runs through twelve charts:

- Charts 1A to 1C: plain mean-variance gives extreme weights, from equal returns or from equilibrium returns with a
  view written in by hand, and it moves markets the investor has no view on.
- Charts 2A to 3B: Black-Litterman with one view (Germany beats France and the UK by 5%) and then two (Canada beats
  the US by 3%). The deviation from market weights is exactly the view portfolios.
- Chart 4: the weight on a view rises when the view gets stronger and falls when confidence drops.
- Charts 5 to 7: with a risk limit, a budget constraint and a beta constraint the answer is still a combination of
  a few known portfolios.

Appendix B gives the posterior and a closed form for the view weights Λ, plus a formula for adding a view (item 6)
and the monotonicity results (item 7). Appendix C gives the shape of the constrained solutions.

The core in pseudo code:

```
Sigma = diag(vol) Corr diag(vol)                         # Appendix A, Tables 1 and 2
Pi    = delta Sigma w_eq                                 # reverse optimisation, delta = 2.5
views: P (one row per view portfolio), Q (view returns), Omega = tau diag(P Sigma P')     # footnote 6
mu    = [(tau Sigma)^-1 + P' Omega^-1 P]^-1 [(tau Sigma)^-1 Pi + P' Omega^-1 Q]          # Appendix B item 4
w*    = Sigma^-1 mu / delta = w_eq + P' Lambda                                           # Appendix B item 5
constrained: w = a w* (+ b w_mv) (+ c w_eq), coefficients set by the binding constraints  # Appendix C
```

How my version compares with the paper:

| | Paper | This replication |
|---|---|---|
| Inputs | Tables 1 and 2, δ = {{targets.delta.value}} | the same, typed in with page numbers |
| Targets | Table 1 and three weights printed; everything else drawn as bars | {{results.prose.bars_n}} bars measured from the PDF's vector drawings, each chart with its own tolerance |
| View weights Λ | closed form, item 5 | projection, item 5 formula and item 6 update, all three compared |
| Item 7 | stated | checked on a grid of {{results.prose.item7_cells}} cells per view |
| Constraints | shape of the solution, items 3 to 5 | coefficients solved from the constraints, checked with a numerical optimiser |
| After the paper | a remark that momentum views are profitable (p.13) | a monthly test on seven country ETFs, {{results.backtest.first_held}} to {{results.backtest.last_held}} |"""),

("md", """## 2. Data

The replication needs only the paper itself: its two input tables and its charts. The test after the paper needs
monthly ETF prices and a risk-free rate.

### 2.1 The paper's inputs

Everything in the paper follows from Table 1 (volatility, market weight, equilibrium return) and the correlations in
Table 2, both on p.16. I check two things before using them. The market weights should add to one, and the
covariance built from rounded correlations has to be positive definite, or it cannot be inverted and nothing below
works. Rounding to three decimals sometimes breaks that."""),

("code", """t1 = pd.DataFrame({"volatility": ex.vol, "market weight": ex.w_eq, "equilibrium return (printed)": ex.pi_printed},
                  index=names)
print("weights add up to", round(ex.w_eq.sum(), 12))
print("smallest eigenvalue of Sigma:", round(np.linalg.eigvalsh(ex.cov).min(), 5))
display(t1)
pd.DataFrame(ex.corr, index=names, columns=names).round(3)"""),

("md", """The weights add to one and the smallest eigenvalue is {{results.paper.min_eigenvalue:.5f}}, positive, so Σ is a
valid covariance. The US is {{targets.table1.weight.6:.1%}} of the market and Germany is the most volatile market at
{{targets.table1.volatility.3:.1%}}. France and Germany are the most correlated pair, which matters for the first
view.

### 2.2 The charts, measured

The paper prints almost no numbers outside Table 1. My October version compared its own results with the bars by
eye. This time I looked at how the PDF is built. Its charts are vector drawings: each bar is a filled rectangle with
exact coordinates, and each axis tick is a text label. `tools/digitize_charts.py` fits a straight line from each
tick label's position to its value, finds the baseline that most bars share, and turns the far edge of every bar
into a value. Bars are matched to markets by the position of the market labels, and to series by fill colour.

A measurement is only as good as its precision, and that differs by chart: Chart 1A's axis covers far more weight
than Chart 2A's covers return. So I check each chart on the bars whose values I already know (the equilibrium
weights and returns, the view portfolios of Chart 3A, the three weights quoted on p.3) before comparing anything
unknown. The registered rule sets each chart's tolerance at {{config.replication.chart_tolerance.multiple}} times its
largest error on known bars, at least {{config.replication.chart_tolerance.floor}}."""),

("code", """known = pd.DataFrame({ch: {"known bars from": cfg["replication"]["chart_tolerance"]["known_bars"][ch],
                            "largest error on known bars (pts)": v["known_error"] * 100,
                            "tolerance (pts)": v["tol"] * 100}
                       for ch, v in res["paper"]["charts"].items()}).T
known"""),

("md", """The known bars come back within {{results.prose.weight_known_error_max:.2%}} at worst (Chart 1A, the coarsest
chart), and within a few hundredths of a point on the return charts. That is the precision of the measurement, and
it sets tolerances from {{config.replication.chart_tolerance.floor:.1%}} up to {{results.prose.max_chart_tol:.2%}}.
Chart 4 has no known bar, so it has a fixed tolerance of {{config.replication.chart_tolerance.chart4_tol}} in units of
Λ, which I set after seeing one of its bars (config.yaml marks it as seen).

### 2.3 The ETF data for the test after the paper

Monthly prices for seven US-listed funds (EWA, EWC, EWQ, EWG, EWJ, EWU and SPY) from Yahoo, the 3-month T-bill rate
from FRED (TB3MS), and World Bank market capitalisations as a check. The six iShares country funds started trading in
March 1996, which is why the data starts then. I profile the returns before using them: gaps, size and spread."""),

("code", """md = run_all.market_data(cfg)
ret = md["ret"]
print(f"returns {ret.index[0]:%b %Y} to {ret.index[-1]:%b %Y}: {len(ret)} months, missing values: {int(ret.isna().sum().sum())}")
prof = pd.DataFrame({"mean (annual)": ret.mean() * 12, "volatility (annual)": ret.std() * np.sqrt(12),
                     "worst month": ret.min(), "best month": ret.max()})
prof"""),

("md", """There are {{results.data.n_returns}} months with {{results.data.missing}} missing values. Annual volatilities run from
{{results.data.ann_vol_min:.0%}} (SPY) to {{results.data.ann_vol_max:.0%}}, close to the paper's 1999 range of
{{targets.table1.volatility.0:.0%}} to {{targets.table1.volatility.3:.0%}}, so the funds are reasonable stand-ins for its indices. Returns are in dollars and include currency moves, as a
US investor would see them. Japan's average is far below the rest, a reminder that a backtest from 1996 on is
dominated by one strong market, the US.

## 3. Design choices

| Choice | What I did | Why |
|---|---|---|
| Inputs | Tables 1 and 2 exactly as printed | the paper's results follow from them alone |
| Risk aversion | δ = {{targets.delta.value}} | footnote 3 on p.4 |
| Confidence | ω/τ = p'Σp, τ = {{config.model.tau}} | footnote 6 on p.6; τ cancels from the returns under this rule |
| Weights | w* = Σ⁻¹μ/δ | Appendix C item 1; Σ + M kept only as a comparison, to test which one the charts used |
| Targets for charts | measured bars, tolerance from each chart's known bars | the paper prints no numbers for them; eyeballing is not a test |
| Constrained portfolios | coefficients solved from the constraints, checked with SLSQP | Appendix C gives the form, so solving for it tests the form |
| Backtest view | 12-1 momentum, long 2 short 2, q = {{config.backtest.q:.0%}} | p.13 names momentum as a view Goldman used; q matches the paper's Germany view |
| Backtest portfolio | long-only, fully invested, {{config.backtest.cost_bp}} bp per dollar traded | what an ETF investor can hold |
| Covariance | last {{config.backtest.window_months}} months, plus Ledoit-Wolf as an extension | a standard window; shrinkage because 60 months is short for 7 markets |
| Baselines | market cap, equal weight, naive mean-variance | the prior alone, the simplest rule, and the method the paper argues against |

## 4. Table 1: reverse optimisation

If every investor holds the market portfolio with risk aversion δ, the returns that make it optimal are Π = δΣw_eq.
Table 1 prints them to one decimal. If my Σ is right, this one line should give them back."""),

("code", """t1chk = pd.DataFrame({"paper (%)": ex.pi_printed * 100, "mine (%)": ex.pi * 100,
                      "mine, rounded (%)": np.round(ex.pi * 100, 1)}, index=names)
t1chk["match"] = np.isclose(t1chk["paper (%)"], t1chk["mine, rounded (%)"])
t1chk"""),

("md", """All {{results.paper.table1_match}} match at the printed precision. That checks the volatilities, the weights, every
correlation and δ at once: one typo in Table 2 would break at least one row. Japan needs only
{{results.paper.pi.JAP:.1%}} because it is weakly correlated with the rest and adds little risk to the market
portfolio; Germany needs {{results.paper.pi.GER:.1%}}.

## 5. Chart 1A: why plain mean-variance breaks

The investor sets every expected return to {{targets.chart1a.equal_return:.0%}}, then writes in her view by moving
Germany up {{targets.chart1a.shift:.1%}} and France and the UK down {{targets.chart1a.shift:.1%}}. The unconstrained
optimum is w = Σ⁻¹μ/δ. The text quotes three weights."""),

("code", """c1a = ex.chart1a()
quoted = targets["chart1a"]["quoted"]
pd.DataFrame({"paper": [quoted["AUL_equal"], quoted["GER_equal"], quoted["FRA_shifted"]],
              "mine": [c1a["equal_returns"][ex.i["AUL"]], c1a["equal_returns"][ex.i["GER"]],
                       c1a["shifted_for_europe"][ex.i["FRA"]]]},
             index=["Australia, equal returns", "Germany, equal returns", "France, after the shift"])"""),

("code", """display(Image(FIG / "fig1_chart1a.png"))"""),

("md", """The three quoted weights come back within {{results.paper.quoted_gap:.4f}}, and every bar of the chart sits under its
measured ring. A move of {{targets.chart1a.shift:.1%}} in three returns takes France from {{results.paper.chart1a.equal_returns.FRA:.1%}}
to {{results.paper.chart1a.shifted_for_europe.FRA:.1%}} and also moves Japan and the US, which the investor has no
view on. This is the instability Black-Litterman is meant to fix.

## 6. Charts 1B and 1C: the view written in by hand

Next the investor starts from Π and writes her view into the returns using three rules (p.4): Germany's return is {{targets.chart1b.view_spread:.0%}}
above the cap-weighted average of France and the UK; the cap-weighted sum of the three European returns stays at its
equilibrium value; and France minus the UK stays at its equilibrium value. Chart 1B labels the shifts {{targets.chart1b.labels_unsigned.FRA:.1%}}, {{targets.chart1b.labels_unsigned.GER:.1%}} and
{{targets.chart1b.labels_unsigned.UKG:.1%}}, and Chart 1C shows the resulting weights.

My October version concluded that the chart follows its labels, not the rules. With measured bars I can test every
reading. I solve the three rules exactly for two Germany spreads, {{results.prose.hand_low_spread:.0%}} and
{{results.prose.hand_high_spread:.0%}}, apply the
labels as printed, and compare each with the measured bars of both charts."""),

("code", """cb = res["paper"]["chart1b"]
rows = {}
for key, h in cb["readings"].items():
    rows[f"text rules, {h['spread']:.0%} spread"] = {**{f"shift {c} (pts)": h["shifts"][c] * 100 for c in ("FRA", "GER", "UKG")},
                                                    "gap to 1B bars (pts)": h["gap_1b"] * 100, "gap to 1C bars (pts)": h["gap_1c"] * 100}
lab = targets["chart1b"]["labels_unsigned"]
rows["Chart 1B labels"] = {"shift FRA (pts)": -lab["FRA"] * 100, "shift GER (pts)": lab["GER"] * 100, "shift UKG (pts)": -lab["UKG"] * 100,
                           "gap to 1B bars (pts)": np.nan, "gap to 1C bars (pts)": cb["labels"]["gap_1c"] * 100}
rows["Chart 1B bars, measured"] = {f"shift {c} (pts)": cb["measured_shift"][c] * 100 for c in ("FRA", "GER", "UKG")}
print(f"Germany spread at equilibrium: {cb['equilibrium_spread']:.2%}; in the measured bars: {cb['measured_spread']:.2%}")
pd.DataFrame(rows).T"""),

("code", """display(Image(FIG / "fig3_chart1c.png"))"""),

("md", """The measured bars of Chart 1B move France and the UK by the same amount,
{{results.paper.chart1b.measured_shift.FRA:.2%}}, and Germany by {{results.paper.chart1b.measured_shift.GER:.2%}}. That
satisfies the second and third rules exactly. The resulting spread is {{results.paper.chart1b.measured_spread:.2%}},
not 5%. Solving the rules with a {{results.prose.hand_low_spread:.0%}} spread reproduces both charts: Chart 1B within
{{results.prose.hand_low_gap_1b:.4f}} and Chart 1C within {{results.prose.hand_low_gap_1c:.2%}}. With the
{{results.prose.hand_high_spread:.0%}} of the text, France would be at {{results.prose.hand_high_fra_w:.1%}}, not the
{{results.paper.measured.chart1c.shifted_weights.FRA:.1%}} the chart shows. The labels miss Chart 1C by up to
{{results.paper.chart1b.labels.gap_1c:.1%}}: their {{targets.chart1b.labels_unsigned.FRA:.1%}} and {{targets.chart1b.labels_unsigned.UKG:.1%}} point to two different shifts where the bars show one.

So October had it backwards. The paper drew Charts 1B and 1C with its own rules and a {{results.prose.chart1b_spread:.0%}} spread; the text's
{{targets.chart1b.view_spread:.0%}} and the {{targets.chart1b.labels_unsigned.FRA:.1%}} and {{targets.chart1b.labels_unsigned.UKG:.1%}} labels are the inconsistent parts. The point of the section survives either way: Australia, Canada, Japan
and the US move although the investor has no view on them (claim c9 holds).

## 7. One view: Charts 2A to 2C

The view is now a portfolio: long Germany, short France and the UK in proportion to their market weights, expected
to earn {{targets.view1.q:.0%}}. The prior is μ ~ N(Π, τΣ) and the view p'μ = q + ε with ε ~ N(0, ω), where ω/τ = p'Σp.
The posterior mean is Appendix B item 4 and the weights are w* = Σ⁻¹μ/δ. I measure the view weight λ by projecting
w* − w_eq on the view portfolio; if the paper is right nothing is left over."""),

("code", """one = ex.bl(ex.p1, ex.q1)
pd.DataFrame({"equilibrium return": ex.pi, "BL return": one["mu"], "market weight": ex.w_eq, "BL weight": one["w"],
              "deviation": one["w"] - ex.w_eq, "lambda x view": one["lam"][0] * ex.p1}, index=names)"""),

("code", """print(f"lambda by projection {one['lam'][0]:.6f}, by the Appendix B item 5 formula {one['lam_formula'][0]:.6f}")
print(f"largest part of the deviation not explained by the view: {one['span_resid']:.1e}")
vr = res["paper"]["one_view"]["view_return"]
print(f"view portfolio return: equilibrium {vr['equilibrium']:.2%}, Black-Litterman {vr['bl']:.2%}, view {vr['view']:.0%}")"""),

("md", """The deviation is {{results.paper.one_view.lam:.4f}} times the view portfolio, with {{results.paper.one_view.span_resid:.0e}}
left over: Australia, Canada, Japan and the US keep their market weights exactly (claim c1). The item 5 formula gives
the same λ (c3). The view portfolio's return rises from {{results.paper.one_view.view_return.equilibrium:.2%}} to
{{results.paper.one_view.view_return.bl:.2%}}, between the equilibrium and the view, because the view is held with
uncertainty (c10). Every market's return goes up, France's and the UK's too (c11). The paper's explanation fits: the
view says France lags Germany, not that it falls, and France is highly correlated with the view portfolio.

## 8. Two views: Charts 3A and 3B, and Appendix B item 6

The second view is Canada beating the US by {{targets.view2.q:.0%}} a year. Item 6 says what happens when a view is
added to existing ones: the new view's weight is (q − p'μ_old)/(δ(c − b'A⁻¹b)) and the old weights shift by A⁻¹b times
that. I compute the two-view weights directly and with the item 6 update from the one-view solution."""),

("code", """two = ex.bl(ex.P, [ex.q1, ex.q2])
om2 = model.view_omega(ex.p2, ex.cov, ex.tau)[0, 0]
lam6 = model.add_view(one["lam"], one["mu"], ex.p1, one["omega"], ex.p2, ex.q2, om2, ex.cov, ex.tau, ex.delta)
print("Lambda by projection:", two["lam"].round(6), " item 5 formula:", two["lam_formula"].round(6), " item 6 update:", lam6.round(6))
print(f"largest residual of the deviation after removing both views: {two['span_resid']:.1e}")
pd.DataFrame({"view 1": ex.p1, "view 2": ex.p2, "deviation": two["w"] - ex.w_eq, "BL weight": two["w"], "BL return": two["mu"]},
             index=names)"""),

("code", """display(Image(FIG / "fig4_two_views.png"))"""),

("md", """All three ways give Λ = ({{results.paper.two_views.lam.0:.4f}}, {{results.paper.two_views.lam.1:.4f}}); the item 6 update
differs from the direct answer by {{results.paper.two_views.item6_gap:.0e}} (c4). The deviation is the two view
portfolios and nothing else (c2), and the measured bars of Chart 3A sit on it. Canada goes to
{{results.paper.two_views.w.CAN:.1%}} and the US to {{results.paper.two_views.w.USA:.1%}}.

The Canada view gets more weight than the Germany view although it is the smaller view. Item 6 explains why: what
counts is how far the view is from what the model already expects. With only the Germany view in place, Canada is
expected to trail the US by {{results.paper.item7.canada.implied_q:.2%}}, so a 3% view is a large surprise.

## 9. Chart 4 and Appendix B item 7: strength and confidence

The paper runs two more cases: the Canada view rises to {{targets.chart4.q_canada_more_bullish:.0%}}, and then the
investor is half as confident in the Germany view, which I read as doubling its ω. Chart 4 has no numbers, so its
measured bars are the only target. I also compute the weights optimised against Σ + M, the covariance plus the
uncertainty of the posterior mean, which some write-ups use. Its no-view portfolio is w_eq/(1 + τ), so the view
weights are measured from there."""),

("code", """c4 = res["paper"]["chart4"]
m4 = measured["chart4"]["values"]
pd.DataFrame({case: {"measured Germany": m4["lambda_germany"][case], "Sigma Germany": c4["sigma"]["lam"][case][0],
                     "Sigma+M Germany": c4["sigma_plus_m"]["lam"][case][0], "measured Canada": m4["lambda_canada"][case],
                     "Sigma Canada": c4["sigma"]["lam"][case][1], "Sigma+M Canada": c4["sigma_plus_m"]["lam"][case][1]}
              for case in c4["sigma"]["lam"]}).T"""),

("code", """display(Image(FIG / "fig5_chart4.png"))"""),

("md", """Against Σ, all six bars match within {{results.paper.chart4.sigma.max_gap:.4f}}. Against Σ + M the Canada bars miss by
up to {{results.paper.chart4.sigma_plus_m.max_gap:.3f}}, beyond the {{results.paper.chart4.tol}} tolerance (c17). So the
paper optimised against Σ, as its Appendix C says. October thought the charts were too coarse to tell; measured, they
are not. The direction of both changes matches the text: a stronger Canada view raises its own weight and leaves
Germany's almost unchanged, and less confidence cuts the Germany weight to
{{results.paper.chart4.sigma.lam.less_confident_germany.0:.3f}} (c8).

Item 7 says more than three cases can show: a view's weight rises with its q, and its size rises with confidence. I
check it on a grid, q from {{config.replication.item7_grid.q.start:.0%}} to {{config.replication.item7_grid.q.stop:.0%}}
in steps of {{config.replication.item7_grid.q.step:.1%}} and eight confidence multipliers, for each view with the
other held at the paper's value. I also check item 6's sign rule in every cell: the weight is positive exactly when
q is above what the other view already implies."""),

("code", """for k, v in res["paper"]["item7"].items():
    print(f"{k:8s} implied q {v['implied_q']:+.2%} | sign rule {v['sign_ok']} | rises with q {v['increasing_in_q']} | "
          f"size rises with confidence {v['abs_increasing_in_confidence']}")
display(Image(FIG / "fig6_item7.png"))"""),

("md", """All three properties hold in every cell for both views (c5, c6, c7). For the Germany view the implied q is
{{results.paper.item7.germany.implied_q:.2%}}, inside the grid, so the grid also crosses the point where its weight
changes sign, and the sign follows q − p'μ_old each time.

## 10. Charts 5 to 7: constraints

Appendix C gives the shape of three constrained solutions, starting from the two-view returns:

- risk only (volatility at most {{targets.chart5.risk_target:.0%}}): the unconstrained portfolio scaled to the target;
- risk and budget: a w* + b w_mv, where w_mv is the global minimum-variance portfolio;
- risk, budget and beta 1: a w* + b w_mv + c w_eq.

The paper does not give a, b and c. The equality constraints are linear in them, which leaves a line of possible
coefficients, and the risk limit is a quadratic along that line. I solve it and keep the root with the higher
expected return, then check the answer with a general optimiser that knows nothing about Appendix C."""),

("code", """con = ex.constrained()
print("Chart 6 coefficients (a, b):", np.round(con["coef6"], 4), "| Chart 7 (a, b, c):", np.round(con["coef7"], 4))
print("closed form vs optimiser, largest weight gap:", {k: f"{v:.1e}" for k, v in con["gap"].items()})
tab = pd.DataFrame({k: con[k] for k in ("chart5", "chart6", "chart7")}, index=names)
tab.loc["sum"] = tab.sum()
tab.loc["volatility"] = [np.sqrt(con[k] @ ex.cov @ con[k]) for k in ("chart5", "chart6", "chart7")]
tab.loc["beta"] = [model.beta(con[k], ex.cov, ex.w_eq) for k in ("chart5", "chart6", "chart7")]
tab"""),

("code", """display(Image(FIG / "fig7_constrained.png"))"""),

("md", """The optimiser lands on the closed forms within {{results.paper.constrained.optimiser_gap.chart6:.0e}} to
{{results.paper.constrained.optimiser_gap.chart5:.0e}} (c12, c13, c14). Volatility is exactly
{{targets.chart5.risk_target:.0%}} in all three, the
budget holds in Charts 6 and 7 and beta is 1 in Chart 7. Under the risk limit alone the scaling moves Japan (and
Australia, slightly) off its market weight although there is still no view on either, which is the paper's point about constraints
(p.11). Chart 7 is the least intuitive: Canada goes to {{results.paper.constrained.chart7.CAN:.1%}} and the US short at
{{results.paper.constrained.chart7.USA:.1%}}, because the beta constraint brings in −{{results.prose.coef7_c_abs:.2f}}
of the market portfolio. Every bar matches its measured ring.

## 11. Every measured chart against the replication"""),

("code", """display(pd.DataFrame(res["tables"]["charts"]["rows"]).set_index("Chart"))
display(Image(FIG / "fig2_measured_vs_replicated.png"))"""),

("md", """Every chart is within its tolerance (c16), and the gaps look like measurement noise: they scatter around zero with
no pattern by size of weight. The largest gaps are on Chart 1A, the coarsest chart. Any disagreement with the paper
is smaller than the measurement can detect.

## 12. The claims"""),

("code", """pd.DataFrame(res["tables"]["claims"]["rows"]).set_index("Claim")"""),

("md", """{{results.prose.claims_held}} of {{results.prose.claims_n}} hold. Claims c1 to c3 are the paper's central property, c4 to c8
its Appendix B results on how view weights move, c9 to c14 the observations in the text and Appendix C, and c15 to
c18 the match with the printed numbers and the charts.

## 13. After the paper: does it work on real data?

The paper is about understanding the model and has no backtest. But it says Goldman's process "starts with finding a
set of views that are profitable", naming value and momentum (p.13). So I ran the closest free-data version: the same
seven markets through US-listed ETFs, a momentum view, every month from {{results.backtest.first_held}} to
{{results.backtest.last_held}}.

At each month-end t, using only data up to t:

1. Σ is the sample covariance of the last {{config.backtest.window_months}} monthly excess returns, annualised.
2. Market weights start from the paper's December 1999 weights and drift with each fund's price index (dividends paid
   out leave the market).
3. The prior is Π = δ Σ w_mkt with δ = {{config.backtest.delta}}.
4. The view ranks the markets on their return from t−11 to t−1, skipping the latest month, and goes long the top two
   and short the bottom two, half on each side, with q = {{config.backtest.q:.0%}} and the paper's confidence rule.
5. The portfolio maximises w'μ − (δ/2)w'Σw, long-only and fully invested, is held over month t+1 and pays
   {{config.backtest.cost_bp}} bp per dollar traded.

These settings are the October ones, unchanged so the numbers can be compared; only the sample is longer, to
{{results.backtest.last_held}}. New, and registered blind: a
Sharpe-ratio test (Jobson and Korkie 1981 with Memmel's 2003 correction), a Ledoit-Wolf (2004) shrinkage covariance,
q estimated from the view's own past returns, and a measure of how far the long-only constraint pulls the portfolio
away from "market plus views".

The cell below reruns the whole walk-forward from the downloaded data and checks it against results.json."""),

("code", """btr = run_all.run_backtests(cfg, md, ex)
stats = pd.DataFrame(btr["results"]["stats"]).T
same = np.allclose(stats["sharpe"].to_numpy(), [res["backtest"]["stats"][k]["sharpe"] for k in stats.index])
print("same as results.json:", same)
pd.DataFrame(res["tables"]["backtest"]["rows"]).set_index("Strategy")"""),

("code", """display(Image(FIG / "fig8_backtest.png"))"""),

("md", """Over {{results.backtest.n_months}} months after costs, market cap, which is the prior with no view, earned
{{results.backtest.stats.market_cap.cagr:.1%}} a year with a Sharpe ratio of {{results.backtest.stats.market_cap.sharpe:.2f}}
and almost no trading. BL + momentum earned {{results.backtest.stats.bl_momentum.cagr:.1%}} with a Sharpe ratio of
{{results.backtest.stats.bl_momentum.sharpe:.2f}}, trading {{results.backtest.stats.bl_momentum.turnover:.0%}} of the
portfolio a month. The Sharpe test says that shortfall is significant (p = {{results.backtest.sharpe_tests.bl_momentum.p:.3f}}),
so claim e2, which said it would not be, fails. Naive mean-variance had the best headline numbers,
{{results.backtest.stats.naive_mean_variance.cagr:.1%}} and {{results.backtest.stats.naive_mean_variance.sharpe:.2f}},
but its lead over market cap is not significant (p = {{results.backtest.sharpe_tests.naive_mean_variance.p:.2f}}). It
kept {{results.backtest.stats.naive_mean_variance.avg_max_weight:.0%}} in one market on average (e3) and had the deepest
drawdown, {{results.backtest.stats.naive_mean_variance.max_dd:.0%}}, the Chart 1A behaviour on real data.

Black-Litterman can only be as good as its views, so the fair question is whether the view itself worked: did the
top two markets beat the bottom two the following month?"""),

("code", """v = res["backtest"]["view"]
print(f"momentum view portfolio: {v['mean']:+.2%} a year, volatility {v['vol']:.1%}, t = {v['t']:.2f}, positive in {v['hit']:.0%} of months")
pd.DataFrame(v["sub"]).T"""),

("md", """It did not. Over the whole period the view earned {{results.backtest.view.mean:.2%}} a year with t =
{{results.backtest.view.t:.2f}}, so claim e1, the paper's remark that momentum portfolios are consistently profitable,
fails here. It helped in 2001-2008 ({{results.backtest.view.sub.2001-2008.mean:+.1%}} a year), hurt in 2009-2016
({{results.backtest.view.sub.2009-2016.mean:+.1%}}) and has been flat since, and no sub-period is significant. With only
seven markets the view is two against two, which makes it noisy: its volatility is {{results.backtest.view.vol:.1%}}.
Black-Litterman tilted towards a view with no information and paid {{results.backtest.cost_drag_bl:.2%}} a year in
trading costs to do it.

How much does that depend on the settings I chose? The grid varies q and the confidence."""),

("code", """pd.DataFrame(res["tables"]["sensitivity"]["rows"]).set_index("q")"""),

("md", """The Sharpe ratio falls as the view gets bigger at every confidence, and as confidence rises at every q (e4). That
is how a Bayesian blend should behave when the view carries no information: turn it down and the portfolio shrinks
back towards the prior.

### 13.1 The blind extensions"""),

("code", """s, tst = res["backtest"]["stats"], res["backtest"]["sharpe_tests"]
pd.DataFrame({k: {"Sharpe": s[k]["sharpe"], "vs fixed-q BL": s[k]["sharpe"] - s["bl_momentum"]["sharpe"],
                  "vs market cap, p": tst[k]["p"], "turnover": s[k]["turnover"]}
              for k in ("bl_momentum", "bl_shrinkage", "bl_estimated_q")}).T"""),

("md", """The Ledoit-Wolf covariance raised the Sharpe ratio by {{results.prose.sharpe_shrink_diff:.3f}}, just inside the threshold I
registered as "no material change" (e5 holds). It also cut turnover, to {{results.backtest.stats.bl_shrinkage.turnover:.0%}}
a month, probably because a shrunk covariance moves less from month to month.

Estimating q from the view's own record raised the Sharpe ratio by {{results.prose.sharpe_estq_diff:.2f}}, to
{{results.backtest.stats.bl_estimated_q.sharpe:.2f}} (e6 holds). The reason is visible in the estimate: it was highest
in {{results.prose.q_est_max_year}} at {{results.backtest.estimated_q.max:.1%}}, after momentum's good years, and fell
to {{results.backtest.estimated_q.last:.1%}} by {{results.prose.q_est_end_year}} as the view stopped paying. It never
went negative. So the gain is the model learning to trust its view less, the same direction as the sensitivity grid.
Against market cap the difference is not significant (p = {{results.backtest.sharpe_tests.bl_estimated_q.p:.2f}}), so
what it shows is a better-calibrated view size, with no significant gain over the market.

### 13.2 What the long-only constraint does to the paper's intuition

Unconstrained, the monthly tilt should be exactly the view portfolio. Long-only, it cannot be, because the view shorts
two markets. I measure the share of the tilt (BL weights minus market weights) that the month's view portfolio
explains."""),

("code", """lo = res["backtest"]["long_only"]
print(f"unconstrained: share explained {lo['r2_unconstrained_mean']:.3f}, largest residual {lo['span_resid_max']:.1e}")
print(f"long-only: mean {lo['r2_long_only_mean']:.2f}, median {lo['r2_long_only_median']:.2f}")
display(Image(FIG / "fig9_long_only_r2.png"))"""),

("md", """Unconstrained, the share is {{results.backtest.long_only.r2_unconstrained_mean:.0%}} every month, so the paper's
property holds on real covariances too. Long-only, the view explains {{results.backtest.long_only.r2_long_only_mean:.0%}}
of the tilt on average. The 12-month average ranges from {{results.prose.r2_roll_max:.0%}} in
{{results.prose.r2_roll_max_year}} down to {{results.prose.r2_roll_min:.0%}} in {{results.prose.r2_roll_min_year}}. A likely
reason is that a short leg on a market with a small weight can only take that weight to zero, so the optimiser
finds the rest of the tilt elsewhere. The paper warns that intuition is harder to see under constraints (p.11); in practice the
long-only constraint is what removes most of it.

### 13.3 Checking the drifted cap weights

I have no free monthly history of country market caps, so the prior uses the paper's 1999 weights drifted with
prices. The World Bank publishes yearly capitalisation by country, with gaps; it covers all seven from
{{results.world_bank.first}} to {{results.world_bank.last}}."""),

("code", """wb = res["world_bank"]
pd.DataFrame({"US weight, drifted": wb["us_mine"], "US weight, World Bank": wb["us_wb"]}, index=wb["years"]).assign(
    gap=lambda d: d.iloc[:, 0] - d.iloc[:, 1])"""),

("md", """My US weight sits {{results.world_bank.us_gap_min:.1%}} to {{results.world_bank.us_gap_max:.1%}} above the World Bank's.
The gap is already {{results.world_bank.us_gap_start:.1%}} in December 1999, before any drift, so most of it comes from
the paper's starting weights, which may be float-adjusted (that would cut Japan and Germany, where cross-holdings are
large). It ends at {{results.world_bank.us_gap_end:.1%}}, so the drift does not build up error from
{{results.world_bank.first}} to {{results.world_bank.last}}.

## 14. Do the numbers make sense, and is the procedure right?

- With no view (q equal to what the model implies), Black-Litterman returns exactly the market; a unit test checks it.
- τ cancels from the returns under the paper's confidence rule; a unit test checks τ = 0.05 against τ = 0.5.
- The digitizer's known bars come back within {{results.prose.weight_known_error_max:.2%}}, and re-measuring the PDF reproduces the committed values.
- No look-ahead: at each month-end the covariance, the ranking and the cap weights use prices up to that date only,
  the trade earns the next month's return, and the T-bill rate is the one published the month before. A unit test
  changes returns after a date and checks that no earlier portfolio moves.
- Momentum skips the latest month (12-1), the standard way, because one-month returns tend to reverse.
- Turnover is measured against drifted weights, so equal weight is not free to run.
- Sharpe ratios of {{results.backtest.stats.bl_momentum.sharpe:.2f}} to {{results.backtest.stats.bl_estimated_q.sharpe:.2f}}
  are normal for long-only equity over a period with 2008 and 2020. Something above 1.5 would point to look-ahead.

Weaknesses I know of: the drifted weights ignore issuance and buybacks; seven markets is a small cross-section for
momentum (published country-momentum studies, such as Asness, Moskowitz and Pedersen 2013, use many more); the ETFs carry fees the paper's indices did not; and the
Sharpe test assumes roughly normal returns.

## 15. Re-evaluation

This section goes back over the paper, my proposal and the pre-registration, part by part.

### What replicates

Everything the paper shows. Table 1 to its printed decimal, the three quoted weights, all
{{results.prose.bars_n}} measured bars within the precision of the measurement, the central property to
{{results.prose.exact_max:.0e}}, the item
5 and item 6 formulas, item 7 on a full grid, and the three constrained forms of Appendix C, now with their
coefficients. {{results.prose.claims_held}} of {{results.prose.claims_n}} claims hold.

### What does not replicate

Within the paper, only its own text: Charts 1B and 1C use a {{results.prose.chart1b_spread:.0%}} Germany spread where
the text says {{targets.chart1b.view_spread:.0%}}, and the 1B labels ({{targets.chart1b.labels_unsigned.FRA:.1%}} and {{targets.chart1b.labels_unsigned.UKG:.1%}}) do not match its bars, which show one shift of {{results.paper.chart1b.measured_shift.FRA:.2%}} for
both France and the UK. After the paper, the remark that momentum views are consistently profitable does not hold for
seven country ETFs from 2001 (e1), and Black-Litterman with that view trailed the market significantly (e2).

### Why, in order

1. Charts 1B/1C. The bars satisfy rules 2 and 3 exactly, and rule 1 with {{results.prose.chart1b_spread:.0%}}. My guess is
   that the charts were made from an earlier draft of the example and the text was edited afterwards; the paper does
   not say. The conclusion of the section is the same either way.
2. The momentum view. Two markets against two is a noisy signal, and this period was dominated by one market, the
   US. The view's t-statistic is {{results.backtest.view.t:.2f}}.
3. The significant shortfall. The BL portfolio and market cap are {{results.backtest.sharpe_tests.bl_momentum.rho:.0%}}
   correlated, so even a modest Sharpe gap ({{results.prose.sharpe_bl_gap:.2f}}) is measured precisely. The tilt cost
   money because the view had no edge and the trading had a cost.

### What I got wrong

In October I wrote that Chart 1B follows its data labels and not the text's rules. The measured bars show the
opposite. I also wrote that the charts were too coarse to tell Σ from Σ + M; Chart 4's Canada bars separate them by
three times the tolerance. Both mistakes came from comparing by eye. And in October I described BL + momentum as
"trailing" the market without a test; the gap turned out to be significant.

### Against my proposal

I did everything in docs/proposal.md. The proposal expected rounding in Tables 1 and 2 to show up in the second
decimal of Table 1; it does, and the printed decimal still matches. It expected measurement precision of a few tenths
of a point on the weight charts; the worst known bar is {{results.prose.weight_known_error_max:.2%}} off, on Chart 1A.

### Changes after pre-registration

None to the settings, tolerances or claims. I added the long-only share-explained figure and the World Bank table to
the notebook as descriptions; they decide no claim.

### If I took this further

- Use a view with a documented edge, value (CAPE) or carry, on 20 or more country ETFs.
- Add Idzorek's (2005) method, which sets confidence as a percentage tilt instead of through ω.
- Test the long-only problem with views written as long-only portfolios (top two minus the market), which the
  constraint would not cut.
- Bootstrap the Sharpe test with blocks, to drop the normality assumption.

## Wrap up

Is a Black-Litterman portfolio just the market plus your views? Without constraints, yes, exactly: the deviation from
market weights is the view portfolios to {{results.prose.exact_max:.0e}}, with weights given by the paper's formulas, and every chart in
the paper agrees once its bars are measured rather than eyeballed. With constraints, a fixed risk, budget or beta,
it is still a combination of a handful of known portfolios, but no longer only the views. And for a real long-only
investor the view portfolio explained {{results.backtest.long_only.r2_long_only_mean:.0%}} of the tilt on average, so
the paper's intuition describes the model exactly and a real long-only portfolio only in part. The model also cannot
rescue a bad view:
with a momentum view that had no edge, it gave up return against the market, significantly.

## References

- He, G. and Litterman, R. (1999). The Intuition Behind Black-Litterman Model Portfolios. Goldman Sachs Investment
  Management Research.
- Black, F. and Litterman, R. (1990). Asset allocation: combining investor views with market equilibrium. Goldman,
  Sachs & Co., Fixed Income Research.
- Black, F. and Litterman, R. (1992). Global portfolio optimization. Financial Analysts Journal 48(5), 28-43.
- Idzorek, T. (2005). A step-by-step guide to the Black-Litterman model. Zephyr Associates working paper.
- Jobson, J. D. and Korkie, B. (1981). Performance hypothesis testing with the Sharpe and Treynor measures. Journal of
  Finance 36(4), 889-908.
- Memmel, C. (2003). Performance hypothesis testing with the Sharpe ratio. Finance Letters 1, 21-23.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. Journal of
  Multivariate Analysis 88(2), 365-411.
- Asness, C., Moskowitz, T. and Pedersen, L. (2013). Value and momentum everywhere. Journal of Finance 68(3), 929-985.
- Federal Reserve Bank of St. Louis, FRED series TB3MS; World Bank, series CM.MKT.LCAP.CD; Yahoo Finance prices."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
