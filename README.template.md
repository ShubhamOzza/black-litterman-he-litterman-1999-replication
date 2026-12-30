# Is a Black-Litterman portfolio just the market plus your views?

A replication of Guangliang He and Robert Litterman, "The Intuition Behind Black-Litterman Model Portfolios" (Goldman Sachs Investment Management Research, December 1999), done for my portfolio of paper replications.

The paper uses one example, seven equity markets described by two tables, to show why Black-Litterman portfolios look the way they do. Its claim: without constraints, the optimal portfolio is the market portfolio plus a weighted sum of the portfolios the investor has views on, and nothing else. I rebuilt the example from the two tables. The paper's twelve charts are vector drawings, so I measured all {{results.prose.bars_n}} bars from the PDF instead of reading them by eye, and held each chart to the precision its own known bars allow. Then I ran the model every month on seven country ETFs from {{results.backtest.first_held}} to {{results.backtest.last_held}} with a momentum view.

**Start with the notebook: [`notebooks/He_Litterman_1999_Replication.ipynb`](notebooks/He_Litterman_1999_Replication.ipynb).** Project page: [shubhamozza.github.io/black-litterman-he-litterman-1999-replication](https://shubhamozza.github.io/black-litterman-he-litterman-1999-replication/).

## Results in one table

Every measured chart against the replication. Each chart's tolerance is {{config.replication.chart_tolerance.multiple}} times its largest error on bars whose values are known (equilibrium weights and returns, the view portfolios, the three weights quoted on p.3).

{{table:charts}}

{{results.prose.claims_held}} of the {{results.prose.claims_n}} claims I registered about the paper hold. Table 1 comes back to its printed decimal for all {{results.paper.table1_match}} markets, the three quoted weights within {{results.paper.quoted_gap:.4f}}, and the deviation from market weights is the view portfolios to {{results.prose.exact_max:.0e}}. The Appendix B formula for the view weights, its rule for adding a view and its monotonicity results all hold, the last on a grid of {{results.prose.item7_cells}} cells per view.

## What matched and what did not

| Part of the paper | Result |
|---|---|
| Table 1, reverse optimisation | all {{results.paper.table1_match}} returns at the printed decimal |
| Chart 1A, unstable mean-variance | the three quoted weights within {{results.paper.quoted_gap:.4f}}; every bar within {{results.paper.charts.chart1a.tol:.2%}} |
| Charts 1B and 1C, the view written in by hand | the bars follow the text's three rules with a {{results.prose.chart1b_spread:.0%}} Germany spread, not the {{targets.chart1b.view_spread:.0%}} the text states; the 1B data labels do not match the bars |
| Charts 2A to 3B, one and two views | the deviation is exactly the view portfolios; Λ = ({{results.paper.two_views.lam.0:.3f}}, {{results.paper.two_views.lam.1:.3f}}) by projection, the item 5 formula and the item 6 update |
| Chart 4, strength and confidence | all six bars within {{results.paper.chart4.sigma.max_gap:.4f}} when optimising against Σ; Σ plus the posterior uncertainty misses by {{results.paper.chart4.sigma_plus_m.max_gap:.3f}} |
| Charts 5 to 7, constraints | Appendix C coefficients solved from the constraints match a numerical optimiser within {{results.paper.constrained.optimiser_gap.chart5:.0e}} |

{{table:chart1b}}

Two of my October conclusions were wrong, and the measured bars showed it. Chart 1B follows the text's rules, not its labels, and Chart 4 is precise enough to show the weights were optimised against Σ.

## After the paper: seven country ETFs, {{results.backtest.first_held}} to {{results.backtest.last_held}}

Monthly rebalancing over EWA, EWC, EWQ, EWG, EWJ, EWU and SPY. The prior uses a {{config.backtest.window_months}}-month covariance and the paper's 1999 cap weights drifted with prices. The view is 12-1 momentum, long the top two markets and short the bottom two, with q = {{config.backtest.q:.0%}}. Long-only, {{config.backtest.cost_bp}} bp per dollar traded. The last column is a Jobson-Korkie-Memmel test of the Sharpe ratio against market cap.

{{table:backtest}}

The momentum view had no edge ({{results.backtest.view.mean:.2%}} a year, t = {{results.backtest.view.t:.2f}}), so tilting towards it cost return, and the shortfall against market cap is significant (p = {{results.backtest.sharpe_tests.bl_momentum.p:.3f}}). Naive mean-variance kept {{results.backtest.stats.naive_mean_variance.avg_max_weight:.0%}} in one market on average and had the deepest drawdown. Estimating q from the view's own record helped ({{results.backtest.stats.bl_estimated_q.sharpe:.2f}}), because the estimate shrank as momentum stopped paying. Long-only, the view portfolio explains only {{results.backtest.long_only.r2_long_only_mean:.0%}} of the monthly tilt on average, against all of it without constraints. {{results.prose.ext_held}} of the {{results.prose.ext_n}} extension claims hold.

{{table:claims_ext}}

## Changes after pre-registration

None. Every setting, tolerance and claim in `config.yaml` was committed before the run and none was changed afterwards. Settings already used by the October version, or seen while building the chart digitizer, are marked as seen in the file.

## What is in the repo

| Path | What it is |
|---|---|
| `notebooks/He_Litterman_1999_Replication.ipynb` | the write-up: every exhibit computed live, next to the paper's |
| `src/hl99/` | the package: the maths, the exhibits and claims, the backtest, data and figures |
| `tools/digitize_charts.py` | measures every bar of the paper's charts from the PDF's vector drawings |
| `config.yaml` | every setting, tolerance and claim, committed before the run |
| `paper/targets.json` | every number copied from the paper, with its page |
| `paper/chart_values.json` | the measured bars |
| `reports/results.json` | everything the run produced |
| `figures/` | the charts |
| `tests/` | unit tests of the maths, the digitizer and the backtest, and sync tests for the documents |
| `HISTORY.md` | research log, one entry per commit |
| `docs/proposal.md` | the plan written before the build |
| `MODEL_CARD.md` | what the method is for and where it fails |
| `notebooks/_october_version.ipynb` | the earlier version, kept for comparison |

## How to run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m hl99.run_all      # data, the paper's exhibits, the backtest, results.json, figures
python tools/render.py                     # README.md and docs/index.html from the results
python tools/make_notebook.py              # notebook text from the results
jupyter nbconvert --to notebook --execute --inplace notebooks/He_Litterman_1999_Replication.ipynb
PYTHONPATH=src python -m pytest tests
```

The run takes under a minute. To re-measure the charts, put the paper at `paper/he_litterman_1999.pdf` (a public copy is linked in `config.yaml`) and run `python tools/digitize_charts.py`.

## Data

- The paper's Tables 1 and 2 (p.16), typed into `paper/targets.json`.
- Monthly ETF prices: Yahoo Finance, {{results.data.first_return}} to {{results.data.last_return}}.
- 3-month T-bill: FRED, series TB3MS. Market capitalisation by country: World Bank, CM.MKT.LCAP.CD (a check only).

The code downloads everything into `data/`, which is not committed. The paper's PDF is not redistributed.

## Limitations

- Measured bars are only as precise as the chart: up to {{results.prose.weight_known_error_max:.2%}} on Chart 1A, so a disagreement smaller than that cannot be detected.
- Chart 4 has no known bar; its tolerance was set after seeing one of its bars.
- The backtest settings were already used in October, so they are not blind; the Sharpe test, the shrinkage covariance, the estimated q and the long-only measure are.
- Seven markets is a small cross-section for momentum, and the drifted cap weights ignore issuance and buybacks.

## Links

- Paper: He and Litterman (1999), Goldman Sachs Investment Management Research ([public copy](https://www.cis.upenn.edu/~mkearns/finread/intuition.pdf))
- Project page: [shubhamozza.github.io/black-litterman-he-litterman-1999-replication](https://shubhamozza.github.io/black-litterman-he-litterman-1999-replication/)
- Portfolio: [shubhamozza.github.io/shubhamoza.github.io](https://shubhamozza.github.io/shubhamoza.github.io/)
