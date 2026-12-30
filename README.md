# Is a Black-Litterman portfolio just the market plus your views?

A replication of Guangliang He and Robert Litterman, "The Intuition Behind Black-Litterman Model Portfolios" (Goldman Sachs Investment Management Research, December 1999), done for my portfolio of paper replications.

The paper uses one example, seven equity markets described by two tables, to show why Black-Litterman portfolios look the way they do. Its claim: without constraints, the optimal portfolio is the market portfolio plus a weighted sum of the portfolios the investor has views on, and nothing else. I rebuilt the example from the two tables. The paper's twelve charts are vector drawings, so I measured all 181 bars from the PDF instead of reading them by eye, and held each chart to the precision its own known bars allow. Then I ran the model every month on seven country ETFs from 2001-04 to 2026-11 with a momentum view.

**Start with the notebook: [`notebooks/He_Litterman_1999_Replication.ipynb`](notebooks/He_Litterman_1999_Replication.ipynb).** Project page: [shubhamozza.github.io/black-litterman-he-litterman-1999-replication](https://shubhamozza.github.io/black-litterman-he-litterman-1999-replication/).

## Results in one table

Every measured chart against the replication. Each chart's tolerance is 3 times its largest error on bars whose values are known (equilibrium weights and returns, the view portfolios, the three weights quoted on p.3).

| Chart | Bars compared | Precision of known bars (pts) | Tolerance (pts) | Largest gap (pts) | Within tolerance |
|---|---|---|---|---|---|
| 1A mean-variance from equal returns | 14 | 0.43 | 1.29 | 0.39 | yes |
| 2A BL returns, one view | 7 | 0.01 | 0.10 | 0.01 | yes |
| 2B BL weights, one view | 7 | 0.06 | 0.17 | 0.06 | yes |
| 2C deviation, one view | 7 | 0.06 | 0.17 | 0.01 | yes |
| 3A deviation, two views | 7 | 0.30 | 0.90 | 0.33 | yes |
| 3B BL weights, two views | 7 | 0.14 | 0.41 | 0.12 | yes |
| 5 risk constraint | 14 | 0.10 | 0.30 | 0.13 | yes |
| 6 risk + budget | 14 | 0.10 | 0.29 | 0.14 | yes |
| 7 risk + budget + beta | 14 | 0.13 | 0.39 | 0.20 | yes |

18 of the 18 claims I registered about the paper hold. Table 1 comes back to its printed decimal for all 7 markets, the three quoted weights within 0.0004, and the deviation from market weights is the view portfolios to 2e-15. The Appendix B formula for the view weights, its rule for adding a view and its monotonicity results all hold, the last on a grid of 168 cells per view.

## What matched and what did not

| Part of the paper | Result |
|---|---|
| Table 1, reverse optimisation | all 7 returns at the printed decimal |
| Chart 1A, unstable mean-variance | the three quoted weights within 0.0004; every bar within 1.29% |
| Charts 1B and 1C, the view written in by hand | the bars follow the text's three rules with a 4% Germany spread, not the 5% the text states; the 1B data labels do not match the bars |
| Charts 2A to 3B, one and two views | the deviation is exactly the view portfolios; Λ = (0.282, 0.411) by projection, the item 5 formula and the item 6 update |
| Chart 4, strength and confidence | all six bars within 0.0005 when optimising against Σ; Σ plus the posterior uncertainty misses by 0.017 |
| Charts 5 to 7, constraints | Appendix C coefficients solved from the constraints match a numerical optimiser within 4e-08 |

| Reading | Shifts FRA / GER / UKG (pts) | Largest gap to Chart 1C bars (pts) |
|---|---|---|
| Text rules, Germany spread 4% | -0.53 / +1.68 / -0.53 | 0.13 |
| Text rules, Germany spread 5% | -0.76 / +2.45 / -0.76 | 24.21 |
| Chart 1B data labels | -0.60 / +1.70 / -0.40 | 4.51 |
| Chart 1B bars, measured | -0.53 / +1.68 / -0.53 |  |

Two of my October conclusions were wrong, and the measured bars showed it. Chart 1B follows the text's rules, not its labels, and Chart 4 is precise enough to show the weights were optimised against Σ.

## After the paper: seven country ETFs, 2001-04 to 2026-11

Monthly rebalancing over EWA, EWC, EWQ, EWG, EWJ, EWU and SPY. The prior uses a 60-month covariance and the paper's 1999 cap weights drifted with prices. The view is 12-1 momentum, long the top two markets and short the bottom two, with q = 5%. Long-only, 10 bp per dollar traded. The last column is a Jobson-Korkie-Memmel test of the Sharpe ratio against market cap.

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Turnover / month | Avg largest weight | Sharpe vs market, p |
|---|---|---|---|---|---|---|---|
| Market cap | 8.5% | 15.2% | 0.50 | -53.6% | 0.1% | 70% |  |
| BL + momentum | 6.7% | 15.8% | 0.38 | -54.2% | 47.2% | 58% | 0.03 |
| Naive mean-variance | 10.2% | 18.6% | 0.52 | -66.2% | 12.9% | 88% | 0.73 |
| Equal weight | 7.3% | 17.0% | 0.40 | -56.7% | 1.9% | 14% | 0.09 |
| BL + momentum, shrinkage covariance | 7.5% | 15.6% | 0.43 | -54.6% | 38.8% | 58% | 0.13 |
| BL + momentum, estimated q | 9.4% | 15.9% | 0.54 | -54.5% | 37.2% | 65% | 0.43 |

The momentum view had no edge (-0.25% a year, t = -0.12), so tilting towards it cost return, and the shortfall against market cap is significant (p = 0.027). Naive mean-variance kept 88% in one market on average and had the deepest drawdown. Estimating q from the view's own record helped (0.54), because the estimate shrank as momentum stopped paying. Long-only, the view portfolio explains only 43% of the monthly tilt on average, against all of it without constraints. 4 of the 6 extension claims hold.

| Claim | Test | Holds |
|---|---|---|
| e1 | momentum view portfolio mean return > 0 with t > 2 over the backtest | no |
| e2 | BL + momentum Sharpe ratio not significantly different from market cap (Jobson-Korkie-Memmel, 5%) | no |
| e3 | naive mean-variance average largest weight exceeds BL + momentum's | yes |
| e4 | sensitivity grid: BL Sharpe falls as q rises at each confidence, and as confidence rises at each q | yes |
| e5 | shrinkage covariance changes the BL + momentum Sharpe ratio by less than 0.05 | yes |
| e6 | estimated q gives a higher BL Sharpe ratio than the fixed q of 5% | yes |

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
- Monthly ETF prices: Yahoo Finance, 1996-04 to 2026-11.
- 3-month T-bill: FRED, series TB3MS. Market capitalisation by country: World Bank, CM.MKT.LCAP.CD (a check only).

The code downloads everything into `data/`, which is not committed. The paper's PDF is not redistributed.

## Limitations

- Measured bars are only as precise as the chart: up to 0.43% on Chart 1A, so a disagreement smaller than that cannot be detected.
- Chart 4 has no known bar; its tolerance was set after seeing one of its bars.
- The backtest settings were already used in October, so they are not blind; the Sharpe test, the shrinkage covariance, the estimated q and the long-only measure are.
- Seven markets is a small cross-section for momentum, and the drifted cap weights ignore issuance and buybacks.

## Links

- Paper: He and Litterman (1999), Goldman Sachs Investment Management Research ([public copy](https://www.cis.upenn.edu/~mkearns/finread/intuition.pdf))
- Project page: [shubhamozza.github.io/black-litterman-he-litterman-1999-replication](https://shubhamozza.github.io/black-litterman-he-litterman-1999-replication/)
- Portfolio: [shubhamozza.github.io/shubhamoza.github.io](https://shubhamozza.github.io/shubhamoza.github.io/)
