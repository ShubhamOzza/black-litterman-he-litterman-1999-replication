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
