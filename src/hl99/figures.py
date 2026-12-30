"""The project figures. Each one is drawn from the run's own numbers; measured bars from the paper are drawn as
dark rings over the replicated bars so the two can be compared at a glance."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import vizstyle as vz  # noqa: E402
from .config import path  # noqa: E402

RING = dict(marker="o", s=26, facecolors="none", edgecolors=vz.INK, linewidths=1.1, zorder=5)


def _save(fig, name: str) -> None:
    for folder in ("figures", "docs/figures"):
        fig.savefig(path(f"{folder}/{name}"))
    plt.close(fig)


def _bars(ax, names, series: list[tuple[str, dict, str]], measured: list[dict] | None = None, width=0.8):
    x = np.arange(len(names))
    k = len(series)
    bw = width / k
    for j, (label, vals, col) in enumerate(series):
        pos = x - width / 2 + bw * (j + 0.5)
        ax.bar(pos, [vals[c] * 100 for c in names], bw * 0.92, color=col, label=label)
        if measured and measured[j] is not None:
            ax.scatter(pos, [measured[j][c] * 100 for c in names], **RING)
    ax.axhline(0, color=vz.INK_2, lw=0.8)
    ax.set_xticks(x, names)


def make_all(res: dict, btr: dict, ex, md: dict) -> None:
    vz.apply()
    p = res["paper"]
    names = p["countries"]
    meas, rep = p["measured"], p["replicated"]
    S = vz.SERIES

    # 1. Chart 1A
    fig, ax = plt.subplots(figsize=(8, 3.6))
    t1a = res["targets_chart1a"]
    _bars(ax, names, [(f"all returns {t1a['equal_return']:.0%}", rep["chart1a"]["equal_returns"], S[0]),
                      (f"Germany +{t1a['shift']:.1%}, France and UK -{t1a['shift']:.1%}", rep["chart1a"]["shifted_for_europe"], S[1])],
          [meas["chart1a"]["equal_returns"], meas["chart1a"]["shifted_for_europe"]])
    ax.scatter([], [], label="paper's bars, measured", **RING)
    ax.set_ylabel("weight (%)")
    ax.set_title("Chart 1A: plain mean-variance swings with a small change in returns")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    _save(fig, "fig1_chart1a.png")

    # 2. every measured weight bar against the replication
    xs, ys = [], []
    for ch in ("chart1a", "chart2b", "chart2c", "chart3a", "chart3b", "chart5", "chart6", "chart7"):
        for s, vals in meas[ch].items():
            for c, v in vals.items():
                xs.append(rep[ch][s][c] * 100)
                ys.append(v * 100)
    xs, ys = np.array(xs), np.array(ys)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
    lim = [min(xs.min(), ys.min()) - 5, max(xs.max(), ys.max()) + 5]
    a1.plot(lim, lim, color=vz.NEUTRAL, lw=1)
    a1.scatter(xs, ys, s=14, color=S[0], zorder=3)
    a1.set_xlabel("replicated weight (%)")
    a1.set_ylabel("measured bar (%)")
    a1.set_title(f"{len(xs)} weight bars from eight charts")
    a2.axhline(0, color=vz.NEUTRAL, lw=1)
    a2.scatter(xs, ys - xs, s=14, color=S[0], zorder=3)
    a2.set_xlabel("replicated weight (%)")
    a2.set_ylabel("measured minus replicated (pts)")
    a2.set_title(f"Largest gap {np.abs(ys - xs).max():.2f} points")
    _save(fig, "fig2_measured_vs_replicated.png")

    # 3. Chart 1C: which reading of the hand-made view the paper drew
    cb = p["chart1b"]
    readings = [(f"text rules, {h['spread']:.0%} spread", h["weights"]) for h in cb["readings"].values()]
    readings.append(("Chart 1B's data labels", cb["labels"]["weights"]))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(names))
    for j, (label, w) in enumerate(readings):
        ax.scatter([w[c] * 100 for c in names], y + (j - 1) * 0.18, color=S[j], s=30, label=label, zorder=3)
    ax.scatter([meas["chart1c"]["shifted_weights"][c] * 100 for c in names], y, label="Chart 1C bars, measured",
               **{**RING, "s": 70})
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.axvline(0, color=vz.INK_2, lw=0.8)
    ax.set_xlabel("optimal weight (%)")
    fit = ", ".join(f"{x:.0%}" for x in cb["matching_spread"]) or "no spread tried"
    ax.set_title(f"Chart 1C against three readings of Chart 1B (bars fit: text rules, {fit} spread)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
    _save(fig, "fig3_chart1c.png")

    # 4. Charts 3A/3B: the deviation is exactly the two view portfolios
    two = p["two_views"]
    lam = two["lam"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    dev = {c: two["w"][c] - dict(zip(names, ex.w_eq))[c] for c in names}
    _bars(ax, names, [(f"{lam[0]:.3f} x Germany view", {c: lam[0] * v for c, v in zip(names, ex.p1)}, S[0]),
                      (f"{lam[1]:.3f} x Canada view", {c: lam[1] * v for c, v in zip(names, ex.p2)}, S[1]),
                      ("BL weight minus market weight", dev, S[2])],
          [None, None, meas["chart3a"]["deviation"]])
    ax.scatter([], [], label="Chart 3A deviation bars, measured", **RING)
    ax.set_ylabel("weight (%)")
    ax.set_title("Two views: Australia and Japan do not move")
    ax.legend(loc="lower left", ncol=2, fontsize=8)
    _save(fig, "fig4_two_views.png")

    # 5. Chart 4: Sigma against Sigma + M
    c4 = p["chart4"]
    cases = ["example_3", "more_bullish_canada", "less_confident_germany"]
    labels = ["Example 3", "Canada view 4%", "half as confident\non Germany"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for k, (ax, view) in enumerate(zip(axes, ["lambda_germany", "lambda_canada"])):
        x = np.arange(3)
        ax.bar(x - 0.2, [c4["sigma"]["lam"][c][k] for c in cases], 0.37, color=S[0], label="against Sigma (Appendix C)")
        ax.bar(x + 0.2, [c4["sigma_plus_m"]["lam"][c][k] for c in cases], 0.37, color=S[1], label="against Sigma + M")
        ax.scatter(x - 0.2, [meas["chart4"][view][c] for c in cases], **RING)
        ax.scatter(x + 0.2, [meas["chart4"][view][c] for c in cases], **RING)
        ax.set_xticks(x, labels)
        ax.set_title(["Weight on the Germany view", "Weight on the Canada view"][k])
    axes[0].scatter([], [], label="Chart 4 bars, measured", **RING)
    axes[0].set_ylabel("lambda")
    axes[0].legend(loc="upper right", fontsize=8)
    _save(fig, "fig5_chart4.png")

    # 6. Appendix B item 7 on a grid
    it = p["item7"]["canada"]
    lamg = np.array(it["lam"])
    cols = vz.ramp(len(it["m"]))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for row, m, col in zip(lamg, it["m"], cols):
        ax.plot(np.array(it["q"]) * 100, row, color=col, lw=1.6)
        ax.text(it["q"][-1] * 100 + 0.15, row[-1], f"x{m:g}", fontsize=7.5, color=vz.INK_2, va="center")
    ax.axvline(it["implied_q"] * 100, color=vz.NEUTRAL, lw=1, ls="--")
    ax.axhline(0, color=vz.INK_2, lw=0.8)
    ax.text(it["implied_q"] * 100 + 0.12, lamg.max() * 0.92, "q implied by the\nGermany view alone", fontsize=8,
            color=vz.INK_2, va="top")
    ax.set_xlabel("Canada-minus-US view q (%)")
    ax.set_ylabel("weight on the Canada view")
    ax.set_title("Appendix B item 7: the Canada weight rises with q and with confidence")
    ax.set_xlim(min(it["q"][0], it["implied_q"]) * 100 - 0.4, it["q"][-1] * 100 + 1.0)
    _save(fig, "fig6_item7.png")

    # 7. Charts 5-7
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, ch, title in zip(axes, ("chart5", "chart6", "chart7"),
                             (f"Chart 5: risk {p['constrained']['sigma']:.0%}", "Chart 6: + budget", "Chart 7: + beta 1")):
        _bars(ax, names, [("market weight", rep[ch]["equilibrium_weights"], S[0]),
                          ("constrained optimum", rep[ch]["constrained_weights"], S[1]),
                          ("deviation", rep[ch]["deviation"], S[2])],
              [meas[ch]["equilibrium_weights"], meas[ch]["constrained_weights"], meas[ch]["deviation"]])
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=7.5)
    axes[0].scatter([], [], label="paper's bars, measured", **RING)
    axes[0].set_ylabel("weight (%)")
    axes[0].legend(loc="lower left", fontsize=7.5)
    _save(fig, "fig7_constrained.png")

    # 8. backtest
    nets = btr["nets"]
    order = [("market_cap", "Market cap"), ("bl_momentum", "BL + momentum"),
             ("naive_mean_variance", "Naive mean-variance"), ("equal_weight", "Equal weight")]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    for (k, label), col in zip(order, S):
        wealth = (1 + nets[k]).cumprod()
        a1.plot(wealth.index, wealth, color=col, lw=1.6, label=label)
        a2.plot(wealth.index, (wealth / wealth.cummax() - 1) * 100, color=col, lw=1.2)
    a1.set_yscale("log")
    a1.set_ylabel("growth of $1 (log)")
    a1.set_title(f"Seven country ETFs, after {res['cost_bp']:g} bp costs")
    a1.legend(loc="upper left")
    a2.set_ylabel("drawdown (%)")
    _save(fig, "fig8_backtest.png")

    # 9. how much of the real portfolio's tilt is still the view
    r2 = btr["r2"]["r2_long_only"].rolling(12).mean()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(r2.index, r2, color=S[0], lw=1.6)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("share explained")
    ax.set_title("Share of the long-only BL tilt that is the month's view portfolio (12-month average)")
    _save(fig, "fig9_long_only_r2.png")
