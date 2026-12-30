"""Run everything and write reports/results.json and the figures.

    python -m hl99.run_all          (from the project root, with src on the path)
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from . import backtest as bt
from . import data, figures, replicate
from .config import load_config, path

NAMES = {"market_cap": "Market cap", "bl_momentum": "BL + momentum", "naive_mean_variance": "Naive mean-variance",
         "equal_weight": "Equal weight", "bl_shrinkage": "BL + momentum, shrinkage covariance",
         "bl_estimated_q": "BL + momentum, estimated q"}


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def market_data(cfg: dict) -> dict:
    total, price = data.etf_prices(cfg)
    tb3 = data.tbill(cfg)
    last = pd.Period(cfg["data"]["last_month"], "M").end_time.normalize()
    ret = bt.monthly_returns(total, cfg["data"]["first_return"], str(last.date()))
    rf = bt.risk_free(tb3, ret.index, cfg["data"]["risk_free"]["lag_months"])
    excess = ret.sub(rf, axis=0)
    return {"total": total, "price": price, "ret": ret, "rf": rf, "excess": excess, "tb3": tb3}


def world_bank_check(cfg: dict, cap_w: pd.DataFrame) -> dict:
    wb = data.world_bank(cfg)
    wb.columns = [str(c) for c in wb.columns]
    years = [int(y) for y in wb.dropna().index]
    mine = cap_w.loc[[pd.Timestamp(f"{y}-12-31") for y in years if pd.Timestamp(f"{y}-12-31") in cap_w.index]]
    years = [y for y in years if pd.Timestamp(f"{y}-12-31") in cap_w.index]
    share = wb.loc[years].div(wb.loc[years].sum(axis=1), axis=0)
    gap = mine["USA"].to_numpy() - share["USA"].to_numpy()
    return {"years": [int(y) for y in years], "first": int(years[0]), "last": int(years[-1]),
            "us_mine": [float(x) for x in mine["USA"]], "us_wb": [float(x) for x in share["USA"]],
            "us_gap_min": float(gap.min()), "us_gap_max": float(gap.max()), "us_gap_start": float(gap[0]),
            "us_gap_end": float(gap[-1])}


def run_backtests(cfg: dict, md: dict, ex) -> dict:
    b, e = cfg["backtest"], cfg["extension"]
    tau = cfg["model"]["tau"]
    cap_w = bt.drifted_cap_weights(ex.w_eq, md["price"].loc[:md["ret"].index[-1]], cfg["data"]["cap_weight_anchor"])
    ret, excess, rf = md["ret"], md["excess"], md["rf"]
    cost = b["cost_bp"] / 1e4

    base = bt.run(ret, excess, cap_w, b, tau)
    shrink = bt.run(ret, excess, cap_w, b, tau, cov_method="ledoit_wolf")
    vr = bt.view_returns(ret, b["view"])
    q_est = pd.Series({d: 12 * vr.loc[:d].mean() if vr.loc[:d].size >= e["estimated_q"]["min_history_months"] else np.nan
                       for d in ret.index})
    estq = bt.run(ret, excess, cap_w, b, tau, q_series=q_est)

    weights = dict(base["weights"])
    weights["bl_shrinkage"] = shrink["weights"]["bl_momentum"]
    weights["bl_estimated_q"] = estq["weights"]["bl_momentum"]
    nets, stats = {}, {}
    for k, w in weights.items():
        net, to = bt.evaluate(w, ret, cost)
        nets[k] = net
        stats[k] = bt.summary(net, to, w, rf)
    ex_ret = {k: v - rf.loc[v.index] for k, v in nets.items()}
    tests = {k: bt.sharpe_test(ex_ret[k], ex_ret["market_cap"]) for k in weights if k != "market_cap"}

    held = base["views"].index
    view_ret = (base["views"] * ret.loc[held]).sum(axis=1)
    sub = {}
    for a, z in b["subperiods"]:
        s = view_ret.loc[a:z]
        sub[f"{a}-{z}"] = {"mean": float(s.mean() * 12), "t": bt.t_stat(s), "n": int(len(s))}

    grid = []
    for q in b["sensitivity"]["q"]:
        for c in b["sensitivity"]["confidence_multiplier"]:
            w = bt.run(ret, excess, cap_w, b, tau, q=q, conf=c)["weights"]["bl_momentum"]
            net, to = bt.evaluate(w, ret, cost)
            s = bt.summary(net, to, w, rf)
            grid.append({"q": q, "conf": c, "sharpe": s["sharpe"], "cagr": s["cagr"], "turnover": s["turnover"]})
    sharpe = {(g["q"], g["conf"]): g["sharpe"] for g in grid}
    qs, cs = b["sensitivity"]["q"], b["sensitivity"]["confidence_multiplier"]
    falls_q = all(sharpe[(qs[i + 1], c)] < sharpe[(qs[i], c)] for c in cs for i in range(len(qs) - 1))
    falls_c = all(sharpe[(q, cs[i + 1])] < sharpe[(q, cs[i])] for q in qs for i in range(len(cs) - 1))

    st = stats
    ext_claims = {
        "e1": bool(view_ret.mean() > 0 and bt.t_stat(view_ret) > 2),
        "e2": bool(tests["bl_momentum"]["p"] >= e["sharpe_test"]["alpha"]),
        "e3": bool(st["naive_mean_variance"]["avg_max_weight"] > st["bl_momentum"]["avg_max_weight"]),
        "e4": bool(falls_q and falls_c),
        "e5": bool(abs(st["bl_shrinkage"]["sharpe"] - st["bl_momentum"]["sharpe"]) < 0.05),
        "e6": bool(st["bl_estimated_q"]["sharpe"] > st["bl_momentum"]["sharpe"]),
    }
    q_used = estq["q"]
    return {
        "cap_w": cap_w, "nets": nets, "weights": weights, "view_ret": view_ret, "r2": base, "q_est_used": estq["q"],
        "results": {
            "first_held": str(held[0].date())[:7], "last_held": str(held[-1].date())[:7], "n_months": int(len(held)),
            "first_return": str(ret.index[0].date())[:7],
            "stats": stats, "sharpe_tests": tests,
            "view": {"mean": float(view_ret.mean() * 12), "vol": float(view_ret.std() * np.sqrt(12)),
                     "t": bt.t_stat(view_ret), "hit": float((view_ret > 0).mean()), "sub": sub},
            "sensitivity": grid, "sensitivity_falls_with_q": falls_q, "sensitivity_falls_with_conf": falls_c,
            "estimated_q": {"mean": float(q_used.mean()), "min": float(q_used.min()), "max": float(q_used.max()),
                            "share_negative": float((q_used < 0).mean()), "last": float(q_used.iloc[-1])},
            "long_only": {"r2_long_only_mean": float(base["r2_long_only"].mean()),
                          "r2_unconstrained_mean": float(base["r2_unconstrained"].mean()),
                          "r2_long_only_median": float(base["r2_long_only"].median()),
                          "span_resid_max": base["span_resid_max"]},
            "cost_drag_bl": float(cost * st["bl_momentum"]["turnover"] * 12),
            "claims": ext_claims,
        },
    }


def tables(res: dict) -> dict:
    t = {}
    ex_names = res["paper"]["countries"]
    t["table1"] = {"columns": ["Market", "Paper (%)", "Mine (%)", "Mine, rounded (%)"],
                   "rows": [{"Market": c, "Paper (%)": f"{res['paper']['pi_printed'][c] * 100:.1f}",
                             "Mine (%)": f"{res['paper']['pi'][c] * 100:.2f}",
                             "Mine, rounded (%)": f"{res['paper']['pi'][c] * 100:.1f}"} for c in ex_names]}
    rows = []
    labels = {"chart1a": "1A mean-variance from equal returns", "chart2a": "2A BL returns, one view",
              "chart2b": "2B BL weights, one view", "chart2c": "2C deviation, one view",
              "chart3a": "3A deviation, two views", "chart3b": "3B BL weights, two views",
              "chart5": "5 risk constraint", "chart6": "6 risk + budget", "chart7": "7 risk + budget + beta"}
    for k, v in res["paper"]["charts"].items():
        rows.append({"Chart": labels[k], "Bars compared": str(v["n_bars"]),
                     "Precision of known bars (pts)": f"{v['known_error'] * 100:.2f}",
                     "Tolerance (pts)": f"{v['tol'] * 100:.2f}", "Largest gap (pts)": f"{v['max_gap'] * 100:.2f}",
                     "Within tolerance": "yes" if v["ok"] else "no"})
    t["charts"] = {"columns": ["Chart", "Bars compared", "Precision of known bars (pts)", "Tolerance (pts)",
                               "Largest gap (pts)", "Within tolerance"], "rows": rows}
    c4 = res["paper"]["chart4"]
    cases = {"example_3": "Example 3 (5%, 3%)", "more_bullish_canada": "More bullish on Canada (5%, 4%)",
             "less_confident_germany": "Half as confident on Germany"}
    meas = res["paper"]["measured"]["chart4"]
    t["chart4"] = {"columns": ["Case", "Measured bars", "Against Sigma", "Against Sigma + M"],
                   "rows": [{"Case": cases[k],
                             "Measured bars": f"{meas['lambda_germany'][k]:.3f} / {meas['lambda_canada'][k]:.3f}",
                             "Against Sigma": "{:.3f} / {:.3f}".format(*c4["sigma"]["lam"][k]),
                             "Against Sigma + M": "{:.3f} / {:.3f}".format(*c4["sigma_plus_m"]["lam"][k])}
                            for k in cases]}
    cb = res["paper"]["chart1b"]
    rows = [{"Reading": f"Text rules, Germany spread {h['spread']:.0%}",
             "Shifts FRA / GER / UKG (pts)": " / ".join(f"{h['shifts'][c] * 100:+.2f}" for c in ("FRA", "GER", "UKG")),
             "Largest gap to Chart 1C bars (pts)": f"{h['gap_1c'] * 100:.2f}"} for h in cb["readings"].values()]
    lab = res["targets_labels"]
    rows.append({"Reading": "Chart 1B data labels",
                 "Shifts FRA / GER / UKG (pts)": f"{-lab['FRA'] * 100:+.2f} / {lab['GER'] * 100:+.2f} / {-lab['UKG'] * 100:+.2f}",
                 "Largest gap to Chart 1C bars (pts)": f"{cb['labels']['gap_1c'] * 100:.2f}"})
    rows.append({"Reading": "Chart 1B bars, measured",
                 "Shifts FRA / GER / UKG (pts)": " / ".join(f"{cb['measured_shift'][c] * 100:+.2f}" for c in ("FRA", "GER", "UKG")),
                 "Largest gap to Chart 1C bars (pts)": ""})
    t["chart1b"] = {"columns": ["Reading", "Shifts FRA / GER / UKG (pts)", "Largest gap to Chart 1C bars (pts)"],
                    "rows": rows}
    cons = res["paper"]["constrained"]
    t["constrained"] = {"columns": ["Market", "Chart 5 risk (%)", "Chart 6 + budget (%)", "Chart 7 + beta (%)"],
                        "rows": [{"Market": c, "Chart 5 risk (%)": f"{cons['chart5'][c] * 100:.1f}",
                                  "Chart 6 + budget (%)": f"{cons['chart6'][c] * 100:.1f}",
                                  "Chart 7 + beta (%)": f"{cons['chart7'][c] * 100:.1f}"} for c in ex_names]}
    s = res["backtest"]["stats"]
    tests = res["backtest"]["sharpe_tests"]
    rows = []
    for k in ["market_cap", "bl_momentum", "naive_mean_variance", "equal_weight", "bl_shrinkage", "bl_estimated_q"]:
        v = s[k]
        rows.append({"Strategy": NAMES[k], "CAGR": pct(v["cagr"]), "Volatility": pct(v["vol"]),
                     "Sharpe": f"{v['sharpe']:.2f}", "Max drawdown": pct(v["max_dd"]),
                     "Turnover / month": pct(v["turnover"]), "Avg largest weight": pct(v["avg_max_weight"], 0),
                     "Sharpe vs market, p": "" if k == "market_cap" else f"{tests[k]['p']:.2f}"})
    t["backtest"] = {"columns": ["Strategy", "CAGR", "Volatility", "Sharpe", "Max drawdown", "Turnover / month",
                                 "Avg largest weight", "Sharpe vs market, p"], "rows": rows}
    g = res["backtest"]["sensitivity"]
    confs = sorted({x["conf"] for x in g})
    t["sensitivity"] = {"columns": ["q"] + [f"confidence x{c:g}" for c in confs],
                        "rows": [{"q": f"{q:.0%}", **{f"confidence x{c:g}": f"{next(x['sharpe'] for x in g if x['q'] == q and x['conf'] == c):.2f}" for c in confs}}
                                 for q in sorted({x["q"] for x in g})]}
    return t


def claims_table(res: dict, cfg: dict, targets: dict) -> dict:
    rows = []
    for k, v in cfg["claims"].items():
        if k == "ext":
            continue
        rows.append({"Claim": k, "Paper": targets["claims"].get(v["paper"], v["paper"]) if v["paper"].startswith("p") else v["paper"],
                     "Test": v["test"], "Holds": "yes" if res["paper"]["claims"][k] else "no"})
    ext = [{"Claim": k, "Test": v["test"], "Holds": "yes" if res["backtest"]["claims"][k] else "no"}
           for k, v in cfg["claims"]["ext"].items()]
    return {"claims": {"columns": ["Claim", "Test", "Holds"], "rows": [{c: r[c] for c in ("Claim", "Test", "Holds")} for r in rows]},
            "claims_ext": {"columns": ["Claim", "Test", "Holds"], "rows": ext}}


def main() -> dict:
    cfg = load_config()
    from .config import load_targets
    targets = load_targets()
    rep = replicate.run()
    ex = rep.pop("example")
    md = market_data(cfg)
    btr = run_backtests(cfg, md, ex)
    wb = world_bank_check(cfg, btr["cap_w"])

    paper = {k: v for k, v in rep.items()}
    paper["countries"] = ex.names
    res = {"run_date": str(date.today()), "paper": paper, "backtest": btr["results"], "world_bank": wb,
           "data": {"first_price": str(md["total"].dropna().index[0].date()), "last_price": str(md["total"].index[-1].date()),
                    "first_return": str(md["ret"].index[0].date())[:7], "last_return": str(md["ret"].index[-1].date())[:7],
                    "n_returns": int(len(md["ret"])), "missing": int(md["ret"].isna().sum().sum()),
                    "ann_vol": {c: float(md["ret"][c].std() * np.sqrt(12)) for c in ex.names},
                    "ann_mean": {c: float(md["ret"][c].mean() * 12) for c in ex.names}}}
    res["data"]["ann_vol_min"] = min(res["data"]["ann_vol"].values())
    res["data"]["ann_vol_max"] = max(res["data"]["ann_vol"].values())
    pc, bc = paper["claims"], btr["results"]["claims"]
    res["prose"] = {"claims_n": len(pc), "claims_held": sum(pc.values()), "ext_n": len(bc), "ext_held": sum(bc.values()),
                    "charts_n": len(paper["charts"]) + 3, "bars_n": sum(len(vals) for ch in paper["measured"].values() for vals in ch.values()),
                    "chart1b_spread": paper["chart1b"]["matching_spread"][0] if paper["chart1b"]["matching_spread"] else None,
                    "max_chart_tol": max(v["tol"] for v in paper["charts"].values()),
                    "weight_known_error_max": max(v["known_error"] for k, v in paper["charts"].items()),
                    "us_weight_market": btr["results"]["stats"]["market_cap"]["avg_us_weight"]}
    hand = paper["chart1b"]["readings"]
    h4, h5 = hand[f"{min(cfg['replication']['chart1b_spreads']):.2f}"], hand[f"{max(cfg['replication']['chart1b_spreads']):.2f}"]
    roll = btr["r2"]["r2_long_only"].rolling(12).mean().dropna()
    qser = btr["q_est_used"]
    st = btr["results"]["stats"]
    res["prose"].update({
        "hand_low_spread": h4["spread"], "hand_high_spread": h5["spread"],
        "hand_low_gap_1c": h4["gap_1c"], "hand_high_gap_1c": h5["gap_1c"], "hand_low_gap_1b": h4["gap_1b"],
        "hand_high_gap_1b": h5["gap_1b"],
        "hand_low_fra_w": h4["weights"]["FRA"], "hand_high_fra_w": h5["weights"]["FRA"],
        "hand_low_ger_w": h4["weights"]["GER"], "hand_high_ger_w": h5["weights"]["GER"],
        "hand_low_shift_ger": h4["shifts"]["GER"], "hand_low_shift_fra": h4["shifts"]["FRA"],
        "hand_high_shift_ger": h5["shifts"]["GER"], "hand_high_shift_fra": h5["shifts"]["FRA"],
        "r2_roll_min": float(roll.min()), "r2_roll_min_year": int(roll.idxmin().year),
        "r2_roll_max": float(roll.max()), "r2_roll_max_year": int(roll.idxmax().year),
        "q_est_max_year": int(qser.idxmax().year), "q_est_end_year": int(qser.index[-1].year),
        "sharpe_shrink_diff": st["bl_shrinkage"]["sharpe"] - st["bl_momentum"]["sharpe"],
        "sharpe_estq_diff": st["bl_estimated_q"]["sharpe"] - st["bl_momentum"]["sharpe"],
        "sharpe_bl_gap": st["market_cap"]["sharpe"] - st["bl_momentum"]["sharpe"],
        "naive_dd_gap": st["market_cap"]["max_dd"] - st["naive_mean_variance"]["max_dd"],
        "years_backtest": btr["results"]["n_months"] / 12,
        "item7_cells": len(paper["item7"]["canada"]["q"]) * len(paper["item7"]["canada"]["m"]),
        "coef7_c_abs": abs(paper["constrained"]["coef7"][2]),
        "exact_max": max(paper["one_view"]["span_resid"], paper["two_views"]["span_resid"], paper["two_views"]["item6_gap"],
                         abs(paper["one_view"]["lam"] - paper["one_view"]["lam_formula"]),
                         max(abs(a - b) for a, b in zip(paper["two_views"]["lam"], paper["two_views"]["lam_formula"]))),
    })
    res["targets_labels"] = targets["chart1b"]["labels_unsigned"]
    res["tables"] = tables(res)
    del res["targets_labels"]
    res["tables"].update(claims_table(res, cfg, targets))
    figures.make_all({**res, "targets_chart1a": targets["chart1a"], "cost_bp": cfg["backtest"]["cost_bp"]}, btr, ex, md)
    out = path("reports/results.json")
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
    print(out)
    return res


if __name__ == "__main__":
    main()
