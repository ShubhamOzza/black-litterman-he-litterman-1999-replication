"""Every exhibit of the paper rebuilt from Tables 1 and 2, compared with the printed numbers and the measured bars."""
from __future__ import annotations

import numpy as np

from . import model
from .config import load_charts, load_config, load_targets


class Example:
    """The paper's seven-country example: inputs, views and all the portfolios the charts show."""

    def __init__(self, cfg: dict | None = None, targets: dict | None = None):
        self.cfg = cfg or load_config()
        self.t = targets or load_targets()
        t1 = self.t["table1"]
        self.names = self.t["countries"]
        self.vol = np.array(t1["volatility"])
        self.w_eq = np.array(t1["weight"])
        self.pi_printed = np.array(t1["equilibrium_return"])
        self.corr = model.correlation_from_lower(self.t["table2"]["lower"])
        self.cov = model.covariance(self.vol, self.corr)
        self.delta = self.t["delta"]["value"]
        self.tau = self.cfg["model"]["tau"]
        self.pi = model.implied_returns(self.cov, self.w_eq, self.delta)
        self.i = {c: k for k, c in enumerate(self.names)}
        v1, v2 = self.t["view1"], self.t["view2"]
        self.p1 = self._view(v1)
        self.p2 = self._view(v2)
        self.P = np.vstack([self.p1, self.p2])
        self.q1, self.q2 = v1["q"], v2["q"]

    def _view(self, v: dict) -> np.ndarray:
        p = np.zeros(len(self.names))
        p[self.i[v["long"]]] = 1.0
        shorts = [self.i[s] for s in v["short"]]
        w = self.w_eq[shorts] / self.w_eq[shorts].sum()
        p[shorts] = -w
        return p

    def bl(self, P, Q, confidence=1.0, against="sigma") -> dict:
        return model.black_litterman(self.pi, self.cov, P, Q, self.tau, self.delta, self.w_eq, confidence, against=against)

    def series(self, x: np.ndarray) -> dict:
        return {c: float(v) for c, v in zip(self.names, x)}

    # ---------- Charts 1A to 1C
    def chart1a(self) -> dict:
        c = self.t["chart1a"]
        mu_eq = np.full(len(self.names), c["equal_return"])
        mu_sh = mu_eq.copy()
        mu_sh[self.i["GER"]] += c["shift"]
        mu_sh[[self.i["FRA"], self.i["UKG"]]] -= c["shift"]
        return {"equal_returns": model.mv_weights(mu_eq, self.cov, self.delta),
                "shifted_for_europe": model.mv_weights(mu_sh, self.cov, self.delta)}

    def hand_view(self, spread: float) -> np.ndarray:
        """The three rules of p.4, solved exactly for the shifts of France, Germany and the UK."""
        iF, iG, iU = self.i["FRA"], self.i["GER"], self.i["UKG"]
        fr = self.w_eq[iF] / (self.w_eq[iF] + self.w_eq[iU])
        eq_spread = self.pi[iG] - fr * self.pi[iF] - (1 - fr) * self.pi[iU]
        A = np.array([[-fr, 1, -(1 - fr)],                               # rule 1: the Germany spread
                      [self.w_eq[iF], self.w_eq[iG], self.w_eq[iU]],     # rule 2: Europe's cap-weighted sum unchanged
                      [1, 0, -1]])                                       # rule 3: France minus UK unchanged
        s = np.linalg.solve(A, [spread - eq_spread, 0, 0])
        mu = self.pi.copy()
        mu[[iF, iG, iU]] += s
        return mu

    def equilibrium_spread(self) -> float:
        iF, iG, iU = self.i["FRA"], self.i["GER"], self.i["UKG"]
        fr = self.w_eq[iF] / (self.w_eq[iF] + self.w_eq[iU])
        return float(self.pi[iG] - fr * self.pi[iF] - (1 - fr) * self.pi[iU])

    # ---------- Charts 5 to 7
    def constrained(self) -> dict:
        two = self.bl(self.P, [self.q1, self.q2])
        mu, w_star = two["mu"], two["w"]
        sigma = self.t["chart5"]["risk_target"]
        w_mv = model.min_variance(self.cov)
        ones = np.ones(len(self.names))
        beta_g = self.cov @ self.w_eq / (self.w_eq @ self.cov @ self.w_eq)
        budget = {"type": "eq", "fun": lambda w: w.sum() - 1}
        beta_one = {"type": "eq", "fun": lambda w: w @ beta_g - 1}
        c5 = model.risk_scaled(w_star, self.cov, sigma)
        c6, ab = model.combination([w_star, w_mv], [(ones, 1.0)], self.cov, sigma, mu)
        c7, abc = model.combination([w_star, w_mv, self.w_eq], [(ones, 1.0), (beta_g, 1.0)], self.cov, sigma, mu)
        o5 = model.optimise(mu, self.cov, sigma, self.w_eq)
        o6 = model.optimise(mu, self.cov, sigma, self.w_eq, [budget])
        o7 = model.optimise(mu, self.cov, sigma, self.w_eq, [budget, beta_one])
        return {"w_star": w_star, "mu": mu, "w_mv": w_mv, "sigma": sigma,
                "chart5": c5, "chart6": c6, "chart7": c7, "coef6": ab, "coef7": abc,
                "opt": {"chart5": o5, "chart6": o6, "chart7": o7},
                "gap": {k: float(np.abs(v - {"chart5": c5, "chart6": c6, "chart7": c7}[k]).max())
                        for k, v in {"chart5": o5, "chart6": o6, "chart7": o7}.items()}}

    # ---------- Chart 4 and Appendix B item 7
    def chart4(self, against="sigma") -> dict:
        f = self.cfg["model"]["less_confident_factor"]
        q4 = self.t["chart4"]["q_canada_more_bullish"]
        return {"example_3": self.bl(self.P, [self.q1, self.q2], against=against)["lam"],
                "more_bullish_canada": self.bl(self.P, [self.q1, q4], against=against)["lam"],
                "less_confident_germany": self.bl(self.P, [self.q1, q4], confidence=np.array([f, 1.0]),
                                                  against=against)["lam"]}

    def item7_grid(self) -> dict:
        g = self.cfg["replication"]["item7_grid"]
        qs = np.round(np.arange(g["q"]["start"], g["q"]["stop"] + 1e-12, g["q"]["step"]), 10)
        ms = np.array(g["confidence_multiplier"], dtype=float)
        out = {}
        base_q, rows = [self.q1, self.q2], [self.p1, self.p2]
        for k, name in enumerate(["germany", "canada"]):
            other = 1 - k
            mu_old = self.bl(rows[other], base_q[other])["mu"]
            implied = float(rows[k] @ mu_old)
            lam = np.empty((len(ms), len(qs)))
            for a, m in enumerate(ms):
                for b, q in enumerate(qs):
                    Q = list(base_q)
                    Q[k] = q
                    conf = np.ones(2)
                    conf[k] = m
                    lam[a, b] = self.bl(self.P, Q, confidence=conf)["lam"][k]
            sign_ok = np.sign(lam) == np.sign(qs - implied)[None, :]
            inc_q = bool(np.all(np.diff(lam, axis=1) > 0))
            away = np.abs(qs - implied) > 1e-4
            inc_conf = bool(np.all(np.diff(np.abs(lam[:, away]), axis=0) > 0))
            out[name] = {"implied_q": implied, "lam": lam, "q": qs, "m": ms, "sign_ok": bool(sign_ok.all()),
                         "increasing_in_q": inc_q, "abs_increasing_in_confidence": inc_conf}
        return out


def _compare(rep: dict, meas: dict) -> float:
    return max(abs(rep[s][c] - meas[s][c]) for s in meas for c in meas[s])


def charts(ex: Example) -> dict:
    """Replicated values for every chart, in the same layout as paper/chart_values.json."""
    one = ex.bl(ex.p1, ex.q1)
    two = ex.bl(ex.P, [ex.q1, ex.q2])
    c1a = ex.chart1a()
    con = ex.constrained()
    s = ex.series
    out = {
        "chart1a": {k: s(v) for k, v in c1a.items()},
        "chart2a": {"equilibrium_returns": s(ex.pi), "bl_returns": s(one["mu"])},
        "chart2b": {"equilibrium_weights": s(ex.w_eq), "optimal_weights": s(one["w"])},
        "chart2c": {"deviation": s(one["w"] - ex.w_eq)},
        "chart3a": {"view_germany": s(ex.p1), "view_canada": s(ex.p2), "deviation": s(two["w"] - ex.w_eq)},
        "chart3b": {"equilibrium_weights": s(ex.w_eq), "optimal_weights": s(two["w"])},
    }
    for k in ("chart5", "chart6", "chart7"):
        out[k] = {"equilibrium_weights": s(ex.w_eq), "constrained_weights": s(con[k]), "deviation": s(con[k] - ex.w_eq)}
    return out


KNOWN = {"equilibrium_returns": ["equilibrium_returns"], "equilibrium_weights": ["equilibrium_weights"],
         "view_portfolios": ["view_germany", "view_canada"]}


def known_error(chart: str, meas: dict, rep: dict, ex: Example, rule: dict) -> float:
    kind = rule["known_bars"][chart]
    if kind == "quoted":
        q = ex.t["chart1a"]["quoted"]
        v = meas["chart1a"]["values"]
        return max(abs(v["equal_returns"]["AUL"] - q["AUL_equal"]), abs(v["equal_returns"]["GER"] - q["GER_equal"]),
                   abs(v["shifted_for_europe"]["FRA"] - q["FRA_shifted"]))
    if kind.startswith("chart"):
        return known_error(kind, meas, rep, ex, rule)
    series = KNOWN[kind]
    truth = {"equilibrium_returns": ex.series(ex.pi), "equilibrium_weights": ex.series(ex.w_eq),
             "view_germany": ex.series(ex.p1), "view_canada": ex.series(ex.p2)}
    return max(abs(meas[chart]["values"][sr][c] - truth[sr][c]) for sr in series for c in truth[sr])


def run() -> dict:
    cfg, t = load_config(), load_targets()
    meas = load_charts()
    ex = Example(cfg, t)
    r = cfg["replication"]
    rule = r["chart_tolerance"]
    rep = charts(ex)
    one = ex.bl(ex.p1, ex.q1)
    two = ex.bl(ex.P, [ex.q1, ex.q2])
    con = ex.constrained()
    grid = ex.item7_grid()

    # ---------- the measured charts
    comp = {}
    for chart, values in rep.items():
        err = known_error(chart, meas, rep, ex, rule)
        tol = max(rule["multiple"] * err, rule["floor"])
        m = meas[chart]["values"]
        unknown = {sr: m[sr] for sr in m if not (sr in KNOWN.get(rule["known_bars"][chart], []))}
        gap = _compare(values, unknown) if unknown else 0.0
        comp[chart] = {"known_error": err, "tol": tol, "max_gap": gap, "ok": gap <= tol,
                       "n_bars": sum(len(v) for v in unknown.values())}

    # Chart 1B and 1C: which reading of the hand-made view did the paper draw?
    tol1b = max(rule["multiple"] * known_error("chart1b", meas, rep, ex, rule), rule["floor"])
    tol1c = max(rule["multiple"] * known_error("chart1c", meas, rep, ex, rule), rule["floor"])
    hand = {}
    for spread in r["chart1b_spreads"]:
        mu = ex.hand_view(spread)
        w = model.mv_weights(mu, ex.cov, ex.delta)
        g1b = max(abs(mu[ex.i[c]] - meas["chart1b"]["values"]["shifted_returns"][c]) for c in ex.names)
        g1c = max(abs(w[ex.i[c]] - meas["chart1c"]["values"]["shifted_weights"][c]) for c in ex.names)
        hand[f"{spread:.2f}"] = {"spread": spread, "shifts": {c: float(mu[ex.i[c]] - ex.pi[ex.i[c]]) for c in ("FRA", "GER", "UKG")},
                                 "weights": ex.series(w), "gap_1b": g1b, "gap_1c": g1c, "ok": g1b <= tol1b and g1c <= tol1c}
    lab = ex.t["chart1b"]["labels_unsigned"]
    mu_lab = ex.pi.copy()
    for c, sign in (("FRA", -1), ("GER", 1), ("UKG", -1)):
        mu_lab[ex.i[c]] += sign * lab[c]
    w_lab = model.mv_weights(mu_lab, ex.cov, ex.delta)
    measured_shift = {c: meas["chart1b"]["values"]["shifted_returns"][c] - meas["chart1b"]["values"]["equilibrium_returns"][c]
                      for c in ("FRA", "GER", "UKG")}
    chart1b = {"tol_1b": tol1b, "tol_1c": tol1c, "readings": hand, "equilibrium_spread": ex.equilibrium_spread(),
               "labels": {"weights": ex.series(w_lab),
                          "gap_1c": max(abs(w_lab[ex.i[c]] - meas["chart1c"]["values"]["shifted_weights"][c]) for c in ex.names)},
               "measured_shift": measured_shift,
               "measured_spread": float(meas["chart1b"]["values"]["shifted_returns"]["GER"]
                                        - (ex.w_eq[ex.i["FRA"]] * meas["chart1b"]["values"]["shifted_returns"]["FRA"]
                                           + ex.w_eq[ex.i["UKG"]] * meas["chart1b"]["values"]["shifted_returns"]["UKG"])
                                        / (ex.w_eq[ex.i["FRA"]] + ex.w_eq[ex.i["UKG"]])),
               "matching_spread": [h["spread"] for h in hand.values() if h["ok"]]}

    # Chart 4: Sigma against Sigma + M
    c4 = {}
    for against in ("sigma", "sigma_plus_m"):
        lam = ex.chart4(against)
        gaps = [abs(lam[case][j] - meas["chart4"]["values"][name][case])
                for case in lam for j, name in enumerate(["lambda_germany", "lambda_canada"])]
        c4[against] = {"lam": {case: [float(x) for x in v] for case, v in lam.items()}, "max_gap": float(max(gaps))}
    c4["tol"] = r["chart4_tol"] if "chart4_tol" in r else rule["chart4_tol"]

    # Appendix B item 6: add the Canada view to the Germany view
    om2 = model.view_omega(ex.p2, ex.cov, ex.tau)[0, 0]
    lam6 = model.add_view(one["lam"], one["mu"], ex.p1, one["omega"], ex.p2, ex.q2, om2, ex.cov, ex.tau, ex.delta)

    # ---------- Table 1 and the quoted weights
    c1a = ex.chart1a()
    q = t["chart1a"]["quoted"]
    quoted = {"AUL_equal": float(c1a["equal_returns"][ex.i["AUL"]]), "GER_equal": float(c1a["equal_returns"][ex.i["GER"]]),
              "FRA_shifted": float(c1a["shifted_for_europe"][ex.i["FRA"]])}
    quoted_gap = max(abs(quoted[k] - q[k]) for k in q)
    table1_match = int(np.sum(np.round(ex.pi, r["table1_decimals"]) == np.round(ex.pi_printed, r["table1_decimals"])))

    exact = r["exact_tol"]
    no_view = [ex.i[c] for c in ("AUL", "CAN", "JAP", "USA")]
    dev5 = con["chart5"] - ex.w_eq
    hand_text = hand[f"{t['chart1b']['view_spread']:.2f}"]
    matched = [h for h in hand.values() if h["ok"]]
    hand_used = matched[0] if matched else hand_text
    moved = max(abs(hand_used["weights"][c] - ex.w_eq[ex.i[c]]) for c in ("AUL", "CAN", "JAP", "USA"))
    view_return = {"equilibrium": float(ex.p1 @ ex.pi), "bl": float(ex.p1 @ one["mu"]), "view": ex.q1}

    claims = {
        "c1": one["span_resid"] < exact and bool(np.all(np.abs(one["w"][no_view] - ex.w_eq[no_view]) < exact)),
        "c2": two["span_resid"] < exact,
        "c3": float(max(np.abs(one["lam"] - one["lam_formula"]).max(), np.abs(two["lam"] - two["lam_formula"]).max())) < exact,
        "c4": float(np.abs(lam6 - two["lam"]).max()) < exact,
        "c5": grid["germany"]["sign_ok"] and grid["canada"]["sign_ok"],
        "c6": grid["germany"]["increasing_in_q"] and grid["canada"]["increasing_in_q"],
        "c7": grid["germany"]["abs_increasing_in_confidence"] and grid["canada"]["abs_increasing_in_confidence"],
        "c8": c4["sigma"]["lam"]["more_bullish_canada"][1] > c4["sigma"]["lam"]["example_3"][1]
              and c4["sigma"]["lam"]["less_confident_germany"][0] < c4["sigma"]["lam"]["more_bullish_canada"][0],
        "c9": moved > 0.01,
        "c10": view_return["equilibrium"] < view_return["bl"] < view_return["view"],
        "c11": bool(one["mu"][ex.i["FRA"]] > ex.pi[ex.i["FRA"]] and one["mu"][ex.i["UKG"]] > ex.pi[ex.i["UKG"]]),
        "c12": con["gap"]["chart5"] < r["optimiser_tol"] and max(abs(dev5[ex.i["AUL"]]), abs(dev5[ex.i["JAP"]])) > 0.001,
        "c13": con["gap"]["chart6"] < r["optimiser_tol"],
        "c14": con["gap"]["chart7"] < r["optimiser_tol"],
        "c15": table1_match == len(ex.names) and quoted_gap <= r["quoted_tol"],
        "c16": all(v["ok"] for v in comp.values()),
        "c17": c4["sigma"]["max_gap"] <= c4["tol"] and c4["sigma_plus_m"]["max_gap"] > c4["tol"],
        "c18": bool(matched),
    }
    claims = {k: bool(v) for k, v in claims.items()}

    return {
        "example": ex,
        "pi": ex.series(ex.pi), "pi_printed": ex.series(ex.pi_printed), "table1_match": table1_match,
        "min_eigenvalue": float(np.linalg.eigvalsh(ex.cov).min()),
        "chart1a": {k: ex.series(v) for k, v in c1a.items()}, "quoted": quoted, "quoted_gap": float(quoted_gap),
        "chart1b": chart1b,
        "one_view": {"mu": ex.series(one["mu"]), "w": ex.series(one["w"]), "lam": float(one["lam"][0]),
                     "lam_formula": float(one["lam_formula"][0]), "span_resid": one["span_resid"],
                     "view_return": view_return},
        "two_views": {"mu": ex.series(two["mu"]), "w": ex.series(two["w"]), "lam": [float(x) for x in two["lam"]],
                      "lam_formula": [float(x) for x in two["lam_formula"]], "span_resid": two["span_resid"],
                      "lam_item6": [float(x) for x in lam6],
                      "item6_gap": float(np.abs(lam6 - two["lam"]).max()),
                      "implied_canada_spread": float(ex.p2 @ ex.pi)},
        "chart4": c4,
        "item7": {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in grid.items()},
        "constrained": {"sigma": con["sigma"], "w_mv": ex.series(con["w_mv"]),
                        "chart5": ex.series(con["chart5"]), "chart6": ex.series(con["chart6"]), "chart7": ex.series(con["chart7"]),
                        "coef6": [float(x) for x in con["coef6"]], "coef7": [float(x) for x in con["coef7"]],
                        "optimiser_gap": con["gap"],
                        "vol": {k: float(np.sqrt(con[k] @ ex.cov @ con[k])) for k in ("chart5", "chart6", "chart7")},
                        "sum": {k: float(con[k].sum()) for k in ("chart5", "chart6", "chart7")},
                        "beta": {k: model.beta(con[k], ex.cov, ex.w_eq) for k in ("chart5", "chart6", "chart7")}},
        "charts": comp, "replicated": rep, "measured": {k: v["values"] for k, v in meas.items() if k.startswith("chart")},
        "claims": claims,
    }
