"""After the paper: Black-Litterman with a momentum view, run every month on seven country ETFs.

At each month-end t only data up to t is used: the covariance of the last 60 monthly excess returns, the cap
weights drifted from the paper's 1999 weights with each fund's price index, and a 12-1 momentum ranking. The
portfolio is held over month t+1 and pays 10 bp per dollar traded."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from . import model


def monthly_returns(total: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    return total.pct_change().loc[first:last]


def risk_free(tb3: pd.Series, index: pd.DatetimeIndex, lag: int) -> pd.Series:
    """Monthly rate earned in month t: the TB3MS yield published for month t - lag, in decimals a month."""
    return (tb3.shift(lag) / 1200).reindex(index)


def drifted_cap_weights(w0: np.ndarray, price: pd.DataFrame, anchor: str) -> pd.DataFrame:
    """The paper's December 1999 weights, moved each month with the price (not total-return) index."""
    rel = price / price.loc[anchor].iloc[0]
    w = rel * w0
    return w.div(w.sum(axis=1), axis=0)


def momentum_view(ret: pd.DataFrame, t: int, vcfg: dict) -> np.ndarray:
    """Long the two best and short the two worst markets on the return from t-11 to t-1 (month t skipped)."""
    past = (1 + ret.iloc[t - vcfg["lookback"] + vcfg["skip"]:t - vcfg["skip"] + 1]).prod() - 1
    order = past.sort_values().index
    p = pd.Series(0.0, index=ret.columns)
    p[order[-vcfg["n_long"]:]] = vcfg["side_weight"]
    p[order[:vcfg["n_short"]]] = -vcfg["side_weight"]
    return p.to_numpy()


def view_returns(ret: pd.DataFrame, vcfg: dict) -> pd.Series:
    """Realised return of every month's view portfolio over the following month, as far back as the data allows."""
    out = {}
    for t in range(vcfg["lookback"] - 1, len(ret) - 1):
        out[ret.index[t + 1]] = momentum_view(ret, t, vcfg) @ ret.iloc[t + 1].to_numpy()
    return pd.Series(out)


def run(ret: pd.DataFrame, excess: pd.DataFrame, cap_w: pd.DataFrame, bcfg: dict, tau: float, q=None, conf=None,
        cov_method: str = "sample", q_series: pd.Series | None = None) -> dict:
    """Walk forward from the first decision month. Returns weights per strategy, the views and diagnostics."""
    q = bcfg["q"] if q is None else q
    conf = bcfg["confidence_multiplier"] if conf is None else conf
    delta, win = bcfg["delta"], bcfg["window_months"]
    dates = ret.index
    start = dates.get_loc(pd.Period(bcfg["first_decision"], "M").end_time.normalize())
    names = ["market_cap", "bl_momentum", "naive_mean_variance", "equal_weight"]
    W = {k: [] for k in names}
    views, held, r2_lo, r2_un, span, qs = [], [], [], [], [], []
    for t in range(start, len(dates) - 1):
        window = excess.iloc[t - win + 1:t + 1]
        if cov_method == "ledoit_wolf":
            S = model.ledoit_wolf_identity(window.to_numpy()) * 12
        else:
            S = window.cov().to_numpy() * 12
        w_mkt = cap_w.loc[dates[t]].to_numpy()
        pi = model.implied_returns(S, w_mkt, delta)
        p = momentum_view(ret, t, bcfg["view"])
        q_t = q if q_series is None else float(q_series.loc[dates[t]])
        bl = model.black_litterman(pi, S, p, q_t, tau, delta, w_mkt, confidence=conf)
        w_bl = model.long_only(bl["mu"], S, delta)
        W["market_cap"].append(w_mkt)
        W["bl_momentum"].append(w_bl)
        W["naive_mean_variance"].append(model.long_only(window.mean().to_numpy() * 12, S, delta))
        W["equal_weight"].append(np.full(len(w_mkt), 1 / len(w_mkt)))
        views.append(p)
        held.append(dates[t + 1])
        qs.append(q_t)
        span.append(bl["span_resid"])
        r2_lo.append(projection_r2(w_bl - w_mkt, p))
        r2_un.append(projection_r2(bl["w"] - w_mkt, p))
    cols = ret.columns
    return {"weights": {k: pd.DataFrame(v, index=held, columns=cols) for k, v in W.items()},
            "views": pd.DataFrame(views, index=held, columns=cols),
            "q": pd.Series(qs, index=held),
            "span_resid_max": float(max(span)),
            "r2_long_only": pd.Series(r2_lo, index=held), "r2_unconstrained": pd.Series(r2_un, index=held)}


def projection_r2(active: np.ndarray, p: np.ndarray) -> float:
    """Share of the active weights' squared length explained by the view portfolio."""
    tot = active @ active
    if tot < 1e-16:
        return 1.0
    fit = (active @ p) / (p @ p) * p
    return float(1 - (active - fit) @ (active - fit) / tot)


def evaluate(w: pd.DataFrame, ret: pd.DataFrame, cost: float) -> tuple[pd.Series, pd.Series]:
    """Net monthly returns and turnover. Turnover is measured against where last month's weights drifted to."""
    r_next = ret.loc[w.index]
    gross = (w * r_next).sum(axis=1)
    drifted = (w * (1 + r_next)).div(1 + gross, axis=0).shift(1)
    turnover = (w - drifted).abs().sum(axis=1)
    turnover.iloc[0] = 1.0
    return gross - cost * turnover, turnover


def summary(net: pd.Series, turnover: pd.Series, w: pd.DataFrame, rf: pd.Series) -> dict:
    ex = net - rf.loc[net.index]
    wealth = (1 + net).cumprod()
    years = len(net) / 12
    return {"cagr": float(wealth.iloc[-1] ** (1 / years) - 1),
            "vol": float(net.std() * np.sqrt(12)),
            "sharpe": float(ex.mean() / ex.std() * np.sqrt(12)),
            "max_dd": float((wealth / wealth.cummax() - 1).min()),
            "turnover": float(turnover.iloc[1:].mean()),
            "avg_max_weight": float(w.max(axis=1).mean()),
            "avg_us_weight": float(w["USA"].mean())}


def sharpe_test(ex_a: pd.Series, ex_b: pd.Series) -> dict:
    """Jobson and Korkie (1981) test of equal Sharpe ratios with Memmel's (2003) correction, two-sided.

    z = (SR_a - SR_b) / sqrt(V), V = [2 - 2 rho + (SR_a^2 + SR_b^2 - 2 SR_a SR_b rho^2) / 2] / T, monthly ratios."""
    a, b = ex_a.to_numpy(), ex_b.to_numpy()
    T = len(a)
    sa, sb = a.mean() / a.std(ddof=1), b.mean() / b.std(ddof=1)
    rho = np.corrcoef(a, b)[0, 1]
    V = (2 - 2 * rho + 0.5 * (sa ** 2 + sb ** 2 - 2 * sa * sb * rho ** 2)) / T
    z = (sa - sb) / np.sqrt(V)
    return {"diff_annual": float((sa - sb) * np.sqrt(12)), "z": float(z), "p": float(2 * st.norm.sf(abs(z))),
            "rho": float(rho), "T": T}


def t_stat(x: pd.Series) -> float:
    return float(x.mean() / x.std() * np.sqrt(len(x)))
