import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from hl99 import backtest as bt
from hl99 import model, replicate
from hl99.config import ROOT, load_charts, load_config, load_targets

PY = sys.executable
RESULTS = ROOT / "reports" / "results.json"
need_results = pytest.mark.skipif(not RESULTS.exists(), reason="run python -m hl99.run_all first")


@pytest.fixture(scope="module")
def ex():
    return replicate.Example()


# ---------- inputs
def test_inputs_are_a_valid_covariance(ex):
    assert np.isclose(ex.w_eq.sum(), 1.0)
    assert np.allclose(ex.corr, ex.corr.T) and np.allclose(np.diag(ex.corr), 1)
    assert np.linalg.eigvalsh(ex.cov).min() > 0


def test_table1_reverse_optimisation(ex):
    assert np.array_equal(np.round(ex.pi, 3), np.round(ex.pi_printed, 3))


# ---------- the posterior
def test_no_view_gives_back_the_market(ex):
    p = ex.p1
    q_implied = float(p @ ex.pi)
    out = ex.bl(p, q_implied)
    assert np.allclose(out["mu"], ex.pi) and np.allclose(out["w"], ex.w_eq)
    assert abs(out["lam"][0]) < 1e-12


def test_tau_cancels_under_the_paper_confidence_rule(ex):
    a = model.black_litterman(ex.pi, ex.cov, ex.P, [0.05, 0.03], 0.05, ex.delta, ex.w_eq)
    b = model.black_litterman(ex.pi, ex.cov, ex.P, [0.05, 0.03], 0.5, ex.delta, ex.w_eq)
    assert np.allclose(a["mu"], b["mu"]) and np.allclose(a["lam"], b["lam"])


def test_deviation_is_only_the_views_and_formulas_agree(ex):
    two = ex.bl(ex.P, [0.05, 0.03])
    assert two["span_resid"] < 1e-12
    assert np.allclose(two["lam"], two["lam_formula"], atol=1e-12)


def test_item6_update_equals_direct_two_view_solution(ex):
    one = ex.bl(ex.p1, 0.05)
    two = ex.bl(ex.P, [0.05, 0.03])
    om2 = model.view_omega(ex.p2, ex.cov, ex.tau)[0, 0]
    lam = model.add_view(one["lam"], one["mu"], ex.p1, one["omega"], ex.p2, 0.03, om2, ex.cov, ex.tau, ex.delta)
    assert np.allclose(lam, two["lam"], atol=1e-12)


# ---------- Appendix C
def test_constrained_closed_forms_bind_their_constraints(ex):
    c = ex.constrained()
    for k in ("chart5", "chart6", "chart7"):
        assert np.isclose(np.sqrt(c[k] @ ex.cov @ c[k]), c["sigma"])
        assert c["gap"][k] < 1e-6
    assert np.isclose(c["chart6"].sum(), 1) and np.isclose(c["chart7"].sum(), 1)
    assert np.isclose(model.beta(c["chart7"], ex.cov, ex.w_eq), 1)


# ---------- the chart digitizer
def test_measured_known_bars_are_close_to_their_values(ex):
    m = load_charts()
    w = dict(zip(ex.names, ex.w_eq))
    for ch in ("chart2b", "chart3b", "chart5", "chart6", "chart7"):
        assert max(abs(m[ch]["values"]["equilibrium_weights"][c] - w[c]) for c in ex.names) < 0.005
    q = load_targets()["chart1a"]["quoted"]
    assert abs(m["chart1a"]["values"]["equal_returns"]["AUL"] - q["AUL_equal"]) < 0.005


def test_digitizer_reproduces_the_committed_values():
    pdf = ROOT / load_config()["paper"]["pdf_file"]
    if not pdf.exists():
        pytest.skip("paper PDF not present (not redistributed)")
    sys.path.insert(0, str(ROOT / "tools"))
    import digitize_charts as dc
    import pymupdf
    doc = pymupdf.open(pdf)
    m = load_charts()
    for ch in dc.CHARTS:
        assert dc.read_chart(doc, ch)["values"] == m[ch]["values"]


# ---------- the backtest
def test_momentum_view_skips_the_latest_month():
    idx = pd.date_range("2000-01-31", periods=14, freq="ME")
    ret = pd.DataFrame(0.0, index=idx, columns=list("ABCDEFG"))
    ret.iloc[12, 0] = 0.5                       # a huge return in month t must not enter the ranking at t
    ret.iloc[5, 1] = 0.3
    ret.iloc[5, 2] = -0.3
    p = bt.momentum_view(ret, 12, load_config()["backtest"]["view"])
    assert p[1] > 0 and p[2] < 0 and p[0] <= 0.5
    assert np.isclose(p.sum(), 0)


def test_no_look_ahead_in_the_walk_forward():
    cfg = load_config()["backtest"]
    rng = np.random.default_rng(0)
    idx = pd.date_range("1996-04-30", periods=100, freq="ME")
    ret = pd.DataFrame(rng.normal(0.007, 0.05, (100, 7)), index=idx, columns=list("ABCDEFG"))
    cap = pd.DataFrame(1 / 7, index=idx, columns=ret.columns)
    b = {**cfg, "first_decision": "2001-03"}
    w1 = bt.run(ret, ret, cap, b, 0.05)["weights"]["bl_momentum"]
    ret2 = ret.copy()
    ret2.iloc[90:] *= 3
    w2 = bt.run(ret2, ret2, cap, b, 0.05)["weights"]["bl_momentum"]
    before = w1.index <= idx[90]                 # held in month <= 90 means decided at month <= 89
    assert np.allclose(w1[before], w2[before])
    assert not np.allclose(w1[~before], w2[~before])


def test_sharpe_test_is_zero_for_identical_series_and_symmetric():
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(0.01, 0.04, 300))
    b = pd.Series(rng.normal(0.005, 0.04, 300))
    assert bt.sharpe_test(a, a)["z"] == 0 or np.isnan(bt.sharpe_test(a, a)["z"])
    assert np.isclose(bt.sharpe_test(a, b)["z"], -bt.sharpe_test(b, a)["z"])


def test_ledoit_wolf_is_between_sample_and_target():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 7))
    S = np.cov(X.T, bias=True)
    L = model.ledoit_wolf_identity(X)
    assert np.linalg.eigvalsh(L).min() >= np.linalg.eigvalsh(S).min() - 1e-12
    assert np.isclose(np.trace(L), np.trace(S))


# ---------- the sync checks
@need_results
def test_results_have_every_registered_claim():
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    cfg = load_config()
    assert set(res["paper"]["claims"]) == {k for k in cfg["claims"] if k != "ext"}
    assert set(res["backtest"]["claims"]) == set(cfg["claims"]["ext"])


@need_results
def test_rendered_documents_are_up_to_date():
    out = subprocess.run([PY, str(ROOT / "tools" / "render.py"), "--check"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


@need_results
def test_notebook_text_is_up_to_date():
    out = subprocess.run([PY, str(ROOT / "tools" / "make_notebook.py"), "--check"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
