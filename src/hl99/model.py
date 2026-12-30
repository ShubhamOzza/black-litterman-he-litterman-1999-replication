"""The Black-Litterman maths of the paper: Appendix A inputs, Appendix B posterior and view weights, Appendix C
portfolios. Every function takes plain numpy arrays, so the same code serves the 1999 example and the backtest."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


# ---------- Appendix A: the inputs
def correlation_from_lower(lower: list[list[float]]) -> np.ndarray:
    """Full correlation matrix from the lower triangle printed in Table 2 (row i holds the i entries left of the diagonal)."""
    n = len(lower) + 1
    corr = np.eye(n)
    for i, row in enumerate(lower, start=1):
        corr[i, :i] = row
        corr[:i, i] = row
    return corr


def covariance(vol: np.ndarray, corr: np.ndarray) -> np.ndarray:
    return np.outer(vol, vol) * corr


# ---------- reverse optimisation and plain mean-variance
def implied_returns(cov: np.ndarray, w_mkt: np.ndarray, delta: float) -> np.ndarray:
    """Pi = delta Sigma w_eq (Appendix B item 2): the returns that make the market portfolio optimal."""
    return delta * cov @ w_mkt


def mv_weights(mu: np.ndarray, cov: np.ndarray, delta: float) -> np.ndarray:
    """Unconstrained maximiser of w'mu - (delta/2) w' Sigma w (Appendix C item 1)."""
    return np.linalg.solve(cov, mu) / delta


# ---------- Appendix B: views and the posterior
def view_omega(P: np.ndarray, cov: np.ndarray, tau: float, confidence: np.ndarray | float = 1.0) -> np.ndarray:
    """The paper's confidence rule omega_k / tau = p_k' Sigma p_k (p.6 footnote 6), divided by a confidence multiplier."""
    P = np.atleast_2d(P)
    conf = np.broadcast_to(np.asarray(confidence, dtype=float), (P.shape[0],))
    return np.diag(tau * np.einsum("ij,jk,ik->i", P, cov, P) / conf)


def posterior(pi: np.ndarray, cov: np.ndarray, P, Q, omega: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Appendix B item 4: the Black-Litterman mean, and M, the covariance of that mean."""
    P, Q = np.atleast_2d(P), np.atleast_1d(Q)
    prior_prec = np.linalg.inv(tau * cov)
    om_inv = np.linalg.inv(omega)
    M = np.linalg.inv(prior_prec + P.T @ om_inv @ P)
    return M @ (prior_prec @ pi + P.T @ om_inv @ Q), M


def view_weights_projection(w: np.ndarray, w_mkt: np.ndarray, P) -> tuple[np.ndarray, float]:
    """Lambda from projecting w - w_eq on the view portfolios, and the largest residual left over.

    If the paper's claim holds the residual is zero up to rounding: the deviation is nothing but the views."""
    P = np.atleast_2d(P)
    lam = np.linalg.lstsq(P.T, w - w_mkt, rcond=None)[0]
    return lam, float(np.abs(w - w_mkt - P.T @ lam).max())


def view_weights_formula(P, Q, omega: np.ndarray, cov: np.ndarray, w_mkt: np.ndarray, tau: float, delta: float) -> np.ndarray:
    """Appendix B item 5: Lambda = tau Omega^-1 Q/delta - A^-1 P Sigma w_eq - A^-1 P Sigma P' tau Omega^-1 Q/delta,
    with A = Omega/tau + P Sigma P'."""
    P, Q = np.atleast_2d(P), np.atleast_1d(Q)
    om_inv = np.linalg.inv(omega)
    A_inv = np.linalg.inv(omega / tau + P @ cov @ P.T)
    first = tau * om_inv @ Q / delta
    return first - A_inv @ P @ cov @ w_mkt - A_inv @ P @ cov @ P.T @ first


def add_view(lam: np.ndarray, mu_old: np.ndarray, P, omega: np.ndarray, p: np.ndarray, q: float, omega_new: float,
             cov: np.ndarray, tau: float, delta: float) -> np.ndarray:
    """Appendix B item 6: the view weights after adding view (p, q, omega) to the K views (P, Omega) behind mu_old.

    With A = Omega/tau + P Sigma P', b = P Sigma p and c = omega/tau + p' Sigma p, the new view's weight is
    (q - p' mu_old) / (delta (c - b' A^-1 b)) and the old weights become Lambda - A^-1 b times that."""
    P = np.atleast_2d(P)
    A_inv = np.linalg.inv(omega / tau + P @ cov @ P.T)
    b = P @ cov @ p
    c = omega_new / tau + p @ cov @ p
    lam_new = (q - p @ mu_old) / (delta * (c - b @ A_inv @ b))
    return np.append(lam - A_inv @ b * lam_new, lam_new)


def black_litterman(pi, cov, P, Q, tau, delta, w_mkt, confidence=1.0, omega=None, against="sigma") -> dict:
    """The whole unconstrained step: posterior returns, optimal weights and the view weights both ways."""
    P, Q = np.atleast_2d(P), np.atleast_1d(Q)
    om = view_omega(P, cov, tau, confidence) if omega is None else omega
    mu, M = posterior(pi, cov, P, Q, om, tau)
    plus_m = against == "sigma_plus_m"
    w = mv_weights(mu, cov + M if plus_m else cov, delta)
    # against Sigma + M the no-view portfolio is w_eq / (1 + tau), so the views are measured from there
    lam, resid = view_weights_projection(w, w_mkt / (1 + tau) if plus_m else w_mkt, P)
    return {"mu": mu, "M": M, "w": w, "omega": om, "lam": lam, "span_resid": resid,
            "lam_formula": view_weights_formula(P, Q, om, cov, w_mkt, tau, delta)}


# ---------- Appendix C: constrained portfolios
def min_variance(cov: np.ndarray) -> np.ndarray:
    """Appendix C item 2: the global minimum-variance portfolio Sigma^-1 iota / iota' Sigma^-1 iota."""
    x = np.linalg.solve(cov, np.ones(len(cov)))
    return x / x.sum()


def beta(w: np.ndarray, cov: np.ndarray, w_mkt: np.ndarray) -> float:
    return float(w @ cov @ w_mkt / (w_mkt @ cov @ w_mkt))


def risk_scaled(w_star: np.ndarray, cov: np.ndarray, sigma: float) -> np.ndarray:
    """Appendix C item 3: the unconstrained portfolio scaled to the risk target."""
    return sigma * w_star / np.sqrt(w_star @ cov @ w_star)


def combination(basis: list[np.ndarray], linear: list[tuple[np.ndarray, float]], cov: np.ndarray, sigma: float,
                mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Appendix C items 4 and 5: w = sum_j a_j basis_j with a_j chosen so the equality constraints hold and the
    risk constraint binds.

    Each linear constraint (g, r) means g'w = r. With k basis portfolios and k - 1 linear constraints, the
    coefficients lie on a line a = a0 + t d; the risk constraint w' Sigma w = sigma^2 is then a quadratic in t, and
    of its two roots I keep the one with the higher expected return."""
    B = np.column_stack(basis)
    G = np.array([[g @ B[:, j] for j in range(B.shape[1])] for g, _ in linear])
    r = np.array([v for _, v in linear])
    a0 = np.linalg.lstsq(G, r, rcond=None)[0]
    d = np.linalg.svd(G)[2][-1]                      # null direction of G
    S = B.T @ cov @ B
    qa, qb, qc = d @ S @ d, 2 * a0 @ S @ d, a0 @ S @ a0 - sigma ** 2
    roots = np.real(np.roots([qa, qb, qc]))
    coefs = [a0 + t * d for t in roots]
    best = max(coefs, key=lambda a: (B @ a) @ mu)
    return B @ best, best


def optimise(mu: np.ndarray, cov: np.ndarray, sigma: float, start: np.ndarray, extra=()) -> np.ndarray:
    """Numerical check: maximise w'mu subject to w' Sigma w <= sigma^2 and any extra constraints (SLSQP)."""
    cons = [{"type": "ineq", "fun": lambda w: sigma ** 2 - w @ cov @ w}, *extra]
    res = minimize(lambda w: -w @ mu, start, method="SLSQP", constraints=cons, options={"ftol": 1e-15, "maxiter": 2000})
    return res.x


def long_only(mu: np.ndarray, cov: np.ndarray, delta: float) -> np.ndarray:
    """max w'mu - (delta/2) w' Sigma w with weights in [0, 1] summing to one (the backtest's investor)."""
    n = len(mu)
    res = minimize(lambda w: -(w @ mu - delta / 2 * w @ cov @ w), np.full(n, 1 / n),
                   jac=lambda w: -(mu - delta * cov @ w), method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}],
                   options={"ftol": 1e-12, "maxiter": 500})
    return res.x


def ledoit_wolf_identity(X: np.ndarray) -> np.ndarray:
    """Ledoit and Wolf (2004), 'A well-conditioned estimator for large-dimensional covariance matrices': the sample
    covariance shrunk toward a scaled identity, with the shrinkage intensity estimated from the data (their Lemma 3.1
    to 3.4, norms scaled by 1/N)."""
    X = X - X.mean(axis=0)
    T, N = X.shape
    S = X.T @ X / T
    m = np.trace(S) / N
    d2 = np.sum((S - m * np.eye(N)) ** 2) / N
    b2_bar = sum(np.sum((np.outer(x, x) - S) ** 2) / N for x in X) / T ** 2
    b2 = min(b2_bar, d2)
    return (b2 / d2) * m * np.eye(N) + ((d2 - b2) / d2) * S
