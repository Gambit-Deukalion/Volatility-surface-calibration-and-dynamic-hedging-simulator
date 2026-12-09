"""Monte Carlo path generators and variance-reduced pricing.

* Heston: Andersen (2008) Quadratic-Exponential (QE) variance scheme with the
  martingale-corrected log-spot update, so E[S_{i+1} | S_i] = S_i exp((b+erp) dt) holds *exactly*
  for the discretised process (b = carry r-q).  This matters for hedging experiments: a
  discretisation bias in E[S] would show up as spurious hedging P&L drift.
* Local vol: log-Euler on sigma_loc(S, t) evaluated at the step mid-time.

Both support antithetic variates and an equity risk premium ``erp`` (real-world drift
mu = r - q + erp; erp = 0 is the risk-neutral measure).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .heston import HestonParams


@dataclass
class PathSet:
    t: np.ndarray                 # (n+1,)
    S: np.ndarray                 # (n+1, N)
    v: np.ndarray | None          # (n+1, N) instantaneous variance (None for local vol / history)
    antithetic: bool = False
    erp: float = 0.0
    world: str = ""

    @property
    def n_steps(self):
        return len(self.t) - 1

    @property
    def n_paths(self):
        return self.S.shape[1]


def _draws(rng, n, antithetic, kind="normal"):
    half = n // 2 if antithetic else n
    z = rng.standard_normal(half) if kind == "normal" else rng.random(half)
    if not antithetic:
        return z
    return np.concatenate([z, -z]) if kind == "normal" else np.concatenate([z, 1.0 - z])


def simulate_heston(p: HestonParams, curve, T, n_steps, n_paths, seed=0, erp=0.0, antithetic=True, psi_c=1.5):
    """Heston QE simulation. Returns PathSet with S and v of shape (n_steps+1, n_paths)."""
    if antithetic and n_paths % 2:
        raise ValueError("n_paths must be even with antithetic variates")
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    kap, th, xi, rho = p.kappa, p.theta, p.xi, p.rho
    e = np.exp(-kap * dt)
    c1 = xi**2 * e * (1 - e) / kap
    c2 = th * xi**2 * (1 - e) ** 2 / (2 * kap)
    g1 = g2 = 0.5
    K1 = g1 * dt * (kap * rho / xi - 0.5) - rho / xi
    K2 = g2 * dt * (kap * rho / xi - 0.5) + rho / xi
    K3 = g1 * dt * (1 - rho**2)
    K4 = g2 * dt * (1 - rho**2)
    A = K2 + 0.5 * K4
    b_step = np.diff(curve.cum_b(t)) + erp * dt                 # carry (r-q) + risk premium per step

    S = np.empty((n_steps + 1, n_paths))
    V = np.empty((n_steps + 1, n_paths))
    S[0], V[0] = curve.spot, p.v0
    lnS = np.full(n_paths, np.log(curve.spot))
    v = np.full(n_paths, p.v0)
    for i in range(n_steps):
        Zv = _draws(rng, n_paths, antithetic)
        U = _draws(rng, n_paths, antithetic, "uniform")
        Zs = _draws(rng, n_paths, antithetic)
        m = th + (v - th) * e
        s2 = v * c1 + c2
        psi = s2 / m**2
        quad = psi <= psi_c
        vn = np.empty_like(v)
        lnM = np.empty_like(v)
        # --- quadratic branch
        q = np.flatnonzero(quad)
        if q.size:
            ip = 2.0 / psi[q]
            b2 = ip - 1.0 + np.sqrt(ip * (ip - 1.0))
            a = m[q] / (1.0 + b2)
            vn[q] = a * (np.sqrt(b2) + Zv[q]) ** 2
            den = 1.0 - 2.0 * A * a
            ok = den > 1e-8
            lnM[q] = np.where(ok, A * b2 * a / np.where(ok, den, 1.0) - 0.5 * np.log(np.where(ok, den, 1.0)), np.nan)
        # --- exponential branch
        x = np.flatnonzero(~quad)
        if x.size:
            pp = (psi[x] - 1.0) / (psi[x] + 1.0)
            beta = (1.0 - pp) / m[x]
            u = U[x]
            vn[x] = np.where(u <= pp, 0.0, np.log((1.0 - pp) / np.maximum(1.0 - u, 1e-300)) / beta)
            ok = A < beta
            lnM[x] = np.where(ok, np.log(pp + (1.0 - pp) * beta / np.where(ok, beta - A, 1.0)), np.nan)
        # martingale correction K0* (fallback to the uncorrected K0 if the MGF does not exist)
        K0 = np.where(np.isfinite(lnM), -lnM - (K1 + 0.5 * K3) * v, -rho * kap * th * dt / xi)
        lnS = lnS + b_step[i] + K0 + K1 * v + K2 * vn + np.sqrt(np.maximum(K3 * v + K4 * vn, 0.0)) * Zs
        v = vn
        S[i + 1], V[i + 1] = np.exp(lnS), v
    return PathSet(t, S, V, antithetic, erp, "heston")


def simulate_local_vol(lv, curve, T, n_steps, n_paths, seed=0, erp=0.0, antithetic=True):
    """Log-Euler simulation of dS/S = (b + erp) dt + sigma_loc(S, t) dW."""
    if antithetic and n_paths % 2:
        raise ValueError("n_paths must be even with antithetic variates")
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    b_step = np.diff(curve.cum_b(t)) + erp * dt
    lnF = np.log(curve.spot) + curve.cum_b(t)
    S = np.empty((n_steps + 1, n_paths))
    S[0] = curve.spot
    lnS = np.full(n_paths, np.log(curve.spot))
    for i in range(n_steps):
        sig = lv.sigma_y(lnS - np.log(curve.spot) - curve.cum_b(0.5 * (t[i] + t[i + 1])), 0.5 * (t[i] + t[i + 1]))
        z = _draws(rng, n_paths, antithetic)
        lnS = lnS + b_step[i] - 0.5 * sig**2 * dt + sig * np.sqrt(dt) * z
        S[i + 1] = np.exp(lnS)
    return PathSet(t, S, None, antithetic, erp, "localvol")


# --------------------------------------------------------------------------- #
# variance-reduced Monte Carlo pricing of a European option
# --------------------------------------------------------------------------- #
def mc_estimators(paths: PathSet, curve, K, cp=1):
    """Price a European option from terminal spots with several estimators.

    Returns {name: (price, std_error)}.  Valid for risk-neutral paths (erp = 0).
        plain       sample mean of discounted payoff
        antithetic  mean of antithetic-pair averages (halves the number of independent samples)
        cv_forward  control variate D*S_T whose mean D*F(T) is known (martingale property)
        anti+cv     both
    """
    T = paths.t[-1]
    D, F = float(curve.discount(T)), float(curve.forward(T))
    ST = paths.S[-1]
    X = D * np.maximum(cp * (ST - K), 0.0)
    Y = D * ST
    EY = D * F
    out = {}
    n = len(X)
    out["plain"] = (X.mean(), X.std(ddof=1) / np.sqrt(n))

    def cv(X, Y):
        beta = np.cov(X, Y)[0, 1] / np.var(Y, ddof=1)
        Z = X - beta * (Y - EY)
        return Z.mean(), Z.std(ddof=1) / np.sqrt(len(Z))

    out["cv_forward"] = cv(X, Y)
    if paths.antithetic:
        h = n // 2
        Xa, Ya = 0.5 * (X[:h] + X[h:]), 0.5 * (Y[:h] + Y[h:])
        out["antithetic"] = (Xa.mean(), Xa.std(ddof=1) / np.sqrt(h))
        out["anti+cv"] = cv(Xa, Ya)
    return out
