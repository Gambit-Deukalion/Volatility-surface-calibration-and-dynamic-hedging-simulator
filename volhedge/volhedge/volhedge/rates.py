"""Risk-free curve and forward curve stripped from put-call parity.

For a European option pair on the same strike K and expiry T,

        C(K) - P(K) = D(T) * (F(T) - K)

so each expiry gives a straight line in K whose slope is -D(T) and whose
intercept is D(T)*F(T).  Per-expiry discount factors are noisy at short
maturities (error in r is ~ error(D)/T), so the zero-rate curve is smoothed with
a linear instantaneous-rate model  r(s) = c0 + c1*s  and the forwards are then
re-estimated with the smoothed discount factors.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _interp_extrap(x, xp, fp):
    """np.interp with linear extrapolation using the last segment's slope (flat-forward)."""
    x = np.asarray(x, float)
    y = np.interp(x, xp, fp)
    if len(xp) >= 2:
        slope = (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
        y = np.where(x > xp[-1], fp[-1] + slope * (x - xp[-1]), y)
    return y


@dataclass
class RateCurve:
    """Deterministic rate / carry curve.

    knots T (starting at 0), cumulative rate  R(T) = int_0^T r ds = -ln D(T)
    and cumulative carry  B(T) = int_0^T (r-q) ds = ln(F(T)/S0).  Both are
    piecewise linear, i.e. r(t) and (r-q)(t) are piecewise constant.
    """
    spot: float
    T: np.ndarray
    R: np.ndarray
    B: np.ndarray

    # ---- constructors
    @staticmethod
    def flat(spot, r, q=0.0, horizon=30.0):
        return RateCurve(spot, np.array([0.0, horizon]), np.array([0.0, r * horizon]),
                         np.array([0.0, (r - q) * horizon]))

    # ---- cumulative functions
    def cum_r(self, T):
        return _interp_extrap(T, self.T, self.R)

    def cum_b(self, T):
        return _interp_extrap(T, self.T, self.B)

    def cum_q(self, T):
        return self.cum_r(T) - self.cum_b(T)

    # ---- market quantities
    def discount(self, T):
        return np.exp(-self.cum_r(T))

    def forward(self, T):
        return self.spot * np.exp(self.cum_b(T))

    def zero_rate(self, T):
        T = np.maximum(np.asarray(T, float), 1e-8)
        return self.cum_r(T) / T

    def div_yield(self, T):
        T = np.maximum(np.asarray(T, float), 1e-8)
        return self.cum_q(T) / T

    # ---- instantaneous (piecewise constant) rates
    def _seg(self, t, arr):
        t = np.asarray(t, float)
        idx = np.clip(np.searchsorted(self.T, t, side="right") - 1, 0, len(self.T) - 2)
        return (arr[idx + 1] - arr[idx]) / (self.T[idx + 1] - self.T[idx])

    def inst_r(self, t):
        return self._seg(t, self.R)

    def inst_b(self, t):
        return self._seg(t, self.B)

    def inst_q(self, t):
        return self.inst_r(t) - self.inst_b(t)

    def summary(self) -> pd.DataFrame:
        T = self.T[1:]
        return pd.DataFrame({"T": T, "zero_rate": self.zero_rate(T), "div_yield": self.div_yield(T),
                             "forward": self.forward(T), "discount": self.discount(T)})


def _robust_line(K, y, w, n_iter=3):
    """Weighted LS fit y = a + b*K with Cauchy-type IRLS to down-weight bad quotes."""
    w = w.copy()
    X = np.column_stack([np.ones_like(K), K])
    for _ in range(n_iter):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        res = y - X @ coef
        mad = np.median(np.abs(res)) + 1e-12
        w = w / (1.0 + (res / (3.0 * mad)) ** 2)
    return coef


def strip_rates(chain, atm_width=0.12, min_pairs=4, rate_bounds=(-0.03, 0.15)):
    """Strip discount factors and forwards from a chain's call/put mids.

    Parameters
    ----------
    chain : OptionChain with df columns [expiry, T, strike, cp, bid, ask, mid]
    atm_width : only strikes with |ln(K/S)| < atm_width are used (liquid, near the money)

    Returns
    -------
    (RateCurve, diagnostics DataFrame)
    """
    S0 = chain.spot
    rows = []
    for (exp, T), g in chain.df.groupby(["expiry", "T"]):
        c = g[g.cp == 1].set_index("strike")
        p = g[g.cp == -1].set_index("strike")
        common = c.index.intersection(p.index)
        common = common[np.abs(np.log(common.values / S0)) < atm_width]
        if len(common) < min_pairs:
            continue
        K = common.values.astype(float)
        y = (c.loc[common, "mid"] - p.loc[common, "mid"]).values
        spr = ((c.loc[common, "ask"] - c.loc[common, "bid"]) + (p.loc[common, "ask"] - p.loc[common, "bid"])).values
        w = 1.0 / (spr + 1e-4 * S0) ** 2
        a, b = _robust_line(K, y, w)
        D_raw = -b
        if not (0.3 < D_raw < 1.3):
            continue
        rows.append(dict(expiry=exp, T=T, n_pairs=len(K), D_raw=D_raw, F_raw=a / D_raw,
                         r_raw=-np.log(D_raw) / T, _K=K, _y=y, _w=w))
    if not rows:
        raise ValueError("Could not strip rates: need call/put pairs near the money for at least one expiry.")
    diag = pd.DataFrame(rows).sort_values("T").reset_index(drop=True)

    # --- smooth cumulative rate: R(T) = c0*T + c1*T^2/2  (r(s) = c0 + c1 s)
    T = diag["T"].values
    R_raw = -np.log(diag["D_raw"].values)
    if len(T) >= 3:
        X = np.column_stack([T, 0.5 * T**2])
        c0, c1 = np.linalg.lstsq(X, R_raw, rcond=None)[0]
    else:
        c0, c1 = np.sum(T * R_raw) / np.sum(T**2), 0.0
    lo, hi = rate_bounds
    # bound the rate over the observed horizon (r(s) must stay inside [lo, hi])
    Tmax = T.max()
    c0 = np.clip(c0, lo, hi)
    c1 = np.clip(c1, (lo - c0) / Tmax, (hi - c0) / Tmax)
    R_s = c0 * T + 0.5 * c1 * T**2
    diag["r_smooth"] = R_s / T
    D_s = np.exp(-R_s)

    # --- re-estimate forwards with smoothed discount factors: F_K = K + (C-P)/D
    F_new = []
    for i, row in diag.iterrows():
        fk = row["_K"] + row["_y"] / D_s[i]
        w = row["_w"]
        order = np.argsort(fk)
        cw = np.cumsum(w[order]) / w.sum()
        F_new.append(fk[order][np.searchsorted(cw, 0.5)])          # weighted median
    F_new = np.array(F_new)
    diag["F"] = F_new
    diag["q_implied"] = diag["r_smooth"] - np.log(F_new / S0) / T
    diag = diag.drop(columns=["_K", "_y", "_w"])

    curve = RateCurve(S0, np.concatenate([[0.0], T]), np.concatenate([[0.0], R_s]),
                      np.concatenate([[0.0], np.log(F_new / S0)]))
    return curve, diag
