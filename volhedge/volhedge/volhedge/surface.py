"""Arbitrage-aware implied-volatility surface via raw SVI slices.

Each expiry is fitted with Gatheral's raw SVI in total variance w = sigma_imp^2 T,
as a function of forward log-moneyness k = ln(K/F(T)):

    w(k) = a + b ( rho (k - m) + sqrt((k - m)^2 + s^2) )

* butterfly arbitrage is discouraged by penalising a negative risk-neutral density
  g(k) = (1 - k w'/(2w))^2 - w'^2/4 (1/w + 1/4) + w''/2   (the same quantity sits in the
  denominator of Dupire's formula, so g<0 would also give a negative local variance);
* calendar arbitrage is discouraged by penalising w_T(k) < w_{T-1}(k);
* Lee's moment bound b(1+|rho|) <= 2 and a non-negative minimum variance are enforced.

Between expiries the surface interpolates linearly in total variance at fixed k, which
is calendar-arbitrage-free whenever slices are ordered, and gives a piecewise-constant
dw/dT -- exactly the piece Dupire's formula needs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SVISlice:
    T: float
    a: float
    b: float
    rho: float
    m: float
    s: float

    def w(self, k):
        x = np.asarray(k, float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.s**2))

    def w1(self, k):
        x = np.asarray(k, float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.s**2))

    def w2(self, k):
        x = np.asarray(k, float) - self.m
        return self.b * self.s**2 / (x * x + self.s**2) ** 1.5

    def iv(self, k):
        return np.sqrt(np.maximum(self.w(k), 1e-12) / self.T)

    def density(self, k):
        return butterfly_g(self.w(k), self.w1(k), self.w2(k), k)


def butterfly_g(w, w1, w2, k):
    w = np.maximum(w, 1e-12)
    return (1 - k * w1 / (2 * w)) ** 2 - 0.25 * w1**2 * (1 / w + 0.25) + 0.5 * w2


def _svi_arrays(p, k):
    a, b, rho, m, s = p
    x = k - m
    r = np.sqrt(x * x + s * s)
    return a + b * (rho * x + r), b * (rho + x / r), b * s * s / r**3


def fit_svi_slice(k, iv, tol, T, prev: SVISlice | None = None, k_pen=None, lam_but=30.0, lam_cal=30.0):
    """Fit one slice by penalised non-linear least squares in implied-vol space."""
    k, iv, tol = (np.asarray(x, float) for x in (k, iv, tol))
    wmkt = iv**2 * T
    k_pen = np.linspace(k.min() - 0.15, k.max() + 0.15, 61) if k_pen is None else k_pen
    wprev = prev.w(k_pen) if prev is not None else None

    def resid(p):
        w, _, _ = _svi_arrays(p, k)
        r = (np.sqrt(np.maximum(w, 1e-10) / T) - iv) / tol
        wp, w1p, w2p = _svi_arrays(p, k_pen)
        g = butterfly_g(wp, w1p, w2p, k_pen)
        pen = [lam_but * np.minimum(g, 0.0)]
        if wprev is not None:
            pen.append(lam_cal * np.maximum(wprev - wp, 0.0) / (0.4 * T) / 0.0025)
        a, b, rho, m, s = p
        pen.append([100.0 * max(-(a + b * s * np.sqrt(1 - rho**2)), 0.0) / (0.0025 * T * 0.4),
                    100.0 * max(b * (1 + abs(rho)) - 2.0, 0.0)])
        return np.concatenate([r] + [np.atleast_1d(x) for x in pen])

    wmax = wmkt.max()
    lo = [-0.5 * wmax, 1e-4, -0.999, k.min() - 0.5, 1e-3]
    hi = [1.5 * wmax, 2.0, 0.999, k.max() + 0.5, 2.0]
    k_min = k[np.argmin(wmkt)]
    best = None
    for m0 in (0.0, k_min):
        for s0 in (0.05, 0.25):
            for rho0 in (-0.6, 0.1):
                p0 = [0.5 * wmkt.min(), 0.4 * wmax / max(np.ptp(k), 0.1) + 0.02, rho0, m0, s0]
                p0 = np.clip(p0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
                try:
                    res = least_squares(resid, p0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=300)
                except Exception:       # pragma: no cover
                    continue
                if best is None or res.cost < best.cost:
                    best = res
    a, b, rho, m, s = best.x
    return SVISlice(T, *map(float, (a, b, rho, m, s)))


class ImpliedSurface:
    """Collection of SVI slices with interpolation in maturity."""

    def __init__(self, slices):
        self.slices = sorted(slices, key=lambda s: s.T)
        self.Ts = np.array([s.T for s in self.slices])

    # evaluation at one maturity ------------------------------------------------
    def eval(self, k, T):
        """Return (w, w_k, w_kk, w_T) at maturity T for an array of log-moneyness k."""
        k = np.asarray(k, float)
        sl = self.slices
        if T <= self.Ts[0] or T >= self.Ts[-1]:
            s = sl[0] if T <= self.Ts[0] else sl[-1]
            f = T / s.T                                   # w ~ T at fixed k outside the range
            return f * s.w(k), f * s.w1(k), f * s.w2(k), s.w(k) / s.T * np.ones_like(k)
        i = int(np.searchsorted(self.Ts, T, side="right") - 1)
        s0, s1 = sl[i], sl[i + 1]
        dT = s1.T - s0.T
        a = (T - s0.T) / dT
        w0, w1_ = s0.w(k), s1.w(k)
        d0, d1 = s0.w1(k), s1.w1(k)
        c0, c1 = s0.w2(k), s1.w2(k)
        # calendar projection: where the later slice dips below the earlier one (only seen in
        # extrapolated wings) clamp it to the earlier slice so that w_T >= 0 everywhere
        cal = w1_ < w0
        w1_, d1, c1 = np.where(cal, w0, w1_), np.where(cal, d0, d1), np.where(cal, c0, c1)
        return ((1 - a) * w0 + a * w1_, (1 - a) * d0 + a * d1, (1 - a) * c0 + a * c1, (w1_ - w0) / dT)

    def total_variance(self, k, T):
        return self.eval(k, T)[0]

    def implied_vol(self, k, T):
        return np.sqrt(np.maximum(self.eval(k, T)[0], 1e-12) / T)

    def atm_vol(self, T):
        return float(self.implied_vol(np.array([0.0]), T)[0])

    def dupire_density(self, k, T):
        w, w1, w2, _ = self.eval(k, T)
        return butterfly_g(w, w1, w2, np.asarray(k, float))

    # diagnostics ---------------------------------------------------------------
    def arbitrage_report(self, k_grid=None):
        k_grid = np.linspace(-0.8, 0.8, 321) if k_grid is None else k_grid
        rows = []
        prev = None
        for s in self.slices:
            w = s.w(k_grid)
            rows.append(dict(T=s.T, min_density_g=float(s.density(k_grid).min()),
                             min_dw_calendar=float((w - prev).min()) if prev is not None else np.nan))
            prev = w
        return pd.DataFrame(rows)


def fit_surface(quotes: pd.DataFrame, min_points=6, verbose=False):
    """Fit SVI slices to prepared quotes (short to long, chaining the calendar penalty)."""
    slices, rows, prev = [], [], None
    for T, g in quotes.groupby("T"):
        if len(g) < min_points:
            continue
        k, iv, tol = g["k"].values, g["iv"].values, g["iv_tol"].values
        sl = fit_svi_slice(k, iv, tol, float(T), prev)
        err = sl.iv(k) - iv
        rows.append(dict(T=float(T), n=len(g), rmse_bp=1e4 * float(np.sqrt(np.mean(err**2))),
                         max_abs_bp=1e4 * float(np.abs(err).max()), atm_vol=float(sl.iv(np.array([0.0]))[0]),
                         min_g=float(sl.density(np.linspace(k.min(), k.max(), 100)).min())))
        slices.append(sl)
        prev = sl
        if verbose:
            print(rows[-1])
    if len(slices) < 2:
        raise ValueError("Need at least two maturities with >= %d OTM quotes each" % min_points)
    return ImpliedSurface(slices), pd.DataFrame(rows)
