"""Black-76 / Black-Scholes pricing, Greeks and a vectorised implied-vol solver.

Everything is expressed through the *forward* F and the discount factor D, so
that arbitrary (term-structure) rates and dividends can be handled upstream:

    call = D * (F N(d1) - K N(d2)),   d1,2 = [ln(F/K) +- sd^2/2] / sd,  sd = vol*sqrt(T)
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def norm_pdf(x):
    return np.exp(-0.5 * np.asarray(x) ** 2) / _SQRT_2PI


def _f(x):
    return np.asarray(x, dtype=float)


def black_price(F, K, T, vol, cp=1, D=1.0):
    """Black-76 price. cp=+1 call, -1 put. All arguments broadcast."""
    F, K, T, vol, cp = _f(F), _f(K), _f(T), _f(vol), _f(cp)
    sd = vol * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(F / K) / sd + 0.5 * sd
        d2 = d1 - sd
        p = cp * (F * ndtr(cp * d1) - K * ndtr(cp * d2))
    intrinsic = np.maximum(cp * (F - K), 0.0)
    return D * np.where(sd > 1e-12, p, intrinsic)


def black_d1(F, K, T, vol):
    sd = _f(vol) * np.sqrt(_f(T))
    return np.log(_f(F) / _f(K)) / sd + 0.5 * sd


def black_vega_fwd(F, K, T, vol, D=1.0):
    """dPrice/dvol for Black-76 (per unit vol, i.e. 1.00 = 100 vol points)."""
    T = _f(T)
    d1 = black_d1(F, K, T, vol)
    return D * _f(F) * norm_pdf(d1) * np.sqrt(T)


def bs_delta(S, F, K, tau, vol, cp, D):
    """Spot delta  dV/dS  where V = D * Black76(F, ...) and F = S * exp(carry) (so dF/dS = F/S)."""
    d1 = black_d1(F, K, tau, vol)
    return _f(cp) * _f(D) * (_f(F) / _f(S)) * ndtr(_f(cp) * d1)


def bs_gamma(S, F, K, tau, vol, D):
    tau = _f(tau)
    d1 = black_d1(F, K, tau, vol)
    return _f(D) * (_f(F) / _f(S)) ** 2 * norm_pdf(d1) / (_f(F) * _f(vol) * np.sqrt(tau))


def bs_greeks(S, K, T, vol, r, q, cp=1):
    """Textbook spot-based Black-Scholes-Merton Greeks (flat r, q). Returns a dict.

    vega is per 1.00 of vol, theta per year, rho per 1.00 of rate.
    """
    S, K, T, vol, r, q, cp = map(_f, (S, K, T, vol, r, q, cp))
    sq = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * vol**2) * T) / (vol * sq)
    d2 = d1 - vol * sq
    eq, er = np.exp(-q * T), np.exp(-r * T)
    pdf = norm_pdf(d1)
    return {
        "price": cp * (S * eq * ndtr(cp * d1) - K * er * ndtr(cp * d2)),
        "delta": cp * eq * ndtr(cp * d1),
        "gamma": eq * pdf / (S * vol * sq),
        "vega": S * eq * pdf * sq,
        "theta": -S * eq * pdf * vol / (2 * sq) - cp * r * K * er * ndtr(cp * d2) + cp * q * S * eq * ndtr(cp * d1),
        "rho": cp * K * T * er * ndtr(cp * d2),
        "vanna": -eq * pdf * d2 / vol,
        "volga": S * eq * pdf * sq * d1 * d2 / vol,
    }


def implied_vol(price, F, K, T, cp=1, D=1.0, tol=1e-12, max_iter=200):
    """Vectorised, bracket-safeguarded Newton solver for Black-76 implied vol.

    Returns NaN where the price violates no-arbitrage bounds (below intrinsic /
    above the upper bound) or is not finite.
    """
    price, F, K, T, cp, D = np.broadcast_arrays(*[_f(x) for x in (price, F, K, T, cp, D)])
    shape = price.shape
    price, F, K, T, cp, D = (np.atleast_1d(x).astype(float).ravel() for x in (price, F, K, T, cp, D))
    u = price / D
    intrinsic = np.maximum(cp * (F - K), 0.0)
    upper = np.where(cp > 0, F, K)
    valid = np.isfinite(u) & (u > intrinsic + 1e-13 * F) & (u < upper * (1 - 1e-14)) & (T > 0)

    lo = np.full(u.shape, 1e-6)
    hi = np.full(u.shape, 10.0)
    sig = np.full(u.shape, 0.3)
    active = valid.copy()
    for _ in range(max_iter):
        if not active.any():
            break
        s, f_, k_, t_, c_ = sig[active], F[active], K[active], T[active], cp[active]
        p = black_price(f_, k_, t_, s, c_, 1.0)
        diff = p - u[active]
        vega = black_vega_fwd(f_, k_, t_, s)
        lo_a, hi_a = lo[active], hi[active]
        lo_a = np.where(diff < 0, s, lo_a)
        hi_a = np.where(diff > 0, s, hi_a)
        done = (np.abs(diff) < tol * f_) | ((hi_a - lo_a) < 1e-13)
        with np.errstate(divide="ignore", invalid="ignore"):
            new = s - diff / vega
        # Newton step if it stays inside the bracket, otherwise bisect.  Converged
        # elements are frozen *before* this test (a converged Newton step lands on the
        # bracket edge and would otherwise be thrown away by the bisection fallback).
        bad = ~np.isfinite(new) | (new < lo_a) | (new > hi_a)
        new = np.where(bad, 0.5 * (lo_a + hi_a), new)
        new = np.where(done, s, new)
        lo[active], hi[active], sig[active] = lo_a, hi_a, new
        idx = np.flatnonzero(active)
        active[idx[done]] = False
    out = np.where(valid, sig, np.nan)
    return out.reshape(shape) if shape else float(out[0])
