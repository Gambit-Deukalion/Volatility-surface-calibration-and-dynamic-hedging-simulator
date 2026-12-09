"""Heston stochastic-volatility model: Fourier pricing, Greeks, calibration.

    dS/S = (r-q) dt + sqrt(v) dW1
    dv   = kappa (theta - v) dt + xi sqrt(v) dW2,     d<W1,W2> = rho dt

Pricing uses the Lewis (2001) single-integral representation with the
"little Heston trap" characteristic function (Albrecher et al. 2007).  With
X = ln(S_T / F) and phi(u) = E[exp(iuX)], the normalised call (per unit forward) is

    c(k) = 1 - exp(k/2)/pi * Int_0^inf Re[ exp(-iuk) phi(u - i/2) ] / (u^2 + 1/4) du,   k = ln(K/F)

The integral is evaluated with composite Gauss-Legendre.  Because phi(u) =
exp(A(u) + v0 B(u)), grids of (strike x variance) levels reduce to one complex
matrix product, which is what makes model-delta hedging of 10^4+ paths cheap.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import least_squares

from .black_scholes import black_vega_fwd, implied_vol

PARAM_NAMES = ("kappa", "theta", "xi", "rho", "v0")


@dataclass(frozen=True)
class HestonParams:
    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float

    @property
    def feller(self) -> float:
        """2*kappa*theta / xi^2 ; >= 1 means variance cannot hit zero."""
        return 2.0 * self.kappa * self.theta / self.xi**2

    def as_array(self):
        return np.array([self.kappa, self.theta, self.xi, self.rho, self.v0])

    @staticmethod
    def from_array(x):
        return HestonParams(*[float(v) for v in x])

    def replace(self, **kw):
        d = asdict(self)
        d.update(kw)
        return HestonParams(**d)

    def __str__(self):
        return (f"kappa={self.kappa:.4f} theta={self.theta:.4f} (vol {np.sqrt(self.theta):.1%}) "
                f"xi={self.xi:.4f} rho={self.rho:+.4f} v0={self.v0:.4f} (vol {np.sqrt(self.v0):.1%}) "
                f"Feller={self.feller:.2f}")


# --------------------------------------------------------------------------- #
# characteristic function and quadrature
# --------------------------------------------------------------------------- #
def _cf_parts(u, T, p: HestonParams):
    """Return (A, Bv) with phi(u) = exp(A + v0*Bv) for u complex (little-trap form)."""
    iu = 1j * u
    beta = p.kappa - p.rho * p.xi * iu
    d = np.sqrt(beta**2 + p.xi**2 * (u**2 + iu))
    g = (beta - d) / (beta + d)
    edT = np.exp(-d * T)
    one_g = 1.0 - g * edT
    Bv = (beta - d) * (1.0 - edT) / (p.xi**2 * one_g)
    A = p.kappa * p.theta / p.xi**2 * ((beta - d) * T - 2.0 * np.log(one_g / (1.0 - g)))
    return A, Bv


def _u_max(T, p: HestonParams, tail=32.0):
    """Truncation point of the Fourier integral.

    Two regimes bound |phi(u - i/2)|: Gaussian decay exp(-v T u^2/2) (BS-like) and,
    for large vol-of-vol, exponential decay exp(-c u) with
    c = sqrt(1-rho^2) (v0 + kappa*theta*T) / xi.   We take the larger requirement.
    """
    gauss = np.sqrt(2.0 * tail / (0.006 * T))
    c = np.sqrt(max(1.0 - p.rho**2, 1e-6)) * (p.v0 + p.kappa * p.theta * T) / p.xi
    return float(np.clip(max(gauss, tail / c), 120.0, 8000.0))


def _nodes(um, panel=6.0, order=16):
    """Composite Gauss-Legendre nodes on [0, um].

    The integrand carries a near-singular Lorentzian 1/(u^2+1/4) (poles at +-i/2), so
    panels are graded geometrically close to the origin and uniform further out.
    """
    head = np.array([0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    head = head[head < min(um, 8.0)]
    n_pan = max(int(np.ceil((um - 8.0) / panel)), 1) if um > 8.0 else 0
    tail_edges = np.linspace(8.0, um, n_pan + 1) if n_pan else np.array([um])
    edges = np.concatenate([head, tail_edges])
    x, w = np.polynomial.legendre.leggauss(order)
    a, b = edges[:-1, None], edges[1:, None]
    return (0.5 * (b - a) * x + 0.5 * (a + b)).ravel(), (0.5 * (b - a) * w).ravel()


class _Quad:
    """Cache of quadrature nodes. u_max is bucketed (x1.25 steps) so that the
    calibration objective is piecewise-smooth rather than jittering with every step."""

    def __init__(self):
        self._c = {}

    def get(self, T, p: HestonParams):
        um = _u_max(T, p)
        bucket = 120.0 * 1.25 ** np.ceil(np.log(um / 120.0) / np.log(1.25) - 1e-12)
        key = (round(float(T), 10), round(float(bucket), 4))
        if key not in self._c:
            self._c[key] = _nodes(bucket)
        return self._c[key]


_QUAD = _Quad()


def heston_norm_call(p: HestonParams, k, T):
    """Normalised call c(k)=C/(D F) for log-moneyness array k=ln(K/F), scalar T."""
    k = np.atleast_1d(np.asarray(k, float))
    u, w = _QUAD.get(T, p)
    A, Bv = _cf_parts(u - 0.5j, T, p)
    phi = np.exp(A + p.v0 * Bv)
    kern = w * phi / (u**2 + 0.25)                       # (n_u,)
    integ = np.real(np.exp(-1j * np.outer(k, u)) @ kern)
    return 1.0 - np.exp(0.5 * k) / np.pi * integ


def heston_prices(p: HestonParams, F, K, T, D, cp):
    """Vector of European option prices (each option may have its own T, F, D)."""
    F, K, T, D, cp = np.broadcast_arrays(*[np.asarray(x, float) for x in (F, K, T, D, cp)])
    out = np.empty(F.shape, float)
    flatF, flatK, flatT, flatD, flatC, flat_out = (a.ravel() for a in (F, K, T, D, cp, out))
    for Tu in np.unique(flatT):
        m = flatT == Tu
        c = heston_norm_call(p, np.log(flatK[m] / flatF[m]), Tu)
        call = flatD[m] * flatF[m] * c
        parity = flatD[m] * (flatF[m] - flatK[m])           # call - put
        flat_out[m] = np.where(flatC[m] > 0, call, call - parity)
    return out


def heston_greeks_grid(p: HestonParams, T, k, v):
    """Greeks on a (log-moneyness x variance) grid.

    Returns three arrays of shape (len(k), len(v)):
      ct   normalised call price c/F
      dcdF dC/dF  (undiscounted, dimensionless; spot delta = D * dcdF * F/S)
      nu   (dC/dv0)/F  (undiscounted); variance sensitivity = D * F * nu
    """
    k = np.atleast_1d(np.asarray(k, float))
    v = np.atleast_1d(np.asarray(v, float))
    u, w = _QUAD.get(T, p)
    A, Bv = _cf_parts(u - 0.5j, T, p)
    phi = np.exp(A[:, None] + v[None, :] * Bv[:, None])         # (n_u, n_v)
    den = (u**2 + 0.25)[:, None]
    E = np.exp(-1j * np.outer(k, u))                            # (n_k, n_u)
    ek = np.exp(0.5 * k)[:, None] / np.pi
    I0 = np.real(E @ (w[:, None] * phi / den))
    I1 = np.real(E @ (w[:, None] * (0.5 + 1j * u)[:, None] * phi / den))
    I2 = np.real(E @ (w[:, None] * Bv[:, None] * phi / den))
    return 1.0 - ek * I0, 1.0 - ek * I1, -ek * I2


def heston_greeks(p: HestonParams, S, F, K, T, D, cp=1):
    """Scalar convenience wrapper: price, spot delta, gamma (FD of delta) and dV/dv0."""
    k = np.log(K / F)
    ct, dF, nu = heston_greeks_grid(p, T, [k], [p.v0])
    call_delta = D * dF[0, 0] * F / S
    price = D * F * ct[0, 0]
    vega_v = D * F * nu[0, 0]
    if cp < 0:
        price -= D * (F - K)
        call_delta -= D * F / S
    h = 1e-4 * S
    def delta_at(s):
        f2 = F * s / S
        _, d2, _ = heston_greeks_grid(p, T, [np.log(K / f2)], [p.v0])
        return D * d2[0, 0] * f2 / s - (D * f2 / s if cp < 0 else 0.0)
    gamma = (delta_at(S + h) - delta_at(S - h)) / (2 * h)
    return {"price": price, "delta": call_delta, "gamma": gamma, "dv0": vega_v}


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
HESTON_LB = np.array([0.05, 0.005, 0.05, -0.99, 0.002])
HESTON_UB = np.array([15.0, 1.000, 2.50, 0.99, 1.000])


@dataclass
class HestonFit:
    params: HestonParams
    rmse_iv_bp: float
    n_quotes: int
    chi2_per_dof: float
    std_err: dict
    success: bool
    quotes: "pd.DataFrame"

    def summary(self) -> str:
        se = self.std_err
        lines = [f"Heston calibration: {self.n_quotes} quotes, IV RMSE = {self.rmse_iv_bp:.1f} bp, chi2/dof = {self.chi2_per_dof:.2f}"]
        for n in PARAM_NAMES:
            lines.append(f"   {n:>6s} = {getattr(self.params, n):+.4f}  (+/- {se.get(n, np.nan):.4f})")
        lines.append(f"   Feller ratio 2*kappa*theta/xi^2 = {self.params.feller:.2f}")
        return "\n".join(lines)


class _HestonObjective:
    """Vega-scaled price residuals: (model - market) / (vega * iv_tol)  ~  IV error in units of the quote spread."""

    def __init__(self, q):
        self.F, self.K, self.T, self.D, self.cp = (q[c].values.astype(float) for c in ("F", "strike", "T", "D", "cp"))
        self.mid = q["mid"].values.astype(float)
        self.scale = 1.0 / (q["vega"].values * q["iv_tol"].values)
        self.groups = [(Tu, np.flatnonzero(self.T == Tu)) for Tu in np.unique(self.T)]
        self.k = np.log(self.K / self.F)

    def prices(self, x):
        p = HestonParams.from_array(x)
        out = np.empty_like(self.mid)
        for Tu, ix in self.groups:
            c = self.D[ix] * self.F[ix] * heston_norm_call(p, self.k[ix], Tu)
            out[ix] = np.where(self.cp[ix] > 0, c, c - self.D[ix] * (self.F[ix] - self.K[ix]))
        return out

    def __call__(self, x):
        return (self.prices(x) - self.mid) * self.scale


def calibrate_heston(quotes, n_starts=3, n_screen=60, seed=0, feller_penalty=0.0, x0=None, verbose=False) -> HestonFit:
    """Calibrate Heston to prepared OTM quotes by multi-start non-linear least squares.

    The estimator is the Gaussian maximum-likelihood / weighted-least-squares estimator with
    observation noise proportional to the quote half-spread.  Standard errors come from the
    Gauss-Newton covariance  s^2 (J'J)^-1, with s^2 = SSR/(n - 5)  (so chi2/dof ~ 1 means the
    model fits to within the quoted spread).
    """
    obj = _HestonObjective(quotes)
    n = len(obj.mid)
    rng = np.random.default_rng(seed)

    def full_resid(x):
        r = obj(x)
        if feller_penalty > 0:
            p = HestonParams.from_array(x)
            r = np.append(r, feller_penalty * max(1.0 - p.feller, 0.0))
        return r

    # --- screening: random starts in the box, keep the best few
    iv = quotes["iv"].values
    v_short = float(np.mean(iv[quotes["T"].values == quotes["T"].min()]) ** 2)
    v_long = float(np.mean(iv[quotes["T"].values == quotes["T"].max()]) ** 2)
    cands = [np.array([2.0, v_long, 0.6, -0.7, v_short])] if x0 is None else [np.asarray(x0, float)]
    for _ in range(n_screen):
        cands.append(np.array([np.exp(rng.uniform(np.log(0.3), np.log(8))), v_long * rng.uniform(0.6, 1.8),
                               rng.uniform(0.2, 1.4), rng.uniform(-0.95, -0.2), v_short * rng.uniform(0.6, 1.6)]))
    cands = [np.clip(c, HESTON_LB + 1e-6, HESTON_UB - 1e-6) for c in cands]
    costs = np.array([np.sum(full_resid(c) ** 2) for c in cands])
    starts = [cands[i] for i in np.argsort(costs)[:n_starts]]

    best = None
    for i, x_init in enumerate(starts):
        res = least_squares(full_resid, x_init, bounds=(HESTON_LB, HESTON_UB), method="trf",
                            x_scale=np.array([1.0, 0.05, 0.5, 0.5, 0.05]), xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=200)
        if verbose:
            print(f"  start {i}: cost={res.cost:.3f}  x={np.round(res.x, 4)}")
        if best is None or res.cost < best.cost:
            best = res

    p = HestonParams.from_array(best.x)
    r = obj(best.x)
    dof = max(n - 5, 1)
    chi2 = float(np.sum(r**2) / dof)
    J = best.jac[:n]
    try:
        cov = chi2 * np.linalg.inv(J.T @ J)
        se = dict(zip(PARAM_NAMES, np.sqrt(np.maximum(np.diag(cov), 0.0))))
    except np.linalg.LinAlgError:
        se = {k: np.nan for k in PARAM_NAMES}
    out = quotes.copy()
    model_px = obj.prices(best.x)
    out["model_price"] = model_px
    out["model_iv"] = implied_vol(model_px, out["F"].values, out["strike"].values, out["T"].values, out["cp"].values, out["D"].values)
    out["iv_err"] = out["model_iv"] - out["iv"]
    rmse = 1e4 * float(np.sqrt(np.nanmean(out["iv_err"] ** 2)))
    return HestonFit(p, rmse, n, chi2, se, bool(best.success), out)


def heston_implied_surface(p: HestonParams, curve, maturities, n_k=41, min_width=0.12):
    """Heston-implied SVI surface on a maturity grid (used to build the Heston-consistent Dupire surface)."""
    import pandas as pd
    from .surface import fit_surface

    rows = []
    for T in maturities:
        F, D = float(curve.forward(T)), float(curve.discount(T))
        sd = np.sqrt(max(p.v0, p.theta)) * np.sqrt(T)
        w = float(np.clip(max(min_width, 3.5 * sd), min_width, 0.9))
        k = np.linspace(-1.1 * w, 0.8 * w, n_k)
        K = F * np.exp(k)
        cp = np.where(k >= 0, 1, -1)
        px = heston_prices(p, F, K, T, D, cp)
        iv = implied_vol(px, F, K, T, cp, D)
        ok = np.isfinite(iv)
        rows.append(pd.DataFrame({"T": T, "k": k[ok], "iv": iv[ok], "iv_tol": 0.0005}))
    return fit_surface(pd.concat(rows, ignore_index=True))
