"""Fractional series bases and residual operators for QRPSM prototype.

Conventions (important, see README):
- ``published`` convention for Example 1, Case 1 (Bayrak & Demir 2018, Table 1):
  B_m(x) = sum_{k=2m}^{K} x^{k-m*beta} / Gamma(1+k-m*beta).
  With K=9 this reproduces all 96 published Table-1 entries to rounding.
  It is NOT the standard Caputo derivative D_x^{m beta} e^x, whose series
  starts at k = ceil(m*beta).  Both conventions are implemented so the
  difference can be reported honestly.
- Termwise Caputo differentiation of a power x^p / Gamma(p+1) is taken as
  0 for p < ceil(beta) and x^{p-beta} / Gamma(p+1-beta) otherwise.  This is
  the rule consistent with the published tables and avoids the singular
  formal terms (negative powers / gamma poles) that a naive analytic
  continuation produces.
"""
from __future__ import annotations

import math
from math import ceil, gamma

import numpy as np


def _gamma_pole(z: float) -> bool:
    return abs(z - round(z)) < 1e-10 and z <= 0


def B_m(x, m: int, beta: float, kmax: int = 40, convention: str = "published"):
    """Coefficient function B_m(x) in u = sum_m B_m(x) t^{m alpha}/Gamma(1+m alpha).

    B_0(x) = e^x (series to kmax).  For m >= 1 see module docstring.
    ``x`` may be a scalar or a numpy array.
    """
    x = np.asarray(x, dtype=float)
    if m == 0:
        lo = 0
    elif convention == "published":
        lo = 2 * m
    elif convention == "caputo":
        lo = ceil(m * beta - 1e-12)
    else:
        raise ValueError(convention)
    out = np.zeros_like(x)
    for k in range(lo, kmax + 1):
        p = k - m * beta
        if _gamma_pole(1.0 + p):
            continue
        out = out + x ** p / gamma(1.0 + p)
    return out


def Dx_beta_B_m(x, m: int, beta: float, kmax: int = 40,
                convention: str = "published"):
    """D_x^beta B_m(x), termwise with the drop rule p < ceil(beta) -> 0."""
    x = np.asarray(x, dtype=float)
    lo = 0 if m == 0 else (2 * m if convention == "published"
                           else ceil(m * beta - 1e-12))
    out = np.zeros_like(x)
    for k in range(lo, kmax + 1):
        p = k - m * beta
        if p < ceil(beta - 1e-12) - 1e-12:
            continue
        if _gamma_pole(1.0 + p - beta):
            continue
        out = out + x ** (p - beta) / gamma(1.0 + p - beta)
    return out


def dB_m_dx(x, m: int, beta: float, kmax: int = 40,
            convention: str = "published"):
    """Ordinary derivative d/dx B_m(x), termwise."""
    x = np.asarray(x, dtype=float)
    lo = 0 if m == 0 else (2 * m if convention == "published"
                           else ceil(m * beta - 1e-12))
    out = np.zeros_like(x)
    for k in range(lo, kmax + 1):
        p = k - m * beta
        if abs(p) < 1e-14:
            continue
        out = out + p * x ** (p - 1.0) / gamma(1.0 + p)
    return out


def ex1_term(x, t, m: int, alpha: float, beta: float, kmax: int = 40,
             convention: str = "published"):
    """m-th term of the Example-1 Case-1 series (m=0 is the initial term)."""
    if m == 0:
        return B_m(x, 0, beta, kmax=kmax, convention=convention)
    return (B_m(x, m, beta, kmax=kmax, convention=convention)
            * t ** (m * alpha) / gamma(1.0 + m * alpha))


def ex1_u(x, t, alpha: float, beta: float, M: int, coeffs=None,
          kmax: int = 40, convention: str = "published"):
    """Truncated Example-1 series sum_{m=0}^{M} c_m * term_m, c_0 = 1."""
    u = ex1_term(x, t, 0, alpha, beta, kmax, convention)
    for m in range(1, M + 1):
        c = 1.0 if coeffs is None else coeffs[m - 1]
        u = u + c * ex1_term(x, t, m, alpha, beta, kmax, convention)
    return u


# ---------------------------------------------------------------- Example 2
def ex2_terms(alpha: float, beta: float):
    """Terms T_r(x,t) = a_r(x) t^{e_r} / Gamma(1+e_r), r = 1..4 (Eq. (110)).

    Returns list of dicts with a(x), D_x^beta a(x) and exponent e.
    u = 1 + sum_r c_r T_r, classical c_r = 1.
    """
    def const(v):
        return lambda x: np.full_like(np.asarray(x, dtype=float), v)

    return [
        dict(name="(1,0)", e=alpha,
             a=lambda x: np.asarray(x, dtype=float),
             Da=const(0.0)),
        dict(name="(1,1)", e=1.0 + alpha,
             a=lambda x: np.asarray(x, dtype=float) ** 2,
             Da=lambda x: 2.0 * np.asarray(x, dtype=float) ** (2.0 - beta)
             / gamma(3.0 - beta)),
        dict(name="(1,2)", e=2.0 + alpha,
             a=lambda x: np.asarray(x, dtype=float) ** 3 - 2.0,
             Da=lambda x: 6.0 * np.asarray(x, dtype=float) ** (3.0 - beta)
             / gamma(4.0 - beta)),
        dict(name="(2,1)", e=1.0 + 2.0 * alpha,
             a=lambda x: 2.0 * np.asarray(x, dtype=float) ** (2.0 - beta)
             / gamma(3.0 - beta),
             Da=const(0.0)),  # power 2-beta < ceil(beta): dropped
    ]


def ex2_u(x, t, alpha: float, beta: float, coeffs=None):
    u = np.ones_like(np.asarray(x, dtype=float) * np.asarray(t, dtype=float))
    for r, term in enumerate(ex2_terms(alpha, beta)):
        c = 1.0 if coeffs is None else coeffs[r]
        u = u + c * term["a"](x) * t ** term["e"] / gamma(1.0 + term["e"])
    return u


def ex2_source(x, t):
    return x * np.exp(x * t) - t ** 2 * np.exp(x * t)


# ------------------------------------------------- nonlinear manufactured case
def Dt_alpha_exp(t, alpha: float, kmax: int = 60):
    """Caputo D_t^alpha e^t = sum_{k>=ceil(alpha)} t^{k-alpha}/Gamma(1+k-alpha)."""
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    for k in range(ceil(alpha - 1e-12), kmax + 1):
        out = out + t ** (k - alpha) / gamma(1.0 + k - alpha)
    return out


def Dx_beta_exp(x, beta: float, kmax: int = 60):
    """Caputo D_x^beta e^x = sum_{k>=ceil(beta)} x^{k-beta}/Gamma(1+k-beta)."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    for k in range(ceil(beta - 1e-12), kmax + 1):
        out = out + x ** (k - beta) / gamma(1.0 + k - beta)
    return out


def nonlinear_source(x, t, alpha: float, beta: float):
    """f for D_t^alpha u = D_x^beta u + u*u_x + f with exact u = e^{x+t}.

    f = D_t^alpha e^{x+t} - D_x^beta e^{x+t} - e^{2x+2t}
      = e^x D_t^alpha e^t - e^t D_x^beta e^x - e^{2(x+t)}.
    At alpha=1, beta=2 this reduces to f = -e^{2(x+t)} (checked in tests).
    """
    return (np.exp(x) * Dt_alpha_exp(t, alpha)
            - np.exp(t) * Dx_beta_exp(x, beta)
            - np.exp(2.0 * (x + t)))


def series_manufactured_source(x, t, alpha: float, beta: float,
                               M_ref: int = 16):
    """f for D_t^alpha u = D_x^beta u + u*u_x + f with manufactured exact
    solution u*(x,t) = sum_{m=0}^{M_ref} B_m(x) t^{m alpha}/Gamma(1+m alpha)
    (published-convention basis).  f = D_t^alpha u* - D_x^beta u* - u* u*_x,
    evaluated termwise.  At alpha=1, beta=2, u* = e^{x+t} up to the
    M_ref truncation tail and f = -e^{2(x+t)} up to the same tail
    (verified numerically in tests).  Using u* itself as the manufactured
    solution makes the classical coefficients c_m = 1 a fair warm start;
    with u* = e^{x+t} at fractional orders they are not (the fractional
    series does not sum to e^{x+t})."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    u = ex1_u(x, t, alpha, beta, M_ref)
    Dt = np.zeros_like(u)
    Dx = Dx_beta_B_m(x, 0, beta)
    ux = dB_m_dx(x, 0, beta)
    for m in range(1, M_ref + 1):
        Bm = B_m(x, m, beta)
        Dt = Dt + Bm * t ** ((m - 1) * alpha) / gamma(1 + (m - 1) * alpha)
        Dx = Dx + Dx_beta_B_m(x, m, beta) * t ** (m * alpha) \
            / gamma(1 + m * alpha)
        ux = ux + dB_m_dx(x, m, beta) * t ** (m * alpha) \
            / gamma(1 + m * alpha)
    return Dt - Dx - u * ux
