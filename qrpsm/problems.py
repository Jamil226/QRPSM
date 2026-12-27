"""Residual-minimisation problems: precomputed basis matrices on a grid.

Each problem is u(c) = u0 + sum_r c_r * phi_r(x,t), classical c_r = 1.
Residual Res(c) is affine in c for the linear examples and quadratic for
the nonlinear manufactured example (through u*u_x).  Cost:
    J(c) = mean(Res^2) + lambda_side * mean(side-condition mismatch^2)
on a uniform collocation grid x in [x_min, 1], t in [0, 1].
x_min = 0.05 because d/dx of the fractional basis is singular at x = 0
(e.g. B_1 contains x^{2-beta}); this restriction is stated in all reports.
"""
from __future__ import annotations

from math import gamma

import numpy as np

from . import basis


class Problem:
    def __init__(self, name, alpha, beta, n_grid=13, x_min=0.05,
                 lambda_side=10.0):
        self.name = name
        self.alpha = alpha
        self.beta = beta
        self.lambda_side = lambda_side
        xs = np.linspace(x_min, 1.0, n_grid)
        ts = np.linspace(0.0, 1.0, n_grid)
        X, T = np.meshgrid(xs, ts)
        self.X, self.T = X.ravel(), T.ravel()
        self.xs, self.ts = xs, ts
        # filled by subclasses: u0, Phi (R,N), DtPhi, DxPhi, Ux0, UxPhi,
        # source (N,), side matrices S0, SPhi (R,Ns), side_target
        self.nonlinear = False

    # -- evaluation ------------------------------------------------------
    def u_grid(self, c, X=None, T=None):
        raise NotImplementedError

    def residual(self, c):
        c = np.asarray(c, dtype=float)
        res = (self.Dt0 + c @ self.DtPhi) - (self.Dx0 + c @ self.DxPhi) \
            - self.source
        if self.nonlinear:
            u = self.u0 + c @ self.Phi
            ux = self.Ux0 + c @ self.UxPhi
            res = res - u * ux
        return res

    def side_mismatch(self, c):
        c = np.asarray(c, dtype=float)
        return (self.S0 + c @ self.SPhi) - self.side_target

    def cost(self, c):
        r = self.residual(c)
        s = self.side_mismatch(c)
        return float(np.mean(r ** 2) + self.lambda_side * np.mean(s ** 2))

    def residual_rms(self, c):
        return float(np.sqrt(np.mean(self.residual(c) ** 2)))

    def cost_and_grad(self, c):
        """Analytic gradient of J w.r.t. c (for classical optimisers)."""
        c = np.asarray(c, dtype=float)
        r = self.residual(c)
        # Jacobian of residual: rows r, columns c
        J = self.DtPhi - self.DxPhi          # (R, N)
        if self.nonlinear:
            u = self.u0 + c @ self.Phi
            ux = self.Ux0 + c @ self.UxPhi
            J = J - (self.Phi * ux[None, :] + self.UxPhi * u[None, :])
        s = self.side_mismatch(c)
        grad = (2.0 / len(r)) * (J @ r) \
            + self.lambda_side * (2.0 / len(s)) * (self.SPhi @ s)
        return self.cost(c), grad

    def error_vs(self, c, reference_fn, n=41, x_min=0.05):
        xs = np.linspace(x_min, 1.0, n)
        ts = np.linspace(0.0, 1.0, n)
        X, T = np.meshgrid(xs, ts)
        err = self.u_grid(c, X.ravel(), T.ravel()) \
            - reference_fn(X.ravel(), T.ravel())
        return dict(rms=float(np.sqrt(np.mean(err ** 2))),
                    max=float(np.max(np.abs(err))))


class Ex1Problem(Problem):
    """Example 1, Case 1 series basis, M correction coefficients c_1..c_M."""

    def __init__(self, alpha=0.5, beta=1.5, M=5, **kw):
        super().__init__(f"ex1_alpha{alpha}_beta{beta}", alpha, beta, **kw)
        self.M = M
        X, T = self.X, self.T
        self.u0 = basis.B_m(X, 0, beta)
        self.Dt0 = np.zeros_like(X)
        self.Dx0 = basis.Dx_beta_B_m(X, 0, beta)
        self.Ux0 = basis.dB_m_dx(X, 0, beta)
        Phi, Dt, Dx, Ux = [], [], [], []
        for m in range(1, M + 1):
            Bm = basis.B_m(X, m, beta)
            Phi.append(Bm * T ** (m * alpha) / gamma(1 + m * alpha))
            Dt.append(Bm * T ** ((m - 1) * alpha)
                      / gamma(1 + (m - 1) * alpha))
            Dx.append(basis.Dx_beta_B_m(X, m, beta)
                      * T ** (m * alpha) / gamma(1 + m * alpha))
            Ux.append(basis.dB_m_dx(X, m, beta)
                      * T ** (m * alpha) / gamma(1 + m * alpha))
        self.Phi, self.DtPhi = np.array(Phi), np.array(Dt)
        self.DxPhi, self.UxPhi = np.array(Dx), np.array(Ux)
        self.source = np.zeros_like(X)
        # side condition u(x,0) = e^x (satisfied identically; kept in J)
        xs = np.linspace(0.05, 1.0, 13)
        self.S0 = basis.B_m(xs, 0, beta)
        self.SPhi = np.zeros((M, len(xs)))
        self.side_target = np.exp(xs)

    def u_grid(self, c, X=None, T=None):
        if X is None:
            return self.u0 + np.asarray(c) @ self.Phi
        return basis.ex1_u(X, T, self.alpha, self.beta, self.M, coeffs=c)

    def reference(self, X, T):
        """High-order published-convention series (M=16): a reference, not
        an exact fractional solution (none is known in closed form here)."""
        return basis.ex1_u(X, T, self.alpha, self.beta, 16)


class Ex2Problem(Problem):
    """Example 2 terms T_1..T_4 (Eq. (110)); default alpha=1, beta=2 so the
    exact solution e^{x t} is available for true-error reporting."""

    def __init__(self, alpha=1.0, beta=2.0, **kw):
        super().__init__(f"ex2_alpha{alpha}_beta{beta}", alpha, beta, **kw)
        self.M = 4
        X, T = self.X, self.T
        self.u0 = np.ones_like(X)
        self.Dt0 = np.zeros_like(X)
        self.Dx0 = np.zeros_like(X)
        self.Ux0 = np.zeros_like(X)
        Phi, Dt, Dx, Ux = [], [], [], []
        for term in basis.ex2_terms(alpha, beta):
            e = term["e"]
            Phi.append(term["a"](X) * T ** e / gamma(1 + e))
            Dt.append(term["a"](X) * T ** (e - alpha)
                      / gamma(1 + e - alpha))
            Dx.append(term["Da"](X) * T ** e / gamma(1 + e))
            Ux.append(np.zeros_like(X))
        self.Phi, self.DtPhi = np.array(Phi), np.array(Dt)
        self.DxPhi, self.UxPhi = np.array(Dx), np.array(Ux)
        self.source = basis.ex2_source(X, T)
        # side conditions u(x,0)=1 and u(0,t)=1
        xs = np.linspace(0.05, 1.0, 13)
        ts = np.linspace(0.0, 1.0, 13)
        s0 = np.concatenate([np.ones_like(xs), np.ones_like(ts)])
        sphi = np.zeros((4, len(xs) + len(ts)))
        for r, term in enumerate(basis.ex2_terms(alpha, beta)):
            e = term["e"]
            sphi[r, len(xs):] = term["a"](np.zeros_like(ts)) \
                * ts ** e / gamma(1 + e)
        self.S0 = s0
        self.SPhi = sphi
        self.side_target = np.ones_like(s0)

    def u_grid(self, c, X=None, T=None):
        if X is None:
            return self.u0 + np.asarray(c) @ self.Phi
        return basis.ex2_u(X, T, self.alpha, self.beta, coeffs=c)

    def reference(self, X, T):
        return np.exp(X * T)  # exact only at alpha=1, beta=2


class NonlinearProblem(Ex1Problem):
    """D_t^alpha u = D_x^beta u + u u_x + f (manufactured, nonlinear).

    Exact solution u* is the M_ref=16 published-convention series itself
    (basis.series_manufactured_source); at alpha=1, beta=2 this is
    e^{x+t} and f = -e^{2(x+t)}.  Same basis as Example 1, truncated at
    M < M_ref, classical coefficients c_m = 1 warm start, then global
    residual minimisation (sequential extraction does not apply directly
    once the nonlinear term couples the coefficients).
    """

    def __init__(self, alpha=0.5, beta=1.5, M=5, **kw):
        super().__init__(alpha, beta, M, **kw)
        self.name = f"nonlinear_alpha{alpha}_beta{beta}"
        self.nonlinear = True
        self.source = basis.series_manufactured_source(
            self.X, self.T, alpha, beta, M_ref=16)

    def reference(self, X, T):
        if self.alpha == 1.0 and self.beta == 2.0:
            return np.exp(X + T)
        return basis.ex1_u(X, T, self.alpha, self.beta, 16)
