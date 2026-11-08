"""
Stationary non-local Klausmeier--Gray--Scott (KGS) model with an asymmetric
dispersal kernel on a bounded 1D habitat Omega = (0, L).

    0 = d_v L v + v^2 w - B v                      (vegetation)
    0 = d_w w'' - v^2 w - w + A,   w'(0)=w'(L)=0   (water)

with the asymmetric, mass-conserving (Neumann-type) operator

    L v(x) = int_Omega J(x,y) v(y) dy - b(x) v(x),   b(x) = int_Omega J(y,x) dy,
    J(x,y) = w_fun(x) - w_fun(y) + j(x,y) + a(x).

Notation follows Section 2 of the paper. The welfare function is called
`welfare` here to avoid a clash with the water density `w`.

Discretisation: cell-centred finite volumes, N cells of width h = L/N.
  * non-local part: midpoint quadrature, K_ij = J(x_i,x_j) h,
    b_i = sum_j J(x_j,x_i) h  -> sum_i (L v)_i h = 0 exactly (discrete
    conservation of mass, Theorem 2.2);
  * water: standard 3-point Laplacian with reflecting (Neumann) ghost cells,
    also conservative.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ---------------------------------------------------------------------------
# Habitat quality ("welfare") profiles omega(x) in [0, 1]
# ---------------------------------------------------------------------------
def welfare_profile(kind: str, L: float, width: float = 2.0) -> Callable[[np.ndarray], np.ndarray]:
    """Return a dimensionless habitat-quality profile omega: [0,L] -> [0,1]."""
    if kind == "bump":          # one favourable site (e.g. a run-on depression)
        return lambda x: np.exp(-((x - 0.5 * L) ** 2) / (2.0 * width ** 2))
    if kind == "gradient":      # monotone quality gradient (e.g. downslope seed transport)
        return lambda x: x / L
    if kind == "two_patches":   # two favourable sites of unequal quality
        return lambda x: (np.exp(-((x - 0.3 * L) ** 2) / (2.0 * width ** 2))
                          + 0.6 * np.exp(-((x - 0.75 * L) ** 2) / (2.0 * width ** 2)))
    if kind == "flat":
        return lambda x: np.zeros_like(x)
    raise ValueError(f"unknown welfare profile '{kind}'")


def gaussian_journey(sigma: float) -> Callable[[np.ndarray], np.ndarray]:
    """Symmetric journey kernel j(x,y) = G_sigma(x-y) (unit mass on R)."""
    c = 1.0 / (np.sqrt(2.0 * np.pi) * sigma)
    return lambda z: c * np.exp(-0.5 * (z / sigma) ** 2)


def laplace_journey(sigma: float) -> Callable[[np.ndarray], np.ndarray]:
    """Fat-tailed journey kernel with variance sigma^2."""
    lam = np.sqrt(2.0) / sigma
    return lambda z: 0.5 * lam * np.exp(-lam * np.abs(z))


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class KGSParams:
    A: float = 1.8            # rainfall
    B: float = 0.45           # plant mortality
    d_v: float = 1.0          # seed dispersal rate
    d_w: float = 2.0          # water diffusion (ecologically d_w > d_v)
    L: float = 20.0           # habitat length
    N: int = 200              # number of cells
    sigma: float = 1.0        # dispersal distance (std of journey kernel)
    journey: str = "gaussian"  # 'gaussian' | 'laplace'
    welfare: str = "bump"     # habitat-quality profile
    welfare_width: float = 2.0
    delta: float = 0.0        # asymmetry strength (delta = 0: symmetric kernel)

    def copy(self, **kw) -> "KGSParams":
        d = dict(self.__dict__)
        d.update(kw)
        return KGSParams(**d)


# ---------------------------------------------------------------------------
# Discrete model
# ---------------------------------------------------------------------------
class KGSModel:
    """Discrete stationary KGS problem; unknown U = (v, w) in R^{2N}."""

    def __init__(self, p: KGSParams):
        self.p = p
        N, L = p.N, p.L
        self.h = h = L / N
        self.x = x = (np.arange(N) + 0.5) * h

        # kernel decomposition J = welfare(x) - welfare(y) + j(x,y) + a(x)
        omega = welfare_profile(p.welfare, L, p.welfare_width)(x)
        self.omega = omega
        # welfare = (delta/|Omega|) * omega,  a = (delta/|Omega|) * max(omega)
        # -> J >= j >= 0 and Gamma(x) = 2 delta (omega - mean omega)
        self.welfare = (p.delta / L) * omega
        self.attract = (p.delta / L) * np.max(omega) * np.ones(N) if p.delta > 0 else np.zeros(N)
        jfun = gaussian_journey(p.sigma) if p.journey == "gaussian" else laplace_journey(p.sigma)
        X, Y = np.meshgrid(x, x, indexing="ij")
        self.J = (self.welfare[:, None] - self.welfare[None, :] + jfun(X - Y)
                  + self.attract[:, None])
        assert self.J.min() >= -1e-14, "kernel must be non-negative (A4)"

        self.K = self.J * h                       # (K v)_i = sum_j J_ij v_j h
        self.b = self.J.sum(axis=0) * h           # b_i = sum_j J_ji h
        self.Lmat = self.K - np.diag(self.b)      # dense non-local operator
        # asymmetry drift Gamma(x) = int (J(x,y) - J(y,x)) dy = L 1
        self.Gamma = self.Lmat @ np.ones(N)

        # Neumann Laplacian (cell-centred)
        main = -2.0 * np.ones(N)
        main[0] = main[-1] = -1.0
        off = np.ones(N - 1)
        self.Lap = sp.diags([off, main, off], [-1, 0, 1], format="csc") / h ** 2

    # -- constants of the kinetic (spatially uniform) problem -------------
    @staticmethod
    def kinetic_states(A: float, B: float):
        """Non-zero uniform states v_{*,2} <= v_{*,3} (None if A < 2B)."""
        disc = A * A - 4.0 * B * B
        if disc < 0:
            return None
        v2 = (A - np.sqrt(disc)) / (2 * B)
        v3 = (A + np.sqrt(disc)) / (2 * B)
        return (v2, A / (1 + v2 ** 2)), (v3, A / (1 + v3 ** 2))

    # -- water solution operator W(v) (Lemma 4.1) -------------------------
    def water(self, v: np.ndarray) -> np.ndarray:
        p = self.p
        if p.d_w == 0.0:
            return p.A / (1.0 + v ** 2)
        M = (-p.d_w * self.Lap + sp.diags(1.0 + v ** 2)).tocsc()
        return spla.spsolve(M, p.A * np.ones_like(v))

    # -- residual and Jacobian of the full system -------------------------
    def residual(self, U: np.ndarray) -> np.ndarray:
        p, N = self.p, self.p.N
        v, w = U[:N], U[N:]
        Fv = p.d_v * (self.Lmat @ v) + v * v * w - p.B * v
        Fw = p.d_w * (self.Lap @ w) - v * v * w - w + p.A
        return np.concatenate([Fv, Fw])

    def jacobian(self, U: np.ndarray) -> np.ndarray:
        p, N = self.p, self.p.N
        v, w = U[:N], U[N:]
        Jm = np.zeros((2 * N, 2 * N))
        Jm[:N, :N] = p.d_v * self.Lmat + np.diag(2 * v * w - p.B)
        Jm[:N, N:] = np.diag(v * v)
        Jm[N:, :N] = np.diag(-2 * v * w)
        Jm[N:, N:] = p.d_w * self.Lap.toarray() - np.diag(v * v + 1.0)
        return Jm

    # -- reduced single equation 0 = d_v L v + F(v) (Prop. 4.1) -----------
    def reduced_residual(self, v: np.ndarray) -> np.ndarray:
        p = self.p
        return p.d_v * (self.Lmat @ v) + v * v * self.water(v) - p.B * v

    # -- steady-state solver ---------------------------------------------
    def steady_state(self, U0: np.ndarray, tol: float = 1e-10, max_iter: int = 400,
                     dt0: float = 0.1, verbose: bool = False, newton: bool = False,
                     dt_max: float = 1e8):
        """Pseudo-transient continuation (implicit Euler with growing step,
        'switched evolution relaxation'), which follows the dynamics and thus
        converges to dynamically stable states, finished by Newton.
        With newton=True plain (damped) Newton is used instead; it converges to
        the steady state closest to U0 regardless of its stability."""
        U = np.maximum(U0.copy(), 0.0)
        I = np.eye(U.size)
        r = self.residual(U)
        rn0 = rn = np.linalg.norm(r, np.inf)
        dt = 1e300 if newton else dt0
        for it in range(max_iter):
            if rn < tol:
                return U, True, it
            Jm = self.jacobian(U)
            try:
                dU = np.linalg.solve(I / dt - Jm, r)
            except np.linalg.LinAlgError:
                dt *= 0.25
                continue
            Unew = np.maximum(U + dU, 0.0)
            rnew = self.residual(Unew)
            rnn = np.linalg.norm(rnew, np.inf)
            if np.isfinite(rnn):
                U, r = Unew, rnew
                if not newton:
                    dt = min(dt * max(0.5, min(10.0, rn / max(rnn, 1e-300))), dt_max)
                rn = rnn
            else:
                dt *= 0.25
            if verbose:
                print(f"  it {it:3d}  |F| = {rn:.3e}  dt = {dt:.2e}")
        return U, rn < tol, max_iter

    def stability(self, U: np.ndarray, return_vector: bool = False):
        """Largest real part of the spectrum of the linearisation at U.
        Negative => linearly asymptotically stable steady state."""
        ev, V = sla.eig(self.jacobian(U))
        k = int(np.argmax(ev.real))
        if return_vector:
            return float(ev[k].real), np.real(V[:, k])
        return float(ev[k].real)

    def integrate(self, U0: np.ndarray, T: float, dt: float = 0.05,
                  check_every: int = 200, tol: float = 1e-8):
        """IMEX time stepping of the evolution problem (non-local and reaction
        terms explicit, water diffusion and uptake implicit). Stops early when
        the residual drops below tol."""
        p, N = self.p, self.p.N
        v, w = U0[:N].copy(), U0[N:].copy()
        Lw = (-dt * p.d_w * self.Lap).tocsc()
        I = sp.identity(N, format="csc")
        for n in range(int(T / dt)):
            v = np.maximum(v + dt * (p.d_v * (self.Lmat @ v) + v * v * w - p.B * v), 0.0)
            w = spla.spsolve((I + Lw + sp.diags(dt * (v * v + 1.0))).tocsc(), w + dt * p.A)
            if n % check_every == 0:
                if np.linalg.norm(self.residual(np.concatenate([v, w])), np.inf) < tol:
                    break
        return np.concatenate([v, w])

    def stable_steady_state(self, U0: np.ndarray, tol: float = 1e-10, max_iter: int = 400,
                            kicks: int = 3, eps: float = 1e-2, T: float = 2000.0):
        """Linearly stable steady state. Pseudo-transient continuation with
        large steps acts like Newton and may land on an unstable state; then we
        kick the state along the unstable eigenvector, follow the true dynamics
        by IMEX time stepping and polish with Newton.
        Returns (U, converged, leading eigenvalue)."""
        U, ok, _ = self.steady_state(U0, tol=tol, max_iter=max_iter)
        if not ok:
            U = self.integrate(U0, T)
            U, ok, _ = self.steady_state(U, tol=tol, max_iter=max_iter, newton=True)
        s, vec = self.stability(U, return_vector=True)
        for k in range(kicks):
            if ok and s < 1e-9:
                break
            vec = vec / np.max(np.abs(vec))
            scale = eps * max(np.max(np.abs(U)), 1.0)
            U = self.integrate(np.maximum(U + scale * vec, 0.0), T * (k + 1))
            U, ok, _ = self.steady_state(U, tol=tol, max_iter=max_iter, newton=True)
            s, vec = self.stability(U, return_vector=True)
        return U, ok, s

    # -- diagnostics ------------------------------------------------------
    def mean(self, f: np.ndarray) -> float:
        return float(np.sum(f) * self.h / self.p.L)

    def water_budget_defect(self, U: np.ndarray) -> float:
        """Exact identity for stationary states (Prop. 4.2):
        B int v + int w = A |Omega|. Returns relative defect."""
        p, N = self.p, self.p.N
        v, w = U[:N], U[N:]
        lhs = p.B * v.sum() * self.h + w.sum() * self.h
        return abs(lhs - p.A * p.L) / (p.A * p.L)


def gamma_bounds(model: KGSModel):
    return float(model.Gamma.min()), float(model.Gamma.max())
