"""Continuation power flow and the point of collapse (the fold of the solution curve).

References
----------
Ajjarapu & Christy 1992, "The continuation power flow: a tool for steady state voltage
stability analysis": eq. (1), the flow equations reformulated with a load parameter
lambda that scales load and generation; the tangent predictor, the augmented Jacobian
[F_x, F_lambda; e_k^T] applied to the tangent t with t_k = +-1; eq. (2), the prediction
x* = x + sigma t; the corrector by local parameterization, eq. (3), the flow equations
augmented by x_k = eta with eta the predicted value, solved by Newton's method; eq. (4),
the continuation parameter re-chosen at every step as the component of largest tangent
magnitude, its sign carried into the next tangent; the critical point sensed by the
tangent's lambda component turning negative ("Sensing the critical point").
Canizares & Alvarado 1993, "Point of collapse and continuation methods for large AC/DC
systems", eq. (3): the fold is the solution of f(z, lambda) = 0, D_z f^T w = 0,
||w|| != 0, with the norm condition imposed by fixing one component of the left null
vector w (their infinity-norm version), solved by Newton's method; the Jacobian of this
extended system is nonsingular at a saddle-node, which is why Newton converges there
while the plain power flow fails.
MATPOWER manual 8.0, chapter 5, for the same continuation in PYPOWER's runcpf, the
independent implementation the tests compare against.
Greene, Dobson & Alvarado 1997, "Sensitivity of the loading margin to voltage collapse
with respect to arbitrary parameters", eq. (7) and appendix eq. (A6): at the fold the
left null vector w gives the first-order change of the loading margin with any parameter
p, w F_lambda dlambda* + w F_p dp = 0, so that one fold and one w serve every parameter.

For the mathematician
---------------------
The steady state is F(x, lambda) = 0 with x the angles and magnitudes and lambda a
scalar loading. Regular points of the solution set form a curve; at a fold the Jacobian
F_x is singular and lambda is stationary along the curve. Parameterizing the curve by
lambda fails at the fold, parameterizing it by whichever coordinate moves fastest
(local parameterization) does not, and that is all the continuation does. The fold
itself is a regular solution of the extended system in (x, lambda, w), so Newton's
method finds it to machine precision from a nearby point.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from numpy.typing import ArrayLike, NDArray

from gridnet.admittance import bus_admittance
from gridnet.network import Network
from gridnet.powerflow import (
    hessian_of_injections,
    jacobian,
    newton_raphson,
    reference_bus,
    setpoints,
)


@dataclass
class ContinuationResult:
    lam: NDArray[np.float64]        # loading factor per corrected point (1 = the network as given)
    vm: NDArray[np.float64]         # magnitudes, points x buses
    va: NDArray[np.float64]         # angles, points x buses
    sigma_min: NDArray[np.float64]  # smallest singular value of F_x per point (nan when not computed)
    nose: int                       # index of the point of largest lambda
    stopped: str                    # why the tracing ended


@dataclass
class FoldPoint:
    lam: float
    vm: NDArray[np.float64]
    va: NDArray[np.float64]
    w: NDArray[np.float64]          # left null vector of F_x at the fold
    sigma_min: float
    converged: bool
    iterations: int


def scaled(net: Network, lam: float) -> Network:
    """The network with every demand and every generation multiplied by `lam`
    (Ajjarapu & Christy eq. (1) with k_L = k_G = 1 at every bus, k_L S cos psi = P_Lb and
    the base-case power factor; their lambda, additive from 0, is this `lam` minus 1); the
    reference bus's generation is free in any case."""
    return replace(net, pd=net.pd * lam, qd=net.qd * lam, pg=net.pg * lam)


class _System:
    """F(x, lambda) = S(V) - lambda s_1 on the equations of the power flow, with s_1 the
    net injection of the network as given; F_lambda = -s_1 is constant."""

    def __init__(self, net: Network, vset, theta_ref: float, sparse: bool | None):
        n = net.n_bus
        self.n = n
        self.sparse = (n > 1000) if sparse is None else sparse
        self.Y = bus_admittance(net, sparse=self.sparse)
        self.ref = reference_bus(net)
        self.pv = np.flatnonzero(net.bus_type == 2)
        self.pq = np.flatnonzero(net.bus_type == 1)
        self.pvpq = np.concatenate([self.pv, self.pq])
        self.npvpq, self.npq = len(self.pvpq), len(self.pq)
        self.nx = self.npvpq + self.npq
        self.vset = setpoints(net) if vset is None else np.asarray(vset, dtype=float)
        self.theta_ref = float(theta_ref)
        s1 = (net.pg - net.pd) + 1j * (-net.qd)
        self.s1 = np.concatenate([s1.real[self.pvpq], s1.imag[self.pq]])

    def split(self, x, vm_fixed, va_fixed):
        va = va_fixed.copy(); vm = vm_fixed.copy()
        va[self.pvpq] = x[: self.npvpq]
        vm[self.pq] = x[self.npvpq :]
        return vm, va

    def join(self, vm, va):
        return np.concatenate([va[self.pvpq], vm[self.pq]])

    def base_vectors(self):
        vm = self.vset.copy(); va = np.zeros(self.n); va[self.ref] = self.theta_ref
        return vm, va

    def F(self, x, lam, vm_fixed, va_fixed):
        vm, va = self.split(x, vm_fixed, va_fixed)
        V = vm * np.exp(1j * va)
        S = V * np.conj(self.Y @ V)
        return np.concatenate([S.real[self.pvpq], S.imag[self.pq]]) - lam * self.s1, V

    def Fx(self, V):
        return jacobian(self.Y, V, self.pvpq, self.pq)

    def augmented(self, J, k):
        """[F_x, F_lambda; e_k^T] with F_lambda = -s_1 (Ajjarapu & Christy's augmented
        Jacobian of the tangent equation and of the corrector, eq. (3))."""
        m = self.nx + 1
        ek = np.zeros(m); ek[k] = 1.0
        if sps.issparse(J):
            col = sps.csc_matrix((-self.s1)[:, None])
            return sps.vstack([sps.hstack([J, col]), sps.csr_matrix(ek[None, :])], format="csc")
        A = np.empty((m, m))
        A[: self.nx, : self.nx] = J
        A[: self.nx, self.nx] = -self.s1
        A[self.nx, :] = ek
        return A

    @staticmethod
    def solve(A, rhs):
        if sps.issparse(A):
            return spla.spsolve(A, rhs)
        return np.linalg.solve(A, rhs)

    def sigma_min(self, J) -> float:
        if sps.issparse(J):
            if J.shape[0] > 3000:
                return float("nan")
            J = J.toarray()
        return float(np.linalg.svd(J, compute_uv=False)[-1])


def continuation(
    net: Network,
    vset: ArrayLike | None = None,
    lam_start: float = 1.0,
    step: float = 0.1,
    step_min: float = 1e-4,
    step_max: float | None = None,
    max_steps: int = 500,
    stop_lam: float | None = None,
    tol: float = 1e-10,
    theta_ref: float = 0.0,
    sparse: bool | None = None,
    with_sigma: bool = True,
    vm0: ArrayLike | None = None,
    va0: ArrayLike | None = None,
) -> ContinuationResult:
    """Trace the solution curve of the power flow in the loading factor from `lam_start`
    upward through the nose and back down the low-voltage branch (Ajjarapu & Christy 1992).

    The load and the generation of `net` are scaled together by lambda (`scaled`). Every
    corrected point is a power flow solution of `scaled(net, lam)` to `tol`. The step
    `step` along the tangent grows by half after an easy corrector step and halves after
    a failed one, between `step_min` and `step_max` (default 4 `step`). Tracing stops
    after `max_steps` points, when lambda falls below `stop_lam` (default `lam_start`)
    beyond the nose, when the step cannot be reduced further, or when a magnitude
    reaches zero. `sigma_min` holds the smallest singular value of the Jacobian at each
    point (nan above 3,000 unknowns on the sparse path; the dense path computes it at any
    size). `vm0`, `va0` start the power flow at `lam_start` (default the flat start), which
    decides the branch the curve starts on near the nose.
    """
    sysm = _System(net, vset, theta_ref, sparse)
    vm_fixed, va_fixed = sysm.base_vectors()
    base = newton_raphson(scaled(net, lam_start), vset=sysm.vset, tol=tol, theta_ref=theta_ref, sparse=sysm.sparse,
                          vm0=vm0, va0=va0)
    if not base.converged:
        raise ValueError("no power flow solution at lam_start")
    x = sysm.join(base.vm, base.va)
    lam = float(lam_start)
    stop_lam = lam_start if stop_lam is None else float(stop_lam)
    step_max = 4 * step if step_max is None else step_max
    k, sign = sysm.nx, 1.0                                   # start with lambda as the parameter
    lams, vms, vas, sigmas = [lam], [base.vm.copy()], [base.va.copy()], []
    _, V = sysm.F(x, lam, vm_fixed, va_fixed)
    J = sysm.Fx(V)
    sigmas.append(sysm.sigma_min(J) if with_sigma else float("nan"))
    sigma = float(step)
    passed_nose = False
    stopped = "max_steps"
    for _ in range(max_steps):
        # predictor: tangent with t_k = sign (Ajjarapu & Christy, the tangent equation)
        rhs = np.zeros(sysm.nx + 1); rhs[-1] = sign
        t = sysm.solve(sysm.augmented(J, k), rhs)
        if t[-1] < 0:
            passed_nose = True
        # the continuation parameter for this step (eq. 4) and its sign
        k = int(np.argmax(np.abs(t)))
        sign = float(np.sign(t[k])) or 1.0
        t = t / abs(t[k])
        # corrector with x_k fixed at its predicted value (eq. 3)
        while True:
            z = np.concatenate([x, [lam]]) + sigma * t
            ok = False
            for it in range(12):
                g, V = sysm.F(z[:-1], z[-1], vm_fixed, va_fixed)
                if np.max(np.abs(g)) < tol:
                    ok = True
                    break
                J = sysm.Fx(V)
                A = sysm.augmented(J, k)
                r = np.concatenate([g, [0.0]])
                try:
                    dz = sysm.solve(A, -r)
                except (np.linalg.LinAlgError, RuntimeError):
                    break
                if not np.all(np.isfinite(dz)):
                    break
                z = z + dz
            if ok:
                break
            sigma /= 2
            if sigma < step_min:
                break
        if not ok:
            stopped = "step below step_min"
            break
        x, lam = z[:-1], float(z[-1])
        vm, va = sysm.split(x, vm_fixed, va_fixed)
        if np.any(vm <= 0):
            stopped = "magnitude reached zero"
            break
        J = sysm.Fx(V)
        lams.append(lam); vms.append(vm); vas.append(va)
        sigmas.append(sysm.sigma_min(J) if with_sigma else float("nan"))
        if it <= 3:
            sigma = min(sigma * 1.5, step_max)
        if passed_nose and lam < stop_lam:
            stopped = "stop_lam reached on the low branch"
            break
    lams = np.array(lams)
    return ContinuationResult(lam=lams, vm=np.array(vms), va=np.array(vas), sigma_min=np.array(sigmas),
                              nose=int(np.argmax(lams)), stopped=stopped)


def _nose_refined(net, vset, lam0, theta_ref):
    """The point of largest lambda of the traced curve, re-traced twice around the nose
    with a tenth of the step, so that Newton on the extended system starts close to the
    fold (its basin is small where the curve turns sharply)."""
    res = continuation(net, vset=vset, lam_start=lam0, step=0.1, max_steps=5000, theta_ref=theta_ref, sparse=False,
                       with_sigma=False, stop_lam=lam0)
    lam, vm, va = float(res.lam[res.nose]), res.vm[res.nose], res.va[res.nose]
    step = 0.1
    for _ in range(2):
        k0 = max(res.nose - 1, 0)
        step /= 10
        # restarted from the traced point next to the nose: a flat start there may fail or find the other branch
        res = continuation(net, vset=vset, lam_start=float(res.lam[k0]), step=step, step_max=step, step_min=step / 100,
                           max_steps=400, theta_ref=theta_ref, sparse=False, with_sigma=False,
                           stop_lam=float(res.lam[k0]) - 1e-9, vm0=res.vm[k0], va0=res.va[k0])
        if res.lam.max() >= lam:
            lam, vm, va = float(res.lam[res.nose]), res.vm[res.nose], res.va[res.nose]
    return lam, vm, va


def _extended_newton(residual, hessian, flam: NDArray, x: NDArray, lam: float, J0: NDArray,
                    tol: float = 1e-10, max_iter: int = 30, stats: dict | None = None):
    """Newton's method on the extended system of Canizares & Alvarado 1993, eq. (3), for any
    equations F(x, lambda) = 0 with F_lambda constant: F = 0, F_x^T w = 0, w_m = 1, with w
    started at the left singular vector of the smallest singular value of `J0` = F_x at the
    start and m the index of its largest component. The Jacobian of the extended system is
        [F_x, F_lambda, 0; H(w), 0, F_x^T; 0, 0, e_m^T],
    with H(w) the Hessian of w^T F in x (the derivative of F_x^T w). Newton's step is damped by
    backtracking on the residual norm until the residual decreases (a safeguard only; near the
    fold the full step is taken and convergence is quadratic); if no step of at least 1e-4
    times Newton's lowers it, the iteration stops there, unconverged.

    `residual(x, lam, w)` returns (F, F_x, state) with F_x dense, `hessian(state, w)` the dense
    H(w). Returns (x, lam, w, F_x, converged, iterations); `iterations` counts the steps taken,
    the residual is tested before each step and after the last one. A dict passed as `stats`
    receives the step lengths taken ("alphas"; 1 for a full Newton step). Shared by
    `fold_point` and `gridnet.limits.fold_direct`."""
    nx = len(x)
    U, _, _ = np.linalg.svd(J0)
    w = U[:, -1]
    m = int(np.argmax(np.abs(w)))
    w = w / w[m]
    em = np.zeros(nx); em[m] = 1.0

    def extended(x_, lam_, w_):
        g, J_, state_ = residual(x_, lam_, w_)
        return np.concatenate([g, J_.T @ w_, [w_[m] - 1.0]]), J_, state_

    converged, it = False, 0
    r, J, state = extended(x, lam, w)
    for it in range(max_iter + 1):
        if np.max(np.abs(r)) < tol:
            converged = True
            break
        if it == max_iter:
            break
        A = np.zeros((2 * nx + 1, 2 * nx + 1))
        A[:nx, :nx] = J
        A[:nx, nx] = flam
        A[nx:2 * nx, :nx] = hessian(state, w)
        A[nx:2 * nx, nx + 1:] = J.T
        A[2 * nx, nx + 1:] = em
        try:
            dz = np.linalg.solve(A, -r)
        except np.linalg.LinAlgError:
            break
        norm0, alpha = np.linalg.norm(r), 1.0
        while True:
            x1, lam1, w1 = x + alpha * dz[:nx], lam + alpha * dz[nx], w + alpha * dz[nx + 1:]
            r1, J1, state1 = extended(x1, lam1, w1)
            if np.all(np.isfinite(r1)) and np.linalg.norm(r1) < norm0:
                break
            alpha /= 2
            if alpha < 1e-4:
                break
        if alpha < 1e-4:
            break                                      # no step lowers the residual: stop where we are
        if stats is not None:
            stats.setdefault("alphas", []).append(alpha)
        x, lam, w, r, J, state = x1, lam1, w1, r1, J1, state1
    return x, lam, w, J, converged, it


def fold_point(
    net: Network,
    vset: ArrayLike | None = None,
    lam0: float = 1.0,
    vm0: ArrayLike | None = None,
    va0: ArrayLike | None = None,
    tol: float = 1e-10,
    max_iter: int = 30,
    theta_ref: float = 0.0,
) -> FoldPoint:
    """The fold (point of collapse) by Newton's method on the extended system of
    Canizares & Alvarado 1993, eq. (3): F(x, lambda) = 0, F_x^T w = 0, w_m = 1, with
    m the index of the largest component of the left null vector. The derivative of
    F_x^T w with respect to x is the Hessian of w^T F, exact from Zimmerman's
    Technical Note 2 (`hessian_of_injections`). The iteration, with its damping, is
    `_extended_newton`. `iterations` counts the steps taken.

    Without a start (`vm0`, `va0`) the continuation is run from `lam0` to its nose, then
    re-traced twice around the nose with a tenth of the step, and Newton starts at the
    point of largest lambda with w the left singular vector of the smallest singular
    value.
    """
    sysm = _System(net, vset, theta_ref, sparse=False)
    vm_fixed, va_fixed = sysm.base_vectors()
    if vm0 is None or va0 is None:
        lam, vm, va = _nose_refined(net, vset, lam0, theta_ref)
    else:
        lam, vm, va = float(lam0), np.asarray(vm0, dtype=float), np.asarray(va0, dtype=float)
    x = sysm.join(vm, va)
    _, V = sysm.F(x, lam, vm_fixed, va_fixed)

    def residual(x_, lam_, w_):
        g, V_ = sysm.F(x_, lam_, vm_fixed, va_fixed)
        return g, np.asarray(sysm.Fx(V_)), V_

    def hessian(V_, w_):
        w_p = np.zeros(sysm.n); w_q = np.zeros(sysm.n)
        w_p[sysm.pvpq] = w_[: sysm.npvpq]
        w_q[sysm.pq] = w_[sysm.npvpq :]
        return hessian_of_injections(sysm.Y, V_, w_p, w_q, sysm.pvpq, sysm.pq)

    x, lam, w, _, converged, it = _extended_newton(residual, hessian, -sysm.s1, x, lam, np.asarray(sysm.Fx(V)),
                                                   tol=tol, max_iter=max_iter)
    vm, va = sysm.split(x, vm_fixed, va_fixed)
    _, V = sysm.F(x, lam, vm_fixed, va_fixed)
    sigma = float(np.linalg.svd(np.asarray(sysm.Fx(V)), compute_uv=False)[-1])
    if not converged:
        warnings.warn(f"fold_point did not converge in {it} iterations (tol {tol:g}); the point returned is not a fold",
                      RuntimeWarning, stacklevel=2)
    return FoldPoint(lam=float(lam), vm=vm, va=va, w=w, sigma_min=sigma, converged=converged, iterations=it)


@dataclass
class MarginSensitivity:
    """Sensitivity of the loading limit to an extra, unscaled injection at every bus.

    `active[i]` is d lambda_max / d p for an active injection p (generation positive, in
    per unit) at bus i, `reactive[i]` the same for a reactive injection; nan where the
    quantity is not a parameter of the equations (the slack bus, and the reactive
    injection at a generator bus, whose magnitude is held; `gridnet.limits.limit_sensitivity`
    reports 0 there, the effect on the loading of an injection the balancing or the
    voltage-holding generator absorbs). `margin_mw` is the loading
    margin (lambda_max - 1) times the base demand in megawatts, and
    `margin_per_mw_active[i]` (`margin_per_mw_reactive[i]`) the megawatts of margin gained
    per megawatt (megavar) injected at bus i, the base demand times the sensitivity.
    """
    active: NDArray[np.float64]
    reactive: NDArray[np.float64]
    margin_mw: float
    margin_per_mw_active: NDArray[np.float64]
    margin_per_mw_reactive: NDArray[np.float64]


def margin_sensitivity(net: Network, fold: FoldPoint, vset: ArrayLike | None = None,
                       theta_ref: float = 0.0) -> MarginSensitivity:
    """The linear sensitivity of the loading limit lambda_max to the injections, from the
    left null vector at the fold (Greene, Dobson & Alvarado 1997, eq. (7)).

    The equations are F(x, lambda, p) = S(V) - lambda s_1 - p u_i for an extra injection p
    at bus i that does not scale with lambda (u_i the unit vector of bus i's equation).
    Differentiating F = 0 and F_x^T w = 0 along the curve of folds in p and multiplying by
    w kills the F_x term (Greene et al., eq. (5) to (7)):
        w^T F_lambda dlambda* + w^T F_p dp = 0,  dlambda*/dp = -(w^T F_p) / (w^T F_lambda),
    with F_lambda = -s_1 and F_p = -u_i, so dlambda*/dp_i = -w_i / (w^T s_1). The same w
    serves every bus and both the active and the reactive injection.
    """
    sysm = _System(net, vset, theta_ref, sparse=False)
    w = np.asarray(fold.w, dtype=float)
    denom = float(w @ sysm.s1)
    active = np.full(net.n_bus, np.nan)
    reactive = np.full(net.n_bus, np.nan)
    active[sysm.pvpq] = -w[: sysm.npvpq] / denom
    reactive[sysm.pq] = -w[sysm.npvpq :] / denom
    demand = float(net.pd.sum())
    return MarginSensitivity(
        active=active, reactive=reactive,
        margin_mw=(fold.lam - 1.0) * demand * net.base_mva,
        margin_per_mw_active=active * demand, margin_per_mw_reactive=reactive * demand,
    )


# --- the solution curve in rectangular coordinates -----------------------------------------------
#
# Polar coordinates stop where a magnitude reaches zero, since the angle of that bus is then
# undefined (`continuation` ends with "magnitude reached zero"). In the rectangular form
# V_i = e_i + j f_i of Mehta, Nguyen & Turitsyn 2016, Sec. II, the form in which the solutions of
# the fourteen-bus system are counted (studies/statics/solution_set), the equations are polynomial and
# regular at V_i = 0, and the curve passes through such a point with the angle of the bus turned by
# half a turn. The tracing below is Keller's pseudo-arc-length continuation (Keller 1977, "Numerical
# solution of bifurcation and nonlinear eigenvalue problems", in Rabinowitz, Applications of
# Bifurcation Theory, the predictor along the tangent and the corrector with the step constrained
# to the plane orthogonal to the tangent), which passes folds without a change of parameter.


@dataclass
class RectangularCurve:
    lam: NDArray[np.float64]        # loading factor per corrected point
    e: NDArray[np.float64]          # real parts of the voltages, points x buses
    f: NDArray[np.float64]          # imaginary parts, points x buses
    pbal: NDArray[np.float64]       # balancing power per point
    folds: list                     # (index of the point before the fold, the loading at the fold)
    crossings: list                 # the solutions at `cross_lam`, dicts with lam, e, f, pbal, index
    closed: bool                    # the curve returned to its starting point
    stopped: str                    # why the tracing ended


class _RectangularSystem:
    """F(z) = 0 for z = (e, f, P^bal, lambda): the active balance at every bus,
    P_i(V) = lambda p_i + c_i P^bal, the reactive balance Q_i(V) = lambda q_i at the PQ buses,
    |V_i|^2 = vset_i^2 at the PV and the reference bus, and the angle of the reference bus,
    f_ref cos theta_ref - e_ref sin theta_ref = 0; 2n + 1 equations in 2n + 2 unknowns."""

    def __init__(self, net: Network, vset, share, theta_ref: float):
        n = net.n_bus
        isolated = np.flatnonzero(net.bus_type == 4)
        if len(isolated):                                              # its balance reads 0 = 0 and the Jacobian is singular
            raise ValueError(f"bus(es) {net.bus_id[isolated].tolist()} typed isolated (type 4): the rectangular system keeps the "
                             "balance of every bus; remove them from the case (the polar `continuation` leaves them out)")
        self.n = n
        Y = bus_admittance(net)
        self.G, self.B = np.ascontiguousarray(Y.real), np.ascontiguousarray(Y.imag)
        self.ref = reference_bus(net)
        self.pq = np.flatnonzero(net.bus_type == 1)
        self.held = np.flatnonzero(net.bus_type != 1)                  # PV and reference buses
        self.vset = setpoints(net) if vset is None else np.asarray(vset, dtype=float)
        self.p1 = net.pg - net.pd
        self.q1 = -net.qd
        if isinstance(share, str):
            if share == "single":
                c = np.zeros(n); c[self.ref] = 1.0
            elif share == "generation":
                c = net.pg / net.pg.sum()
            else:
                raise ValueError("share must be 'single', 'generation' or a vector")
        else:
            c = np.asarray(share, dtype=float)
        self.c = c
        self.theta_ref = float(theta_ref)
        self.m = 2 * n + 1

    def split(self, z):
        n = self.n
        return z[:n], z[n : 2 * n], float(z[2 * n]), float(z[2 * n + 1])

    def residual(self, z):
        e, f, pbal, lam = self.split(z)
        ire, iim = self.G @ e - self.B @ f, self.G @ f + self.B @ e
        P, Q = e * ire + f * iim, f * ire - e * iim
        return np.concatenate([
            P - lam * self.p1 - self.c * pbal,
            (Q - lam * self.q1)[self.pq],
            (e**2 + f**2 - self.vset**2)[self.held],
            [f[self.ref] * np.cos(self.theta_ref) - e[self.ref] * np.sin(self.theta_ref)],
        ])

    def jacobian(self, z):
        n = self.n
        e, f, _pbal, _lam = self.split(z)
        G, B = self.G, self.B
        ire, iim = G @ e - B @ f, G @ f + B @ e
        dP_de = np.diag(ire) + e[:, None] * G + f[:, None] * B
        dP_df = np.diag(iim) - e[:, None] * B + f[:, None] * G
        dQ_de = -np.diag(iim) + f[:, None] * G - e[:, None] * B
        dQ_df = np.diag(ire) - f[:, None] * B - e[:, None] * G
        J = np.zeros((self.m, 2 * n + 2))
        J[:n, :n], J[:n, n : 2 * n] = dP_de, dP_df
        J[:n, 2 * n], J[:n, 2 * n + 1] = -self.c, -self.p1
        rows = n + np.arange(len(self.pq))
        J[rows, :n], J[rows, n : 2 * n] = dQ_de[self.pq], dQ_df[self.pq]
        J[rows, 2 * n + 1] = -self.q1[self.pq]
        rows = n + len(self.pq) + np.arange(len(self.held))
        J[rows, self.held], J[rows, n + self.held] = 2 * e[self.held], 2 * f[self.held]
        J[-1, self.ref], J[-1, n + self.ref] = -np.sin(self.theta_ref), np.cos(self.theta_ref)
        return J

    def newton_at(self, z, lam, tol, max_iter=30):
        """The solution with the loading fixed at `lam`, Newton on the square system in (e, f, P^bal)."""
        z = z.copy(); z[-1] = lam
        for _ in range(max_iter):
            g = self.residual(z)
            if np.max(np.abs(g)) < tol:
                return z, True
            z[:-1] -= np.linalg.solve(self.jacobian(z)[:, :-1], g)
        return z, np.max(np.abs(self.residual(z))) < tol

    def tangent(self, z, t_prev):
        """The unit tangent of the curve at z, oriented along `t_prev` ([J; t_prev^T] t = e_last)."""
        A = np.vstack([self.jacobian(z), t_prev[None, :]])
        rhs = np.zeros(self.m + 1); rhs[-1] = 1.0
        t = np.linalg.solve(A, rhs)
        return t / np.linalg.norm(t)

    def correct(self, z_pred, z_prev, t, h, tol, max_iter=12):
        """Newton on F(z) = 0 together with t . (z - z_prev) = h (the pseudo-arc-length condition)."""
        z = z_pred.copy()
        for it in range(max_iter):
            g = np.concatenate([self.residual(z), [t @ (z - z_prev) - h]])
            if np.max(np.abs(g)) < tol:
                return z, True, it
            A = np.vstack([self.jacobian(z), t[None, :]])
            try:
                dz = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                return z, False, it
            if not np.all(np.isfinite(dz)):
                return z, False, it
            z = z + dz
        return z, False, max_iter


def continuation_rectangular(
    net: Network,
    vset: ArrayLike | None = None,
    share: ArrayLike | str = "single",
    lam_start: float = 1.0,
    step: float = 0.1,
    step_min: float = 1e-5,
    step_max: float | None = None,
    max_steps: int = 10000,
    cross_lam: float | None = 1.0,
    tol: float = 1e-10,
    theta_ref: float = 0.0,
) -> RectangularCurve:
    """Trace the component of the real solution set that contains the power flow solution at
    `lam_start`, in rectangular coordinates, until it closes on itself or `max_steps` points.

    The load and the generation are scaled together by lambda as in `scaled`, the balancing
    power P^bal is shared by `share` ("single": the reference bus alone, as in MATPOWER's slack
    bus and in the count of the fourteen-bus solutions; "generation": in proportion to the
    scheduled generation; or a vector of shares), and the voltage-holding buses keep `vset`. The
    predictor steps `step` along the unit tangent in (e, f, P^bal, lambda), the corrector
    returns to the curve in the plane orthogonal to the tangent, and the step halves after a
    failed corrector and grows by half after an easy one, between `step_min` and `step_max`
    (default 4 `step`). A fold is passed without a change of parameter and is recorded where
    the lambda component of the tangent changes sign, its loading refined by bisection along
    the curve. Every crossing of `cross_lam` is refined by Newton with the loading fixed and
    recorded as a solution. The curve is closed when, having gone farther than two steps from
    the start, it comes back within the current step of the starting point and the corrector
    from the starting point lands on it again; the starting point is then appended as the
    last point.
    """
    sysm = _RectangularSystem(net, vset, share, theta_ref)
    n = net.n_bus
    z0 = np.concatenate([sysm.vset * np.cos(theta_ref), sysm.vset * np.sin(theta_ref), [0.0, lam_start]])
    z0, ok = sysm.newton_at(z0, lam_start, tol)
    if not ok:
        raise ValueError("no power flow solution at lam_start from the flat start")
    step_max = 4 * step if step_max is None else step_max
    t_prev = np.zeros(2 * n + 2); t_prev[-1] = 1.0                    # start with the loading increasing
    t = sysm.tangent(z0, t_prev)
    points, tangents = [z0], [t]
    h = float(step)
    closed, stopped, far = False, "max_steps", False
    for _ in range(max_steps):
        z = points[-1]
        while True:
            z_new, ok, it = sysm.correct(z + h * t, z, t, h, tol)
            if ok:
                t_new = sysm.tangent(z_new, t)
                if t_new @ t > 0.0:                                   # a step that folds the tangent back is too long
                    break
                ok = False
            h /= 2
            if h < step_min:
                break
        if not ok:
            stopped = "step below step_min"
            break
        points.append(z_new); tangents.append(t_new)
        t = t_new
        if it <= 3:
            h = min(h * 1.5, step_max)
        d0 = np.linalg.norm(z_new - z0)
        if d0 > 2 * step:
            far = True
        if far and d0 < h and (z_new - z0) @ t < 0.0:            # within one step of the start, heading past it
            s = t @ (z0 - z_new)                                      # the arc parameter at which the start projects
            z_back, ok_back, _ = sysm.correct(z_new + s * t, z_new, t, s, tol)
            if ok_back and np.linalg.norm(z_back - z0) < 1e-8 * max(1.0, np.linalg.norm(z0)):
                points.append(z0); tangents.append(tangents[0])
                closed, stopped = True, "closed"
                break
    Z = np.array(points)
    T = np.array(tangents)
    lam = Z[:, -1]
    # folds: the lambda component of the tangent changes sign between two points; bisection on the
    # arc from the earlier point gives the loading at which it vanishes
    folds = []
    for k in np.flatnonzero(T[:-1, -1] * T[1:, -1] < 0):
        a, b = 0.0, float(np.linalg.norm(Z[k + 1] - Z[k]))
        ta, zk, tk = T[k, -1], Z[k], T[k]
        z_fold = Z[k + 1]
        for _ in range(60):
            s = (a + b) / 2
            zs, ok, _ = sysm.correct(zk + s * tk, zk, tk, s, tol)
            if not ok:
                break
            ts = sysm.tangent(zs, tk)[-1]
            z_fold = zs
            if ts * ta > 0:
                a = s
            else:
                b = s
            if b - a < 1e-12:
                break
        folds.append((int(k), float(z_fold[-1])))
    crossings = []
    if cross_lam is not None:
        for k in np.flatnonzero((lam[:-1] - cross_lam) * (lam[1:] - cross_lam) <= 0):
            if k + 1 == len(lam) - 1 and closed and abs(lam[0] - cross_lam) < 1e-12:
                continue                                              # the closing point is the start again
            w = (cross_lam - lam[k]) / (lam[k + 1] - lam[k]) if lam[k + 1] != lam[k] else 0.0
            zc, ok = sysm.newton_at(Z[k] + w * (Z[k + 1] - Z[k]), cross_lam, tol)
            if ok:
                e, f, pbal, _ = sysm.split(zc)
                crossings.append({"lam": float(cross_lam), "e": e.copy(), "f": f.copy(), "pbal": pbal, "index": int(k)})
    return RectangularCurve(lam=lam, e=Z[:, :n], f=Z[:, n : 2 * n], pbal=Z[:, 2 * n], folds=folds,
                            crossings=crossings, closed=closed, stopped=stopped)
