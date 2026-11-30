"""The power flow with a shared active balance and with the reactive limits of the
generators, and its continuation in the loading.

References
----------
Van Cutsem & Vournas 1998, "Voltage Stability of Electric Power Systems", Sec. 6.5.4: the
load flow equations with one slack bus, "serving as a phase reference and injecting the
power needed to satisfy the active power balance", are the approximation in which "any
change in generation level is compensated by the slack-bus, instead of being shared by a
certain number of generators through governor or load frequency control"; buses "with
reactive power limited generators" are PQ buses.
Avalos, Canizares, Milano & Conejo 2009, "Equivalency of continuation and optimization
methods to determine saddle-node and limit-induced bifurcations in power systems",
eq. (13): P_G = P_Go + (lambda + K_G) P_S, P_L = P_Lo + lambda P_D, Q_L = Q_Lo +
lambda K_L P_D, with K_G "a variable used to model a distributed slack bus"; their
complementarity conditions for a generator (Sec. IV-B, eqs. (15b)-(15f)), either the voltage at its setpoint and the
reactive output inside the limits, or the output at the upper limit and the voltage at or
below the setpoint, or the output at the lower limit and the voltage at or above it; and
the two ends of the curve, the saddle-node bifurcation and the limit-induced bifurcation.
Dobson & Lu 1992, "Voltage collapse precipitated by the immediate change in stability when
generator reactive power limits are encountered": at a limit the equations change, and the
operating point can be lost at that moment.
MATPOWER manual 8.0, Sec. 4.1 (pf.enforce_q_lims: the reactive injection of a generator
with a violated limit "is fixed at the limit, the corresponding bus is converted to a PQ
bus and the power flow is solved again") and Sec. 5.5 (the events of the continuation,
located where an event function passes through zero).
Ajjarapu & Christy 1992, for the predictor and the corrector with a local parameter, as in
`gridnet.continuation`.

The three roles of the slack bus, taken apart
---------------------------------------------
The slack bus of the usual formulation does three things. It carries the angle reference,
which is a gauge, since only angle differences enter the equations. It supplies whatever
active power the scheduled generation leaves uncovered. And it holds its voltage magnitude
like any generator. Here the three are separate:

  reference   one bus `ref` whose angle is fixed; any bus will do.
  balance     a vector of shares s >= 0 with sum 1; the generation at bus i is its
              schedule plus kappa s_i, with the one unknown kappa, the uncovered active
              power. A single slack is the unit vector at one bus; then kappa is the
              output of that bus beyond its schedule and the equations are those of
              `gridnet.powerflow`.
  voltage     every generator bus, the balancing ones included, holds |V| at its setpoint
              while its reactive output is inside [qmin, qmax]. At a limit the output is
              fixed there and |V| is free, below the setpoint at the upper limit and above
              it at the lower one.

For the mathematician
---------------------
With the status of every generator fixed (holding, at the upper limit, at the lower
limit) the unknowns are the angles at all buses but the reference, the magnitudes at the
buses that do not hold theirs, and kappa. The equations are the active balance at every
bus and the reactive balance at the buses with a free magnitude, as many as unknowns.
With the loading lambda as one more unknown the solutions form a curve, which is followed
with a tangent predictor and a corrector in a local parameter. The status is part of the
solution. Along the curve it changes where a holding generator reaches a limit or a
limited one returns to its setpoint; these events are located as the solutions of the
equations together with the event's own equation, and the curve continues with the new
equations from the same point, in the direction in which the new inequality holds. If that
direction is one of falling loading although the curve was rising, the curve has a corner
and the loading limit is the loading of the event (the limit-induced end). Otherwise the
limit is a fold of the curve, where the loading is stationary.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar

from gridnet.admittance import bus_admittance
from gridnet.continuation import _extended_newton
from gridnet.network import Network
from gridnet.powerflow import _dSbus_dV, hessian_of_injections, reference_bus, setpoints

HOLDING, UPPER, LOWER = 0, 1, -1


@dataclass
class LimitedModel:
    """The data of the power flow with shared balance and reactive limits.

    The specified net injection is s(lambda) = (p0 + lambda p1) + j (q0 + lambda q1),
    generation minus demand, without the balancing power kappa * share and without the
    reactive output of the generator buses, which are part of the solution.
    """

    net: Network
    Y: object                         # bus admittance matrix, dense or sparse
    sparse: bool
    ref: int                          # bus of the angle reference
    theta_ref: float
    gen: NDArray[np.bool_]            # buses with a voltage-holding generator
    vset: NDArray[np.float64]         # setpoints (used at the generator buses)
    qmin: NDArray[np.float64]         # reactive limits per bus, -inf / +inf for none
    qmax: NDArray[np.float64]
    share: NDArray[np.float64]        # shares of the active balance, summing to one
    p0: NDArray[np.float64]
    p1: NDArray[np.float64]
    q0: NDArray[np.float64]
    q1: NDArray[np.float64]
    default_direction: bool = True    # every demand and generation scaled, from lambda = 1


def limited_model(
    net: Network,
    vset: ArrayLike | None = None,
    qmin: ArrayLike | None = None,
    qmax: ArrayLike | None = None,
    share: ArrayLike | str = "single",
    ref: int | None = None,
    theta_ref: float = 0.0,
    direction: tuple | None = None,
    sparse: bool | None = None,
) -> LimitedModel:
    """Build the model from a network.

    Generator buses are the buses of type 2 and 3 of the case. `vset`, `qmin`, `qmax`
    default to the setpoints and limits of the case (`net.vg`, `net.qg_min`,
    `net.qg_max`); nan in a limit means none. `share` is "single" (the bus of type 3
    balances alone), "generation" (shares in proportion to the scheduled generation, the
    P_S of Avalos et al. eq. (13) when the supply grows in proportion to the schedule) or
    a vector. `ref` is the bus of the angle reference, by default the bus of type 3.
    `direction` = (p0, p1, q0, q1) sets the specified injections s(lambda); by default
    every demand and every generation is scaled, p0 = q0 = 0, p1 = pg - pd, q1 = -qd, the
    loading of `gridnet.continuation`.
    """
    n = net.n_bus
    if sparse is None:
        sparse = n > 1000
    slack = reference_bus(net)
    gen = (net.bus_type == 2) | (net.bus_type == 3)
    vset = setpoints(net) if vset is None else np.asarray(vset, dtype=float).copy()
    qmin = net.qg_min if qmin is None else np.asarray(qmin, dtype=float)
    qmax = net.qg_max if qmax is None else np.asarray(qmax, dtype=float)
    qmin = np.where(np.isnan(qmin), -np.inf, qmin)
    qmax = np.where(np.isnan(qmax), np.inf, qmax)
    if np.any(qmin[gen] > qmax[gen]):
        raise ValueError("a lower reactive limit exceeds the upper one")
    if isinstance(share, str):
        if share == "single":
            s = np.zeros(n); s[slack] = 1.0
        elif share == "generation":
            s = np.where(gen, np.maximum(net.pg, 0.0), 0.0)
            if s.sum() <= 0:
                raise ValueError("no scheduled generation to share the balance by")
        else:
            raise ValueError("share is 'single', 'generation' or a vector")
    else:
        s = np.asarray(share, dtype=float).copy()
        if s.shape != (n,) or np.any(s < 0) or s.sum() <= 0:
            raise ValueError("share must be a nonnegative vector over the buses with a positive sum")
    s = s / s.sum()
    if direction is None:
        p0, q0 = np.zeros(n), np.zeros(n)
        p1, q1 = net.pg - net.pd, -net.qd
    else:
        p0, p1, q0, q1 = (np.asarray(v, dtype=float) for v in direction)
    return LimitedModel(net=net, Y=bus_admittance(net, sparse=sparse), sparse=sparse,
                        ref=slack if ref is None else int(ref), theta_ref=float(theta_ref),
                        gen=gen, vset=vset, qmin=qmin, qmax=qmax, share=s, p0=p0, p1=p1, q0=q0, q1=q1,
                        default_direction=direction is None)


class _System:
    """The equations for a fixed status of the generators.

    Unknowns x = (angles at the buses but the reference, magnitudes at the buses with a
    free magnitude, kappa). Equations: the active balance P_i(V) - p_i(lambda) -
    kappa share_i = 0 at every bus, and the reactive balance Q_i(V) - q_i(lambda) -
    qfix_i = 0 at the buses with a free magnitude, with qfix the limit at which a limited
    generator sits and zero at a load bus. An isolated bus (type 4, MATPOWER's NONE) has no
    equations and no unknowns and keeps its start, as in `gridnet.powerflow.newton_raphson`
    and `gridnet.continuation`; "every bus" means every bus of another type.
    """

    def __init__(self, model: LimitedModel, status: NDArray[np.int64]):
        m = self.m = model
        n = self.n = m.net.n_bus
        self.status = status.copy()
        live = m.net.bus_type != 4
        self.prow = np.flatnonzero(live)                      # the buses with an active balance
        self.npr = len(self.prow)
        self.ang = np.array([i for i in self.prow if i != m.ref], dtype=int)
        self.mag = np.flatnonzero(live & (~m.gen | (status != HOLDING)))
        self.na, self.nm = len(self.ang), len(self.mag)
        self.nx = self.na + self.nm + 1
        self.pos_mag = {int(b): self.na + k for k, b in enumerate(self.mag)}
        self.qfix = np.zeros(n)
        self.qfix[status == UPPER] = m.qmax[status == UPPER]
        self.qfix[status == LOWER] = m.qmin[status == LOWER]

    # --- state <-> unknowns
    def join(self, vm, va, kappa):
        return np.concatenate([va[self.ang], vm[self.mag], [kappa]])

    def split(self, x):
        m = self.m
        va = np.zeros(self.n); va[m.ref] = m.theta_ref
        va[self.ang] = x[: self.na]
        vm = m.vset.copy()
        vm[self.mag] = x[self.na : self.na + self.nm]
        return vm, va, float(x[-1])

    # --- equations and derivatives
    def parts(self, x, lam):
        vm, va, kappa = self.split(x)
        V = vm * np.exp(1j * va)
        S = V * np.conj(self.m.Y @ V)
        return vm, va, kappa, V, S

    def F(self, x, lam):
        m = self.m
        _vm, _va, kappa, V, S = self.parts(x, lam)
        gp = S.real - (m.p0 + lam * m.p1) - kappa * m.share
        gq = S.imag - (m.q0 + lam * m.q1) - self.qfix
        return np.concatenate([gp[self.prow], gq[self.mag]]), V, S

    def qgen(self, S, lam):
        """Reactive output of the generation at every bus (meaningful at generator buses)."""
        return S.imag - (self.m.q0 + lam * self.m.q1)

    def jac(self, V):
        """(F_x, F_lambda, dQ/dx) with dQ/dx the derivative of the reactive injections at
        all buses in the unknowns, used by the event equations."""
        m = self.m
        dSa, dSm = _dSbus_dV(m.Y, V)
        flam = np.concatenate([-m.p1[self.prow], -m.q1[self.mag]])
        if m.sparse:
            A = dSa[:, self.ang]; M = dSm[:, self.mag]
            share = sps.csc_matrix(-m.share[self.prow, None])
            zero = sps.csc_matrix((self.nm, 1))
            J = sps.bmat([[A.real[self.prow], M.real[self.prow], share], [A.imag[self.mag], M.imag[self.mag], zero]], format="csc")
            dQ = sps.hstack([A.imag, M.imag, sps.csc_matrix((self.n, 1))], format="csr")
            return J, flam, dQ
        A = dSa[:, self.ang]; M = dSm[:, self.mag]
        k = self.npr
        J = np.zeros((k + self.nm, self.nx))
        J[:k, : self.na] = A.real[self.prow]
        J[:k, self.na : self.na + self.nm] = M.real[self.prow]
        J[:k, -1] = -m.share[self.prow]
        J[k:, : self.na] = A.imag[self.mag]
        J[k:, self.na : self.na + self.nm] = M.imag[self.mag]
        dQ = np.zeros((self.n, self.nx))
        dQ[:, : self.na] = A.imag
        dQ[:, self.na : self.na + self.nm] = M.imag
        return J, flam, dQ

    def bordered(self, J, flam, row):
        """[F_x, F_lambda; row] for a row over (x, lambda)."""
        if sps.issparse(J):
            top = sps.hstack([J, sps.csc_matrix(flam[:, None])])
            return sps.vstack([top, sps.csr_matrix(np.asarray(row)[None, :])], format="csc")
        k = self.nx + 1
        A = np.empty((k, k))
        A[:-1, :-1] = J
        A[:-1, -1] = flam
        A[-1, :] = row
        return A

    @staticmethod
    def solve(A, rhs):
        if sps.issparse(A):
            sol = spla.spsolve(A, rhs)
        else:
            sol = np.linalg.solve(A, rhs)
        if not np.all(np.isfinite(sol)):
            raise np.linalg.LinAlgError("singular system")
        return sol

    # --- the inequalities of the status, as slacks that are nonnegative when satisfied
    def slacks(self, x, lam, S=None):
        """List of (slack, bus, kind) over the generator buses. A holding generator has
        the two slacks qmax - q and q - qmin, a limited one the slack of its voltage
        against the setpoint (Avalos et al., the complementarity conditions)."""
        m = self.m
        if S is None:
            *_, S = self.parts(x, lam)
        vm = self.split(x)[0]
        q = self.qgen(S, lam)
        out = []
        for i in np.flatnonzero(m.gen):
            if self.status[i] == HOLDING:
                if np.isfinite(m.qmax[i]):
                    out.append((m.qmax[i] - q[i], int(i), "upper limit reached"))
                if np.isfinite(m.qmin[i]):
                    out.append((q[i] - m.qmin[i], int(i), "lower limit reached"))
            elif self.status[i] == UPPER:
                out.append((m.vset[i] - vm[i], int(i), "setpoint regained from the upper limit"))
            else:
                out.append((vm[i] - m.vset[i], int(i), "setpoint regained from the lower limit"))
        return out

    def event_row(self, bus, kind, dQ):
        """Gradient over (x, lambda) of the quantity that the event sets to zero, and the
        function returning that quantity."""
        m = self.m
        row = np.zeros(self.nx + 1)
        if kind.endswith("limit reached"):
            r = dQ[bus]
            row[:-1] = r.toarray().ravel() if sps.issparse(r) else r
            row[-1] = -m.q1[bus]
            lim = m.qmax[bus] if kind.startswith("upper") else m.qmin[bus]
            return row, lambda x, lam, S: self.qgen(S, lam)[bus] - lim
        row[self.pos_mag[bus]] = 1.0
        return row, lambda x, lam, S: self.split(x)[0][bus] - m.vset[bus]


_NEW_STATUS = {
    "upper limit reached": UPPER,
    "lower limit reached": LOWER,
    "setpoint regained from the upper limit": HOLDING,
    "setpoint regained from the lower limit": HOLDING,
}


@dataclass
class LimitedState:
    vm: NDArray[np.float64]
    va: NDArray[np.float64]
    kappa: float                      # the uncovered active power, shared by `share`
    qgen: NDArray[np.float64]         # reactive output at the generator buses, zero elsewhere
    status: NDArray[np.int64]         # 0 holding, +1 at the upper limit, -1 at the lower limit
    converged: bool
    iterations: int
    residual: float


def _newton(sysm: _System, x, lam, tol, max_iter=30):
    it = 0
    g, V, S = sysm.F(x, lam)
    while np.max(np.abs(g)) >= tol and it < max_iter:
        J, _, _ = sysm.jac(V)
        try:
            x = x + sysm.solve(J, -g)
        except (np.linalg.LinAlgError, RuntimeError):
            return x, False, it, S
        it += 1
        g, V, S = sysm.F(x, lam)
        if not np.all(np.isfinite(g)) or np.max(np.abs(g)) > 1e8:
            return x, False, it, S
    return x, bool(np.max(np.abs(g)) < tol), it, S


def solve_limited(
    model: LimitedModel,
    lam: float = 1.0,
    status0: ArrayLike | None = None,
    vm0: ArrayLike | None = None,
    va0: ArrayLike | None = None,
    tol: float = 1e-10,
    slack_tol: float = 1e-9,
) -> LimitedState:
    """The power flow at the loading `lam` with the limits enforced.

    Newton's method for a fixed status, inside a loop on the status, a variant of MATPOWER's
    pf.enforce_q_lims (manual Sec. 4.1, where a generator with a violated limit is fixed at
    it and the flow solved again): here one generator at a time changes its status, the
    one with the most negative slack, and the flow is solved again, until every inequality
    holds. The slacks compared are reactive power (per unit) for a holding generator and
    voltage magnitude (per unit) for a limited one, so the order is a heuristic. Unlike
    MATPOWER's, the loop also returns a limited generator to its setpoint when its voltage
    has come back to it, and the balancing generators are limited like the others,
    keeping the balance and the reference.
    """
    n = model.net.n_bus
    status = np.zeros(n, dtype=np.int64) if status0 is None else np.asarray(status0, dtype=np.int64).copy()
    vm = model.vset.copy() if vm0 is None else np.asarray(vm0, dtype=float).copy()
    if vm0 is None:
        vm[~model.gen] = 1.0
    # flat start: every bus at the angle of the reference, so that no branch starts with a difference
    va = np.full(n, model.theta_ref) if va0 is None else np.asarray(va0, dtype=float).copy()
    va[model.ref] = model.theta_ref
    kappa, total_it = 0.0, 0
    seen = {tuple(status.tolist())}           # the initial status counts, so a cycle back to it ends the loop at once
    for _ in range(4 * int(model.gen.sum()) + 4):
        sysm = _System(model, status)
        vm_start = vm.copy(); vm_start[model.gen & (status == HOLDING)] = model.vset[model.gen & (status == HOLDING)]
        x, ok, it, S = _newton(sysm, sysm.join(vm_start, va, kappa), lam, tol)
        total_it += it
        vm, va, kappa = sysm.split(x)
        q = np.where(model.gen, sysm.qgen(S, lam), 0.0)
        g, _, _ = sysm.F(x, lam)
        if not ok:
            return LimitedState(vm, va, kappa, q, status, False, total_it, float(np.max(np.abs(g))))
        worst = min(sysm.slacks(x, lam, S), key=lambda s: s[0], default=(0.0, -1, ""))
        if worst[0] >= -slack_tol:
            return LimitedState(vm, va, kappa, q, status, True, total_it, float(np.max(np.abs(g))))
        status[worst[1]] = _NEW_STATUS[worst[2]]
        key = tuple(status.tolist())
        if key in seen:                       # the status cycles: no consistent solution found
            return LimitedState(vm, va, kappa, q, status, False, total_it, float(np.max(np.abs(g))))
        seen.add(key)
    return LimitedState(vm, va, kappa, q, status, False, total_it, float("nan"))


@dataclass
class LimitedCurve:
    lam: NDArray[np.float64]          # loading per point, in the order of the curve
    vm: NDArray[np.float64]           # points x buses
    va: NDArray[np.float64]
    kappa: NDArray[np.float64]
    qgen: NDArray[np.float64]         # reactive output at the generator buses, points x buses
    status: NDArray[np.int64]         # points x buses
    residual: NDArray[np.float64]     # max mismatch per point
    lam_max: float                    # the largest loading on the curve
    end: str                          # "fold" or "limit": the kind of turn at which it is attained
    lam_first: float                  # the loading at which the rising curve first turns back
    first: str                        # "fold" or "limit": the kind of that first turn
    events: list = field(default_factory=list)   # dicts: lam, bus, kind, vm, va, point (index on the curve)
    turns: list = field(default_factory=list)    # dicts: lam, kind, extremum ("max" or "min"), point
    stopped: str = ""


def _tangent(sysm: _System, J, flam, k, sign):
    e = np.zeros(sysm.nx + 1); e[k] = 1.0
    rhs = np.zeros(sysm.nx + 1); rhs[-1] = sign
    return sysm.solve(sysm.bordered(J, flam, e), rhs)


def _null_direction(sysm: _System, J, flam):
    """A tangent of the curve at a point, normalized to unit largest component: the
    component fixed in the bordered system is tried until the system is regular."""
    order = [sysm.nx] + list(range(sysm.na, sysm.na + sysm.nm)) + list(range(sysm.na))
    for k in order:
        try:
            t = _tangent(sysm, J, flam, k, 1.0)
        except (np.linalg.LinAlgError, RuntimeError):
            continue
        return t / np.max(np.abs(t))
    raise np.linalg.LinAlgError("no tangent at this point")


def _correct(sysm: _System, z, k, tol, max_iter=14):
    """Newton on the equations with the component k of z = (x, lambda) held fixed
    (Ajjarapu & Christy eq. (3))."""
    e = np.zeros(sysm.nx + 1); e[k] = 1.0
    for it in range(max_iter):
        g, V, S = sysm.F(z[:-1], z[-1])
        if not np.all(np.isfinite(g)):
            return z, False, it, S
        if np.max(np.abs(g)) < tol:
            return z, True, it, S
        J, flam, _ = sysm.jac(V)
        try:
            z = z + sysm.solve(sysm.bordered(J, flam, e), -np.concatenate([g, [0.0]]))
        except (np.linalg.LinAlgError, RuntimeError):
            return z, False, it, S
    g, V, S = sysm.F(z[:-1], z[-1])
    return z, bool(np.max(np.abs(g)) < tol), max_iter, S


def _locate(sysm: _System, z, bus, kind, tol, max_iter=20):
    """The point of the curve at which the event's quantity is zero: Newton on the
    equations together with the event's equation (MATPOWER manual Sec. 5.5 locates the
    zero by a false-position iteration on the step; here the system is square and is
    solved directly)."""
    for _ in range(max_iter):
        g, V, S = sysm.F(z[:-1], z[-1])
        J, flam, dQ = sysm.jac(V)
        row, value = sysm.event_row(bus, kind, dQ)
        r = np.concatenate([g, [value(z[:-1], z[-1], S)]])
        if np.max(np.abs(r)) < tol:
            return z, True
        try:
            z = z + sysm.solve(sysm.bordered(J, flam, row), -r)
        except (np.linalg.LinAlgError, RuntimeError):
            return z, False
    g, V, S = sysm.F(z[:-1], z[-1])
    _, value = sysm.event_row(bus, kind, sysm.jac(V)[2])
    return z, bool(max(np.max(np.abs(g)), abs(value(z[:-1], z[-1], S))) < tol)


def _refine_fold(sysm: _System, za, zb, tol, sense=1.0):
    """The point of largest loading (`sense` = 1) or of smallest loading (`sense` = -1)
    between two points of the curve on either side of a fold: the loading as a function
    of the local parameter, the coordinate that changes most between the two, is
    maximized or minimized; every evaluation is a corrector solve."""
    d = zb - za
    d[-1] = 0.0
    k = int(np.argmax(np.abs(d)))
    lo, hi = sorted((za[k], zb[k]))

    def point(eta):
        w = (eta - za[k]) / (zb[k] - za[k])
        z0 = za + w * (zb - za)
        z0[k] = eta
        z, ok, _, _ = _correct(sysm, z0, k, tol)
        return z, ok

    def objective(eta):
        z, ok = point(eta)
        return -sense * z[-1] if ok else np.inf

    res = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-11 * max(1.0, abs(hi))})
    z, ok = point(res.x)
    if not ok or sense * z[-1] < max(sense * za[-1], sense * zb[-1]):
        return (za if sense * za[-1] >= sense * zb[-1] else zb), False
    return z, True


@dataclass
class DirectFold:
    lam: float
    vm: NDArray[np.float64]
    va: NDArray[np.float64]
    kappa: float
    w: NDArray[np.float64]            # left null vector of F_x over the equations, largest component one
    sigma_min: float
    converged: bool
    iterations: int


def fold_direct(model: LimitedModel, status, vm, va, kappa, lam, tol: float = 1e-10, max_iter: int = 30,
                stats: dict | None = None) -> DirectFold:
    """The fold by Newton's method on the extended system of Canizares & Alvarado 1993,
    eq. (3), for the equations of this module with the given status: F(x, lambda) = 0,
    F_x^T w = 0, w_m = 1, with m the index of the largest component of the left null
    vector at the start. The derivative of F_x^T w in x is the Hessian of w^T F. The
    unknown kappa enters F linearly, so its row and column of the Hessian vanish, and the
    rest is the Hessian of the injections of Zimmerman's Technical Note 2
    (`gridnet.powerflow.hessian_of_injections`) in the angles and the free magnitudes,
    with the components of w at the active balances of all buses but isolated ones (type 4) and at the reactive
    balances of the buses with a free magnitude. The iteration, with its damping, is
    `gridnet.continuation._extended_newton`, shared with `fold_point`. Dense."""
    sysm = _System(model, np.asarray(status, dtype=np.int64))
    n, nx = sysm.n, sysm.nx
    Y = _dense(model.Y)
    x = sysm.join(np.asarray(vm, dtype=float), np.asarray(va, dtype=float), float(kappa))
    lam = float(lam)
    _, V, _ = sysm.F(x, lam)
    J, flam, _ = sysm.jac(V)

    def residual(x_, lam_, w_):
        g, V_, _ = sysm.F(x_, lam_)
        return g, _dense(sysm.jac(V_)[0]), V_

    def hessian(V_, w_):
        k = sysm.npr
        w_p = np.zeros(n); w_p[sysm.prow] = w_[:k]
        w_q = np.zeros(n); w_q[sysm.mag] = w_[k:]
        H = np.zeros((nx, nx))
        H[:-1, :-1] = hessian_of_injections(Y, V_, w_p, w_q, sysm.ang, sysm.mag)
        return H

    x, lam, w, J, converged, it = _extended_newton(residual, hessian, flam, x, lam, _dense(J), tol=tol, max_iter=max_iter, stats=stats)
    vm, va, kappa = sysm.split(x)
    sigma = float(np.linalg.svd(J, compute_uv=False)[-1])
    return DirectFold(lam=float(lam), vm=vm, va=va, kappa=kappa, w=w, sigma_min=sigma, converged=converged, iterations=it)


def continuation_limited(
    model: LimitedModel,
    lam_start: float = 1.0,
    step: float = 0.1,
    step_min: float = 1e-6,
    step_max: float | None = None,
    max_steps: int = 2000,
    stop_lam: float | None = None,
    tol: float = 1e-10,
    slack_tol: float = 1e-9,
    polish_below: int = 3500,
) -> LimitedCurve:
    """Follow the curve of solutions in the loading from `lam_start` upward, with the
    limits enforced along it, until the loading has fallen below `stop_lam` (default
    `lam_start`) after a turn.

    The points of the curve include the located events and the turns. The loading turns
    either at a fold, where it is stationary along the curve, or at a limit, where a
    generator changes its status and the curve continues, with the new equations, in the
    opposite sense of the loading (Dobson & Lu 1992; the limit-induced bifurcation of
    Avalos et al. 2009). A curve can turn more than once: after a turn at a limit the
    loading may fall only until another generator changes its status and rise again
    beyond the first turn. `lam_first` and `first` give the first turn of the rising
    curve, the loading at which the operating point followed from `lam_start` is lost;
    `lam_max` and `end` the largest loading on the curve. A fold is located as the
    extremum of the loading between two points of the curve and then polished by the
    direct method (`fold_direct`), for networks of at most `polish_below` buses, the
    method being dense; a turn records whether its fold was located (`refined`). A fold that is
    not located makes the continuation halve its step and try again, down to `step_min`; only
    then is the turn recorded at the nearer curve point, with a warning.

    Events and folds are detected by the signs at the two ends of a step: a slack that
    turns negative, a loading that turns. Two of them inside one step, or a slack that
    goes negative and back, are missed; `step_max` bounds the step for that reason.
    """
    start = solve_limited(model, lam_start, tol=tol, slack_tol=slack_tol)
    if not start.converged:
        raise ValueError("no power flow solution with the limits enforced at lam_start")
    stop_lam = lam_start if stop_lam is None else float(stop_lam)
    step_max = 4 * step if step_max is None else step_max
    sysm = _System(model, start.status)
    z = np.concatenate([sysm.join(start.vm, start.va, start.kappa), [lam_start]])

    lams, vms, vas, kappas, qgens, stats, resid = [], [], [], [], [], [], []
    events: list = []

    def record(sysm_, z_):
        g, V, S = sysm_.F(z_[:-1], z_[-1])
        vm, va, kappa = sysm_.split(z_[:-1])
        lams.append(float(z_[-1])); vms.append(vm); vas.append(va); kappas.append(kappa)
        qgens.append(np.where(model.gen, sysm_.qgen(S, z_[-1]), 0.0))
        stats.append(sysm_.status.copy()); resid.append(float(np.max(np.abs(g))))
        return V

    def tangent_along(z_, t_):
        """The tangent of the current equations at z_, oriented along the travel from z to
        z_ (the secant of the step). A step can jump across a nose, where the tangent t_ at
        z and the tangent at z_ point to opposite sides in the loading and their product is
        no guide; the secant is. For a step too short to have a secant, t_ orients it."""
        _, V_, _ = sysm.F(z_[:-1], z_[-1])
        J_, flam_, _ = sysm.jac(V_)
        t_new = _null_direction(sysm, J_, flam_)
        d = z_ - z
        guide = d if np.linalg.norm(d) > 1e-8 * max(1.0, np.linalg.norm(z)) else t_
        return -t_new if t_new @ guide < 0 else t_new

    def fold_between(za, zb, t_, last=True):
        """Locate the fold between the curve points za and zb, at which the loading, moving
        along t_ at za, turns; record it as a point of the curve and as a turn. A fold that is
        not located is recorded only when `last` is set, at the nearer of the two points, with
        `refined` False, a warning and the status of the equations it was searched in (the
        point may be an event point, where the curve holds another status). Returns whether a
        turn was recorded; if not, the caller comes closer and tries again."""
        sense = 1.0 if t_[-1] > 0 else -1.0            # a maximum of the loading if it was rising
        zf, found = _refine_fold(sysm, za, zb, tol, sense)
        if not found and not last:
            return False
        if found and sysm.n <= polish_below:
            # the located fold polished by the direct method (Canizares & Alvarado)
            vmf, vaf, kf = sysm.split(zf[:-1])
            exact = fold_direct(model, sysm.status, vmf, vaf, kf, zf[-1], tol=tol)
            if exact.converged and abs(exact.lam - zf[-1]) < 1e-5:
                zf = np.concatenate([sysm.join(exact.vm, exact.va, exact.kappa), [exact.lam]])
        if found:
            record(sysm, zf)
            turns.append({"lam": float(zf[-1]), "kind": "fold", "extremum": "max" if sense > 0 else "min",
                          "point": len(lams) - 1, "refined": True})
        else:
            best = za if sense * za[-1] >= sense * zb[-1] else zb
            warnings.warn(f"a fold between the loadings {za[-1]:.6g} and {zb[-1]:.6g} was not located; "
                          f"the turn is recorded at the nearer curve point, {best[-1]:.6g}")
            turns.append({"lam": float(best[-1]), "kind": "fold", "extremum": "max" if sense > 0 else "min",
                          "point": len(lams) - 1 if best is za else len(lams), "refined": False,
                          "status": sysm.status.copy()})
        return True

    V = record(sysm, z)
    J, flam, _ = sysm.jac(V)
    t = _null_direction(sysm, J, flam)
    if t[-1] < 0:
        t = -t                                         # start in the direction of rising loading
    sigma = float(step)
    turns: list = []
    stopped = "max_steps"

    for _ in range(max_steps):
        k = int(np.argmax(np.abs(t)))
        t = t / abs(t[k])
        # --- predictor and corrector, the step halved until the corrector converges
        ok = False
        while sigma >= step_min:
            zn, ok, it, S = _correct(sysm, z + sigma * t, k, tol)
            if ok and np.all(sysm.split(zn[:-1])[0] > 0):
                break
            ok = False
            sigma /= 2
        if not ok:
            stopped = "step below step_min"
            break
        # --- events between z and zn: the earliest violated inequality, located on the curve
        s_old = {(b, kind): s for s, b, kind in sysm.slacks(z[:-1], z[-1])}
        violated = [(s_old[(b, kind)] / (s_old[(b, kind)] - s), b, kind)
                    for s, b, kind in sysm.slacks(zn[:-1], zn[-1], S) if s < -slack_tol]
        event = None
        if violated:
            for frac, bus, kind in sorted(violated):
                frac = min(max(frac, 0.0), 1.0)
                ze, found = _locate(sysm, z + frac * (zn - z), bus, kind, tol)
                if not found:
                    continue
                if all(s >= -slack_tol for s, b, kd in sysm.slacks(ze[:-1], ze[-1]) if (b, kd) != (bus, kind)):
                    event = (ze, bus, kind)
                    break
            if event is None:                          # not located: come closer and try again
                sigma /= 2
                if sigma < step_min:
                    stopped = "event not located"
                    break
                continue
        if event is None:
            # --- an ordinary step; a fold lies between z and zn if the loading turned
            tn = tangent_along(zn, t)
            if tn[-1] * t[-1] < 0 and not fold_between(z, zn, t, last=sigma / 2 < step_min):
                sigma /= 2                             # not located: come closer and try again
                continue
            z, t = zn, tn
            record(sysm, z)
            if it <= 4:
                sigma = min(sigma * 1.5, step_max)
        else:
            # --- the event: same point, new equations, the direction of the new inequality
            ze, bus, kind = event
            # the step may have passed a fold before it reached the event: the tangent of the
            # old equations at the event then points the other way in the loading
            te = tangent_along(ze, t)
            if te[-1] * t[-1] < 0:
                fold_between(z, ze, t)
            vm, va, kappa = sysm.split(ze[:-1])
            going_up = bool(te[-1] >= 0)
            status = sysm.status.copy()
            status[bus] = _NEW_STATUS[kind]
            new = _System(model, status)
            zs = np.concatenate([new.join(vm, va, kappa), [ze[-1]]])
            _g, Vs, _Ss = new.F(zs[:-1], zs[-1])
            Js, flams, dQs = new.jac(Vs)
            tn = _null_direction(new, Js, flams)
            if status[bus] == HOLDING:
                # back at the setpoint: the reactive output moves inside the limits
                row, _ = new.event_row(bus, "upper limit reached", dQs)
                inward = -1.0 if kind.endswith("upper limit") else 1.0
                rate = row @ tn
            else:
                # at a limit: the voltage moves to the admissible side of the setpoint
                inward = -1.0 if status[bus] == UPPER else 1.0
                rate = tn[new.pos_mag[bus]]
            if abs(rate) < 1e-10 * max(1.0, float(np.max(np.abs(tn)))):
                # the new inequality is tangent to the curve: no side to continue on
                stopped = "degenerate event"
                break
            if rate * inward < 0:
                tn = -tn
            record(new, zs)
            events.append({"lam": float(zs[-1]), "bus": int(bus), "kind": kind, "vm": vm.copy(), "va": va.copy(),
                           "point": len(lams) - 1, "rising_before": bool(going_up), "rising_after": bool(tn[-1] > 0)})
            if going_up != bool(tn[-1] > 0):
                turns.append({"lam": float(zs[-1]), "kind": "limit", "extremum": "max" if going_up else "min",
                              "point": len(lams) - 1, "bus": int(bus)})
            sysm, z, t = new, zs, tn
            sigma = min(sigma, float(step))
        if turns and z[-1] < stop_lam:
            stopped = "stop_lam reached after a turn"
            break

    maxima = [u for u in turns if u["extremum"] == "max"]
    if maxima:
        top = max(maxima, key=lambda u: u["lam"])
        lam_max, end = top["lam"], top["kind"]
        lam_first, first = maxima[0]["lam"], maxima[0]["kind"]
    else:
        lam_max, end, lam_first, first = float(np.max(lams)), "", float(np.max(lams)), ""
    return LimitedCurve(lam=np.array(lams), vm=np.array(vms), va=np.array(vas), kappa=np.array(kappas),
                        qgen=np.array(qgens), status=np.array(stats), residual=np.array(resid),
                        lam_max=float(lam_max), end=end, lam_first=float(lam_first), first=first,
                        events=events, turns=turns, stopped=stopped)


# =====================================================================================
# The sensitivity of a turn of the loading to the injections, and the singular value
# =====================================================================================
_OLD_STATUS = {
    "upper limit reached": HOLDING,
    "lower limit reached": HOLDING,
    "setpoint regained from the upper limit": UPPER,
    "setpoint regained from the lower limit": LOWER,
}


@dataclass
class LimitSensitivity:
    """The change of the loading of a turn with an injection that does not scale with the
    loading. `active[i]` is d lambda / d p for an active injection p at bus i (generation
    positive, per unit), `reactive[i]` the same for a reactive injection; the reactive
    sensitivity is zero at a generator that holds its setpoint, whose own output takes the
    injection up, unless it is the generator whose limit makes the turn. `normal` is the
    vector y over the equations (the active balances of all buses, then the reactive
    balances of the buses with a free magnitude, then, at a turn at a limit, the event's
    equation) with d lambda = -y^T (F_p, e_p) dp. `per_mw_active` and `per_mw_reactive`
    are megawatts of loading margin per megawatt and per megavar injected, the
    sensitivities times the base demand."""
    lam: float
    kind: str                                  # "fold" or "limit"
    active: NDArray[np.float64]
    reactive: NDArray[np.float64]
    normal: NDArray[np.float64]
    margin_mw: float
    per_mw_active: NDArray[np.float64]
    per_mw_reactive: NDArray[np.float64]


def _dense(A):
    return A.toarray() if sps.issparse(A) else np.asarray(A)


def limit_sensitivity(model: LimitedModel, curve: LimitedCurve, turn: int | None = None) -> LimitSensitivity:
    """The sensitivity of the loading of a turn of `curve` to the injections at every bus.

    At a fold it is the formula of Greene, Dobson & Alvarado 1997, eq. (7), in the
    equations of this module: with w the left null vector of F_x, w^T F_lambda dlambda +
    w^T F_p dp = 0, so d lambda / d p = -y^T F_p with y = w / (w^T F_lambda). At a turn
    at a limit the turning point is the solution of the equations before the change of
    status together with the event's equation e = 0, a regular square system in (x,
    lambda), so its derivative in a parameter follows from the implicit function
    theorem: with A = [F_x, F_lambda; e_x, e_lambda] and A^T y the unit vector of
    lambda, d lambda / d p = -y^T (F_p, e_p) (derived here; the vector y is the normal,
    in the space of the injections, of the set where that generator reaches its limit).
    An active injection at bus i has F_p minus the unit vector of that bus's active
    balance, a reactive one minus that of its reactive balance if its magnitude is free,
    and e_p = -1 if it is the generator of the event.

    `turn` is the index into `curve.turns`; by default the turn of largest loading. The
    margin and the sensitivities in megawatts assume the default loading of
    `limited_model` (every demand and generation scaled from lambda = 1); for a model with
    a `direction` of its own they are nan.
    """
    if not curve.turns:
        raise ValueError("the curve has no turn")
    if turn is None:
        maxima = [u for u in curve.turns if u["extremum"] == "max"]
        info = max(maxima, key=lambda u: u["lam"])
    else:
        info = curve.turns[turn]
    k = info["point"]
    lam = float(curve.lam[k])
    n = model.net.n_bus
    status = curve.status[k].copy()
    event = None
    if info["kind"] == "fold" and not info.get("refined", True):
        warnings.warn("the fold of this turn was not located; its sensitivity is taken at the nearest curve point")
    if info["kind"] == "limit":
        event = next(e for e in curve.events if e["point"] == k)
        status[event["bus"]] = _OLD_STATUS[event["kind"]]
    elif info["kind"] == "fold" and "status" in info:
        # an unlocated fold carries the status of the equations it was searched in, which at an
        # event point is that before the event when the event ended the step and that after it
        # when the event started the step
        status = np.asarray(info["status"]).copy()
    elif any(e["point"] == k for e in curve.events):
        # a curve of an earlier version, whose turns carry no status: an unlocated fold recorded
        # at an event point, where the curve holds the status after the change, is taken to
        # belong to the equations before it
        before = next(e for e in curve.events if e["point"] == k)
        status[before["bus"]] = _OLD_STATUS[before["kind"]]
    sysm = _System(model, status)
    x = sysm.join(curve.vm[k], curve.va[k], curve.kappa[k])
    _, V, _ = sysm.F(x, lam)
    J, flam, dQ = sysm.jac(V)
    J = _dense(J)
    if event is None:
        U, _s, _ = np.linalg.svd(J)
        w = U[:, -1]
        y = w / (w @ flam)
        y_event = 0.0
    else:
        row, _ = sysm.event_row(event["bus"], event["kind"], dQ)
        A = np.zeros((sysm.nx + 1, sysm.nx + 1))
        A[:-1, :-1] = J
        A[:-1, -1] = flam
        A[-1, :] = row
        unit = np.zeros(sysm.nx + 1); unit[-1] = 1.0
        full = np.linalg.solve(A.T, unit)
        y, y_event = full[:-1], float(full[-1])
    # -y^T F_p with F_p = -u_i: y runs over the active balances of the live buses (an isolated bus has
    # none) and then the reactive balances of the buses with a free magnitude
    active = np.zeros(n)
    active[sysm.prow] = y[: sysm.npr]
    reactive = np.zeros(n)
    reactive[sysm.mag] = y[sysm.npr : sysm.npr + sysm.nm]
    if event is not None and event["kind"].endswith("limit reached"):
        reactive[event["bus"]] = y_event                    # e_p = -1 at the generator of the event
    # megawatts need the base and the demand added per unit of lambda, known only for the
    # default loading (base lambda = 1, demand pd per unit of lambda)
    demand = float(model.net.pd.sum()) if model.default_direction else float("nan")
    normal = y if event is None else np.concatenate([y, [y_event]])
    return LimitSensitivity(lam=lam, kind=info["kind"], active=active, reactive=reactive, normal=normal,
                            margin_mw=(lam - 1.0) * demand * model.net.base_mva,
                            per_mw_active=active * demand, per_mw_reactive=reactive * demand)


def sigma_min_along(model: LimitedModel, curve: LimitedCurve) -> NDArray[np.float64]:
    """The smallest singular value of F_x, the Jacobian of the equations in the unknowns
    (angles, free magnitudes, kappa), at every point of the curve, with the status of
    that point. Dense; for networks of a few thousand buses."""
    out = np.empty(len(curve.lam))
    for k in range(len(curve.lam)):
        sysm = _System(model, curve.status[k])
        x = sysm.join(curve.vm[k], curve.va[k], curve.kappa[k])
        _, V, _ = sysm.F(x, float(curve.lam[k]))
        out[k] = np.linalg.svd(_dense(sysm.jac(V)[0]), compute_uv=False)[-1]
    return out


def newton_history(model: LimitedModel, lam: float = 1.0, max_iter: int = 12) -> list:
    """The largest mismatch after 0, 1, 2, ... iterations of Newton's method from the flat
    start (setpoints at the generator buses, one elsewhere, every angle that of the reference, no balancing
    power), with every generator holding its setpoint. For the convergence figure."""
    n = model.net.n_bus
    sysm = _System(model, np.zeros(n, dtype=np.int64))
    vm = np.where(model.gen, model.vset, 1.0)
    va = np.full(n, model.theta_ref)
    x = sysm.join(vm, va, 0.0)
    out = []
    for _ in range(max_iter + 1):
        g, V, _ = sysm.F(x, lam)
        out.append(float(np.max(np.abs(g))))
        J, _, _ = sysm.jac(V)
        try:
            x = x + sysm.solve(J, -g)
        except (np.linalg.LinAlgError, RuntimeError):
            break
    return out
