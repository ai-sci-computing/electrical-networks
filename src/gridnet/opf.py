"""Optimal power flow: the DC problem with nodal prices, the AC problem from chosen starting
points, and its semidefinite and second-order cone relaxations.

References
----------
* DC OPF: MATPOWER User's Manual 8.0 (Zimmerman & Murillo-Sanchez 2024), Sec. 6.2, eqs.
  (6.28)-(6.33): minimize the polynomial generation cost subject to the linear balance
  B_bus theta + P_shift + P_d + G_sh - C_g P_g = 0, the flow limits |B_f theta + P_f,shift|
  <= F_max, the reference angle and the generator bounds. The nodal price at a bus is the
  multiplier of its balance equation, the derivative of the optimal cost with respect to the
  demand there (manual Sec. 6, LAM_P in results.bus). On a congested network it decomposes as
  lmp_i = lambda_ref - sum_l mu_l H_li with H the transfer distribution factors that have
  the reference bus as the single slack (`gridnet.security.ptdf`, zero column there),
  which follows from the KKT conditions of (6.28)-(6.33) after eliminating theta.
* AC OPF: manual Sec. 6.1, eqs. (6.1)-(6.15), solved by PYPOWER's primal-dual interior-point
  method (PIPS, the port of MATPOWER's MIPS, for which the manual cites Wang, Murillo-Sanchez,
  Zimmerman & Thomas 2007, the step-controlled method of their Sec. III). The
  problem is nonconvex and the solver returns a local optimum that depends on its starting
  point (Bukhsh, Grothey, McKinnon & Trodden 2013, Secs. II-III); `ac_opf_multistart` runs it
  from random starts inside the bounds and collects the distinct optima.
* Relaxations: with W = V V^H the AC OPF is a QCQP in W with the constraint rank W = 1; dropping
  it gives the SDP relaxation, first formulated by Bai, Wei, Fujisawa & Wang 2008 (Sec. 4, their
  SOPF) and analyzed by Lavaei & Low 2012 (Sec. III, Optimization 3, with the zero-duality-gap
  condition); the form used here is Low 2014 Part I, Sec. IV-C, with the flow limits added, which his OPF (7)
  leaves out (his Remark 5), and with the constraints (12) in the admittance form s <= diag(W Y^H) <= s-bar, i.e. S_j = sum_k conj(Y_jk) W_jk. Keeping W
  positive semidefinite only on the 2x2 principal submatrices of the branches is the SOCP
  relaxation (Part I, Sec. IV-C, "2x2 psd"), which goes back to Jabr's conic load flow for
  radial networks (Jabr 2006, Sec. III, Conic Programming Formulation). Line flows are S_f = diag(V_f) conj(Y_f V), linear
  in W as well. The relaxation is exact when the solution has rank one, and V is then
  recovered from the rank-1 factorization. In the SOCP relaxation only the 2x2 blocks of the
  branches are constrained, the other entries of W are not determined by the problem, so the
  rank of the full matrix says nothing about exactness, and a voltage recovered from it is
  judged by `mismatch` and `bound_violation` alone.

For the mathematician
---------------------
The DC OPF is a linear (or convex quadratic) program on the angle space of the linear flow
model (manual Sec. 3.7); its dual variables are the prices. The AC OPF is a nonconvex program whose feasible
set is a real algebraic variety intersected with box constraints, and it can have several
local optima. Lifting V to W = V V^H makes every constraint linear in W and moves all the
nonconvexity into the rank-one condition; the relaxations drop it, and the question whether
they are exact is the question whether the optimum of the lifted convex problem happens to
have rank one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

# --- shared helpers --------------------------------------------------------------------------


def _internal(ppc: dict) -> dict:
    """A copy of the case with consecutive zero-based bus numbers, out-of-service branches and
    generators dropped (PYPOWER's ext2int)."""
    from pypower.ext2int import ext2int

    c = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in ppc.items()}
    return ext2int(c)


def _require_supported(ppc: dict) -> None:
    """Refuse what MATPOWER's OPF models and the formulations of this module do not (manual
    Sec. 6.1 and 6.4.2), rather than solve a different problem silently: angle-difference limits
    on a branch in service (ANGMIN, ANGMAX nonzero and inside +-360 degrees, PYPOWER's own test in
    opf_setup), dispatchable loads (a generator in service with PMIN < 0 and PMAX = 0), reactive
    cost rows in gencost, generator capability curves (PC1 != PC2, manual Sec. 6.4.3), user-defined
    constraints and costs (the fields A, l, u, N, Cw, H, fparm; Sec. 6.3), and more than one reference
    bus; a case without a reference bus is invalid (ValueError). PYPOWER's interior-point solver
    (`ac_opf`) models all of these and does not call this."""
    from pypower.idx_brch import ANGMAX, ANGMIN, BR_STATUS
    from pypower.idx_bus import BUS_TYPE, REF
    from pypower.idx_gen import GEN_STATUS, PC1, PC2, PMAX, PMIN

    br = np.asarray(ppc["branch"], dtype=float)
    on = br[:, BR_STATUS] > 0
    lo, hi = br[on, ANGMIN], br[on, ANGMAX]
    if np.any(((lo != 0) & (lo > -360)) | ((hi != 0) & (hi < 360))):
        raise NotImplementedError("angle-difference limits (ANGMIN, ANGMAX) are not modeled; use ac_opf")
    gen = np.asarray(ppc["gen"], dtype=float)
    g_on = gen[:, GEN_STATUS] > 0
    if np.any(g_on & (gen[:, PMIN] < 0) & (gen[:, PMAX] == 0)):
        raise NotImplementedError("dispatchable loads (PMIN < 0, PMAX = 0) are not modeled; use ac_opf")
    if "gencost" in ppc and len(ppc["gencost"]) > len(gen):
        raise NotImplementedError("reactive power costs are not modeled; use ac_opf")
    if gen.shape[1] > PC2 and np.any(g_on & (gen[:, PC1] != gen[:, PC2])):
        raise NotImplementedError("generator capability curves (PC1 != PC2) are not modeled; use ac_opf")
    user = [k for k in ("A", "l", "u", "N", "Cw", "H", "fparm") if k in ppc and np.size(ppc[k])]
    if user:
        raise NotImplementedError(f"user-defined constraints and costs ({', '.join(user)}) are not modeled; use ac_opf")
    n_ref = int(np.sum(np.asarray(ppc["bus"], dtype=float)[:, BUS_TYPE] == REF))
    if n_ref == 0:
        raise ValueError("the case has no reference bus (type 3)")
    if n_ref > 1:
        raise NotImplementedError("more than one reference bus is not modeled")


def read_bukhsh_solutions(path) -> list[dict]:
    """The local solutions printed in a data file of the archive of Bukhsh et al. 2013 (the
    `*data_*solns*.csv` files): per solution, `bus` rows (bus, voltage magnitude, angle in degrees)
    and `gen` rows (bus, P in MW, Q in Mvar), as read from the blocks after "Bus,Voltage" and
    "Bus,P(MW)" up to the next "Local Solution" or "Line Flows"."""
    import re
    from pathlib import Path

    sols, mode = [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith("Local Solution"):
            sols.append({"bus": [], "gen": []}); mode = None
        elif line.startswith("Bus,Voltage"):
            mode = "bus"
        elif line.startswith("Bus,P(MW)"):
            mode = "gen"
        elif line.startswith("Line Flows"):
            mode = None
        elif mode and re.match(r"^\d+,", line):
            sols[-1][mode].append([float(x) for x in line.split(",")[:3]])
    return [{k: np.array(v) for k, v in s.items()} for s in sols]


def _gen_index(c: dict) -> NDArray:
    """External row of each internal generator. ext2int drops the generators out of service
    and sorts the rest by bus (`order["gen"]["e2i"]`), so internal generator k is external
    generator on[e2i[k]], the index PYPOWER's e2i_data applies to generator data."""
    return c["order"]["gen"]["status"]["on"][c["order"]["gen"]["e2i"].astype(int)]


def _gencost(c: dict) -> NDArray:
    """The active-power cost rows of the internal case: ext2int has already reordered gencost
    with the generators (and appended the reactive rows, if any, after them)."""
    return c["gencost"][: len(c["gen"])]


def _cost_coefficients(gencost: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """(c2, c1, c0) per generator for polynomial costs of degree <= 2 (manual Sec. 3.3, model 2,
    coefficients highest order first)."""
    model, n = gencost[:, 0].astype(int), gencost[:, 3].astype(int)
    if np.any(model != 2) or np.any(n > 3):
        raise NotImplementedError("only polynomial costs of degree <= 2 are supported")
    c2, c1, c0 = np.zeros(len(gencost)), np.zeros(len(gencost)), np.zeros(len(gencost))
    for i, k in enumerate(n):
        coef = gencost[i, 4:4 + k]                 # highest order first
        c2[i], c1[i], c0[i] = (np.r_[np.zeros(3 - k), coef])
    return c2, c1, c0


# --- DC optimal power flow ---------------------------------------------------------------------


@dataclass
class DcOpfResult:
    success: bool
    objective: float                 # $/h
    pg: NDArray                      # MW per generator (external order)
    theta: NDArray                   # rad per bus (external order, NaN at buses out of service), the reference at the case's VA
    flow: NDArray                    # MW at the from end per branch (zero out of service)
    lmp: NDArray                     # $/MWh per bus (NaN at buses out of service)
    mu_flow: NDArray                 # $/MWh per branch, signed congestion price: positive at the upper
                                     # limit (flow from->to at its rating), negative at the lower one
    lam: float                       # price at the reference bus


def dc_opf(ppc: dict, solver: str | None = None) -> DcOpfResult:
    """DC optimal power flow (manual eqs. 6.28-6.33) with the nodal prices as the duals of the
    balance constraints. Costs polynomial of degree <= 2."""
    _require_supported(ppc)
    import cvxpy as cp
    from pypower.idx_brch import RATE_A
    from pypower.idx_bus import BUS_TYPE, GS, PD, REF, VA
    from pypower.idx_gen import GEN_BUS, PMAX, PMIN
    from pypower.makeBdc import makeBdc

    c = _internal(ppc)
    base, bus, gen, branch, gencost = c["baseMVA"], c["bus"], c["gen"], c["branch"], _gencost(c) if "gencost" in c else None
    if gencost is None:
        raise ValueError("the case has no gencost")
    n, ng, nl = len(bus), len(gen), len(branch)
    Bbus, Bf, Pbusinj, Pfinj = makeBdc(base, bus, branch)
    Bbus, Bf = np.asarray(Bbus.todense()), np.asarray(Bf.todense())
    Cg = np.zeros((n, ng)); Cg[gen[:, GEN_BUS].astype(int), np.arange(ng)] = 1.0
    pd = bus[:, PD] / base
    gsh = bus[:, GS] / base              # shunt conductance at nominal voltage, a demand in (6.29)
    c2, c1, c0 = _cost_coefficients(gencost)

    theta = cp.Variable(n); pg = cp.Variable(ng)
    balance = Bbus @ theta + Pbusinj + pd + gsh - Cg @ pg == 0
    cons = [balance]
    rate = branch[:, RATE_A] / base
    limited = rate > 0
    flow = Bf @ theta + Pfinj
    up = flow[limited] <= rate[limited]
    lo = -flow[limited] <= rate[limited]
    cons += [up, lo]
    ref = int(np.flatnonzero(bus[:, BUS_TYPE] == REF)[0])
    # the reference angle is the case's VA (manual eq. 6.32); the other angles move with it, the prices do not
    cons += [theta[ref] == np.radians(bus[ref, VA]), pg >= gen[:, PMIN] / base, pg <= gen[:, PMAX] / base]
    pg_mw = base * pg
    cost = cp.sum(cp.multiply(c2, cp.square(pg_mw)) + cp.multiply(c1, pg_mw) + c0)
    prob = cp.Problem(cp.Minimize(cost), cons)
    prob.solve(solver=solver or cp.CLARABEL)
    ok = prob.status in ("optimal", "optimal_inaccurate")
    if not ok or pg.value is None:
        # no solution (infeasible: cvxpy's value +inf; or the solver gave up, which can leave its last
        # iterate in the variables, 1e153 MW at Clarabel's iteration limit): nothing to map back
        nan = lambda m: np.full(m, np.nan)
        told = prob.status in ("infeasible", "infeasible_inaccurate", "unbounded", "unbounded_inaccurate") and prob.value is not None
        return DcOpfResult(False, float(prob.value) if told else float("nan"), nan(len(ppc["gen"])),
                           nan(len(ppc["bus"])), nan(len(ppc["branch"])), nan(len(ppc["bus"])), nan(len(ppc["branch"])), float("nan"))
    # the multiplier of the balance at bus i is d(cost)/d(pd_i) in $/h per pu, hence $/MWh after / base.
    # cvxpy's dual of `expr == 0` is the derivative of the optimal cost with respect to a constant
    # subtracted from expr; pd enters expr with +1, so lmp = +dual / base (checked against the
    # two-bus closed form and against PYPOWER's LAM_P in the tests).
    lmp_int = np.asarray(balance.dual_value).ravel() / base
    mu = np.zeros(nl)
    mu[limited] = (np.asarray(up.dual_value).ravel() - np.asarray(lo.dual_value).ravel()) / base
    # back to external ordering
    order = c["order"]
    lmp = np.full(len(ppc["bus"]), np.nan); lmp[order["bus"]["status"]["on"]] = lmp_int
    pg_ext = np.zeros(len(ppc["gen"])); pg_ext[_gen_index(c)] = base * pg.value
    flow_ext = np.zeros(len(ppc["branch"])); flow_ext[order["branch"]["status"]["on"]] = base * flow.value
    mu_ext = np.zeros(len(ppc["branch"])); mu_ext[order["branch"]["status"]["on"]] = mu
    theta_ext = np.full(len(ppc["bus"]), np.nan); theta_ext[order["bus"]["status"]["on"]] = theta.value
    return DcOpfResult(ok, float(prob.value), pg_ext, theta_ext, flow_ext, lmp, mu_ext, float(lmp_int[ref]))


# --- AC optimal power flow ---------------------------------------------------------------------


@dataclass
class AcOpfResult:
    success: bool
    objective: float
    vm: NDArray
    va_deg: NDArray
    pg: NDArray
    qg: NDArray
    optimality: float = float("nan")   # norm of the Lagrangian's gradient (`ac_opf_scipy` only)
    status: str = ""                   # the solver's message (`ac_opf_scipy` only)
    max_violation: float = float("nan")  # largest violation of balance, bounds and flow limits, per unit (`ac_opf_scipy` only)
    barrier: float = float("nan")      # the barrier parameter at the end of the run (`ac_opf_scipy` only)


def ac_opf(ppc: dict) -> AcOpfResult:
    """AC OPF by PYPOWER's interior-point solver (manual Sec. 6.1). The solver takes no start:
    PYPOWER always begins at the midpoint of the bounds with all angles at the reference
    (pypower/pipsopf_solver.py, 'x0 = (ll + uu) / 2'), whatever VM, VA, PG, QG the case carries.
    For a chosen start use `ac_opf_scipy`. A case without a rated branch in service (case14) is
    refused: PIPS then stacks an empty block of flow limits and fails with an unrelated array
    error; `ac_opf_scipy` solves such a case."""
    from pypower.api import ppoption, runopf
    from pypower.idx_brch import BR_STATUS, RATE_A

    br = np.asarray(ppc["branch"], dtype=float)
    if not np.any((br[:, BR_STATUS] > 0) & (br[:, RATE_A] > 0)):
        raise ValueError("PYPOWER's solver fails on a case without a rated branch in service; use ac_opf_scipy")
    from pypower.idx_bus import VA, VM
    from pypower.idx_gen import PG, QG

    c = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in ppc.items()}
    r = runopf(c, ppoption(VERBOSE=0, OUT_ALL=0))
    return AcOpfResult(bool(r["success"]), float(r["f"]), r["bus"][:, VM].copy(), r["bus"][:, VA].copy(),
                       r["gen"][:, PG].copy(), r["gen"][:, QG].copy())


@dataclass
class MultistartResult:
    objectives: list                 # one entry per start, None if the solver failed
    results: list
    distinct: list = field(default_factory=list)   # sorted distinct objective values of the first-order points found
    lowest_objective: float | None = None           # the lowest of them, a local optimum or a saddle until `kkt_point` says
    errors: list = field(default_factory=list)      # per start, the message of an exception that ended its run, else None


def ac_opf_multistart(ppc: dict, n_starts: int = 20, seed: int = 0, angle_range_deg: float = 90.0,
                      rel_tol: float = 1e-4) -> MultistartResult:
    """AC OPF from the case's own initial point and from `n_starts` random starts, voltage
    magnitudes uniform in their bounds, angles uniform in +-angle_range_deg, active and reactive
    outputs uniform in their bounds (Bukhsh et al. 2013, Sec. IV, p. 4785, draw every variable
    uniformly within its bounds and repeat over 2000 times). Solved by `ac_opf_scipy`, since PYPOWER's solver ignores the start
    (see `ac_opf`). `distinct` holds the objective values of the successful runs that differ by more
    than rel_tol; they are first-order points, local optima or saddles (case9mod's 4267.07 is a
    saddle), which `kkt_point` classifies. A run that raises (ValueError, an arithmetic error, a
    singular matrix) counts as failed with its message in `errors`; the others go on.

    The same seed does not always give the same tally: numpy's BLAS (Apple Accelerate here) rounds
    some products differently in the last bit depending on where the arrays lie in memory, and the
    trust-region iterations from a far start can carry that into another basin (seen on case9mod,
    two to four of the four published optima in five runs of one seed). Quote ranges over repeated
    runs, not one draw; the optima themselves are certified by `kkt_point`, which is unaffected."""
    from pypower.idx_bus import VMAX, VMIN
    from pypower.idx_gen import PMAX, PMIN, QMAX, QMIN

    rng = np.random.default_rng(seed)
    bus, gen = ppc["bus"], ppc["gen"]
    starts = [None]
    for _ in range(n_starts):
        starts.append({"vm": rng.uniform(bus[:, VMIN], bus[:, VMAX]),
                           "va_deg": rng.uniform(-angle_range_deg, angle_range_deg, len(bus)),
                           "pg": rng.uniform(gen[:, PMIN], gen[:, PMAX]),
                           "qg": rng.uniform(np.maximum(gen[:, QMIN], -1e3), np.minimum(gen[:, QMAX], 1e3))})
    runs, errors = [], []
    for start in starts:
        try:
            runs.append(ac_opf_scipy(ppc, start)); errors.append(None)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
            runs.append(None); errors.append(f"{type(e).__name__}: {e}")
    objs = [r.objective if r is not None and r.success else None for r in runs]
    good = sorted(o for o in objs if o is not None)
    distinct = []
    for o in good:
        if not distinct or abs(o - distinct[-1]) > rel_tol * max(1.0, abs(o)):
            distinct.append(o)
    return MultistartResult(objs, runs, distinct, good[0] if good else None, errors)


# --- relaxations ---------------------------------------------------------------------------------


@dataclass
class RelaxationResult:
    status: str
    objective: float
    W: NDArray
    eigenvalues: NDArray
    rank: int
    voltage: NDArray | None          # recovered V (complex, per bus, external order) if rank 1
    pg: NDArray                      # MW per bus from the relaxed injections (NaN at buses out of service)
    mismatch: float = float("nan")   # MVA, injections of the recovered voltage against the relaxed ones
    bound_violation: float = float("nan")  # per unit, the recovered voltage against the bounds and flow limits


def relaxation(ppc: dict, kind: str = "sdp", rank_tol: float = 1e-6, solver: str | None = None,
               min_resistance: float = 0.0) -> RelaxationResult:
    """SDP (`kind="sdp"`) or SOCP (`kind="socp"`, 2x2 psd on the branches) relaxation of the AC OPF
    in the bus injection model (Low 2014 Part I, Sec. IV-C). One generator per bus. The rank
    counts the eigenvalues of the relaxed matrix above `rank_tol` times the largest; on the
    cases of Bukhsh et al. the exact ones have a second eigenvalue below 1e-7 of the first and
    WB5, which is not exact, 1e-4, so the tolerance sits between them.

    The solver is Clarabel at its default tolerances, or `solver`; SCS, by request or as the
    fallback, runs at eps 1e-8, since at its defaults it stops 1e-5 to 1e-2 short and reports
    'optimal'. `min_resistance` > 0 gives every branch with a smaller resistance that one (per
    unit), the 1e-5 of Lavaei & Low 2012 (abstract and Sec. III) and the 1e-5 to 1e-3 of Bukhsh et al. 2013 (Sec. VI), without which
    a network with lossless transformers cannot meet their condition for exactness. `mismatch` is
    the largest difference, in MVA, between the injections of the recovered voltage and those of
    the relaxed matrix, and `bound_violation` the largest violation, in per unit, of the voltage
    bounds, the generator limits and the flow limits by that voltage (both nan where the rank is
    not one). A status 'optimal_inaccurate' means the solver stopped short of its tolerances, so
    the objective is then not certified as a lower bound."""
    _require_supported(ppc)
    import cvxpy as cp
    from pypower.idx_brch import F_BUS, RATE_A, T_BUS
    from pypower.idx_bus import PD, QD, VMAX, VMIN
    from pypower.idx_gen import GEN_BUS, PMAX, PMIN, QMAX, QMIN
    from pypower.makeYbus import makeYbus

    c = _internal(ppc)
    base, bus, gen, branch = c["baseMVA"], c["bus"], c["gen"], c["branch"]
    if min_resistance > 0:
        from pypower.idx_brch import BR_R
        branch = branch.copy()
        branch[:, BR_R] = np.maximum(branch[:, BR_R], min_resistance)
    gencost = _gencost(c)
    n, nl = len(bus), len(branch)
    gbus = gen[:, GEN_BUS].astype(int)
    if len(set(gbus.tolist())) != len(gbus):
        raise NotImplementedError("relaxation() assumes at most one generator per bus")
    Ybus, Yf, Yt = (np.asarray(m.todense()) for m in makeYbus(base, bus, branch))
    f, t = branch[:, F_BUS].astype(int), branch[:, T_BUS].astype(int)

    W = cp.Variable((n, n), hermitian=True)
    S = cp.sum(cp.multiply(W, np.conj(Ybus)), axis=1)          # S_j = sum_k conj(Y_jk) W_jk
    p, q = cp.real(S), cp.imag(S)
    pd, qd = bus[:, PD] / base, bus[:, QD] / base
    pmin = np.full(n, 0.0); pmax = np.full(n, 0.0); qmin = np.full(n, 0.0); qmax = np.full(n, 0.0)
    pmin[gbus], pmax[gbus] = gen[:, PMIN] / base, gen[:, PMAX] / base
    qmin[gbus], qmax[gbus] = gen[:, QMIN] / base, gen[:, QMAX] / base
    cons = [p + pd >= pmin, p + pd <= pmax, q + qd >= qmin, q + qd <= qmax,
            cp.real(cp.diag(W)) >= bus[:, VMIN] ** 2, cp.real(cp.diag(W)) <= bus[:, VMAX] ** 2]
    rate = branch[:, RATE_A] / base
    for l in np.flatnonzero(rate > 0):
        Sf = cp.sum(cp.multiply(W[f[l], :], np.conj(Yf[l, :])))
        St = cp.sum(cp.multiply(W[t[l], :], np.conj(Yt[l, :])))
        cons += [cp.abs(Sf) <= rate[l], cp.abs(St) <= rate[l]]
    if kind == "sdp":
        cons.append(W >> 0)
    elif kind == "socp":
        for l in range(nl):
            j, k = f[l], t[l]
            cons.append(cp.bmat([[W[j, j], W[j, k]], [W[k, j], W[k, k]]]) >> 0)
    else:
        raise ValueError("kind must be 'sdp' or 'socp'")
    c2, c1, c0 = _cost_coefficients(gencost)
    pg_mw = base * (p[gbus] + pd[gbus])
    cost = cp.sum(cp.multiply(c2, cp.square(pg_mw)) + cp.multiply(c1, pg_mw) + c0)
    prob = cp.Problem(cp.Minimize(cost), cons)
    scs = {"eps": 1e-8, "max_iters": 200000}
    if solver == "SCS":
        prob.solve(solver=cp.SCS, **scs)
    else:
        try:
            prob.solve(solver=solver or cp.CLARABEL)
        except cp.SolverError:
            prob.solve(solver=cp.SCS, **scs)
    if W.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        # no solution: an infeasible relaxation proves the OPF infeasible (cvxpy gives the value +inf,
        # Lavaei & Low 2012, Example 2), an unbounded or failed one returns its status; a solver that
        # gave up can leave its last iterate in the variables, which is no bound and is not returned
        nb_all = len(ppc["bus"])
        told = prob.status in ("infeasible", "infeasible_inaccurate", "unbounded", "unbounded_inaccurate") and prob.value is not None
        return RelaxationResult(prob.status, float(prob.value) if told else float("nan"),
                                np.full((n, n), np.nan + 0j), np.zeros(0), 0, None, np.full(nb_all, np.nan))
    Wv = np.asarray(W.value)
    Wv = 0.5 * (Wv + Wv.conj().T)
    ev, U = np.linalg.eigh(Wv)
    rank = int(np.sum(ev > rank_tol * ev.max()))
    V = None
    if rank == 1:
        V = np.sqrt(ev[-1]) * U[:, -1]
        from pypower.idx_bus import BUS_TYPE, REF
        ref = int(np.flatnonzero(bus[:, BUS_TYPE] == REF)[0])
        V = V * np.exp(-1j * np.angle(V[ref]))
    pg_bus = np.full(len(ppc["bus"]), np.nan)
    on = c["order"]["bus"]["status"]["on"]
    S_W = np.sum(Wv * np.conj(Ybus), axis=1)
    pg_bus[on] = base * (np.real(S_W) + pd)
    mismatch = violation = float("nan")
    if V is not None:
        S_V = V * np.conj(Ybus @ V)
        mismatch = float(base * np.max(np.abs(S_V - S_W)))
        vm, pv, qv = np.abs(V), S_V.real + pd, S_V.imag + qd
        lim = np.flatnonzero(rate > 0)
        Sf = np.abs(V[f[lim]] * np.conj(Yf[lim] @ V)); St = np.abs(V[t[lim]] * np.conj(Yt[lim] @ V))
        violation = float(np.max(np.r_[bus[:, VMIN] - vm, vm - bus[:, VMAX], pmin - pv, pv - pmax, qmin - qv, qv - qmax,
                                       Sf - rate[lim], St - rate[lim], 0.0]))
        Vext = np.full(len(ppc["bus"]), np.nan + 0j); Vext[on] = V; V = Vext
    return RelaxationResult(prob.status, float(prob.value), Wv, ev, rank, V, pg_bus, mismatch, violation)


# --- a second AC OPF solver, independent of PYPOWER -------------------------------------------


def _polar_problem(ppc: dict):
    """Functions of the AC OPF in polar coordinates with exact derivatives, for `ac_opf_scipy`
    and for the finite-difference test of the derivatives. Variables x = (theta, |V|, P_g, Q_g)
    in per unit, internal bus order. Returns a namespace with cost, balance, flows, their
    Jacobians and Hessians (the latter as functions of x and the multipliers), and the data."""
    from types import SimpleNamespace

    from pypower.d2ASbr_dV2 import d2ASbr_dV2
    from pypower.d2Sbus_dV2 import d2Sbus_dV2
    from pypower.dAbr_dV import dAbr_dV
    from pypower.dSbr_dV import dSbr_dV
    from pypower.dSbus_dV import dSbus_dV
    from pypower.idx_brch import F_BUS, RATE_A, T_BUS
    from pypower.idx_bus import BUS_TYPE, PD, QD, REF
    from pypower.idx_gen import GEN_BUS
    from pypower.makeYbus import makeYbus
    from scipy.sparse import csr_matrix

    c = _internal(ppc)
    base, bus, gen, branch = c["baseMVA"], c["bus"], c["gen"], c["branch"]
    gencost = _gencost(c)
    n, ng = len(bus), len(gen)
    Ybus_s, Yf_s, Yt_s = makeYbus(base, bus, branch)
    Ybus, Yf, Yt = (np.asarray(m.todense()) for m in (Ybus_s, Yf_s, Yt_s))
    gbus = gen[:, GEN_BUS].astype(int)
    Cg = np.zeros((n, ng)); Cg[gbus, np.arange(ng)] = 1.0
    sd = (bus[:, PD] + 1j * bus[:, QD]) / base
    ref = int(np.flatnonzero(bus[:, BUS_TYPE] == REF)[0])
    c2, c1, c0 = _cost_coefficients(gencost)
    f, t = branch[:, F_BUS].astype(int), branch[:, T_BUS].astype(int)
    rated = np.flatnonzero(branch[:, RATE_A] > 0); rate = branch[rated, RATE_A] / base
    # flows as (|S| / rating)^2 <= 1: unscaled squares (625 p.u.^2 on Bukhsh's cases) stall the barrier method
    scale = 1.0 / np.r_[rate, rate] ** 2

    def split(x):
        return x[:n], x[n:2 * n], x[2 * n:2 * n + ng], x[2 * n + ng:]

    def cost(x):
        _th, _vm, pg, _qg = split(x); p = base * pg
        return float(np.sum(c2 * p ** 2 + c1 * p + c0))

    def balance(x):
        th, vm, pg, qg = split(x); V = vm * np.exp(1j * th)
        S = V * np.conj(Ybus @ V)
        mis = S - (Cg @ (pg + 1j * qg) - sd)
        return np.r_[mis.real, mis.imag, th[ref]]

    def flows(x):
        th, vm, _pg, _qg = split(x); V = vm * np.exp(1j * th)
        Sf = V[f[rated]] * np.conj(Yf[rated] @ V); St = V[t[rated]] * np.conj(Yt[rated] @ V)
        return np.r_[np.abs(Sf) ** 2, np.abs(St) ** 2] * scale

    nx = 2 * n + 2 * ng
    dense = lambda m: np.asarray(m.todense()) if hasattr(m, "todense") else np.asarray(m)

    def cost_grad(x):
        g = np.zeros(nx); g[2 * n:2 * n + ng] = base * (2 * c2 * base * x[2 * n:2 * n + ng] + c1)
        return g

    def cost_hess(x):
        H = np.zeros((nx, nx)); i = np.arange(2 * n, 2 * n + ng); H[i, i] = 2 * c2 * base ** 2
        return H

    def balance_jac(x):
        th, vm, _pg, _qg = split(x); V = vm * np.exp(1j * th)
        dS_dVm, dS_dVa = (dense(m) for m in dSbus_dV(Ybus_s, V))
        J = np.zeros((2 * n + 1, nx))
        J[:n, :n], J[:n, n:2 * n], J[:n, 2 * n:2 * n + ng] = dS_dVa.real, dS_dVm.real, -Cg
        J[n:2 * n, :n], J[n:2 * n, n:2 * n], J[n:2 * n, 2 * n + ng:] = dS_dVa.imag, dS_dVm.imag, -Cg
        J[2 * n, ref] = 1.0
        return J

    def balance_hess(x, lam):
        th, vm, _pg, _qg = split(x); V = vm * np.exp(1j * th)
        H = np.zeros((nx, nx))
        for part, l in ((np.real, lam[:n]), (np.imag, lam[n:2 * n])):     # Re S and Im S, Tech. Note 2
            Gaa, Gav, Gva, Gvv = (dense(m) for m in d2Sbus_dV2(Ybus_s, V, l))
            H[:2 * n, :2 * n] += part(np.block([[Gaa, Gav], [Gva, Gvv]]))
        return H

    if rated.size:
        nl = len(rated); br = branch[rated]; Yfr, Ytr = Yf_s[rated], Yt_s[rated]
        Cf = csr_matrix((np.ones(nl), (np.arange(nl), f[rated])), (nl, n))
        Ct = csr_matrix((np.ones(nl), (np.arange(nl), t[rated])), (nl, n))

    def flows_jac(x):
        th, vm, _pg, _qg = split(x); V = vm * np.exp(1j * th)
        dSf_dVa, dSf_dVm, dSt_dVa, dSt_dVm, Sf, St = dSbr_dV(br, Yfr, Ytr, V)
        dAf_dVa, dAf_dVm, dAt_dVa, dAt_dVm = (dense(m) for m in dAbr_dV(dSf_dVa, dSf_dVm, dSt_dVa, dSt_dVm, Sf, St))
        J = np.zeros((2 * nl, nx))
        J[:nl, :n], J[:nl, n:2 * n], J[nl:, :n], J[nl:, n:2 * n] = dAf_dVa, dAf_dVm, dAt_dVa, dAt_dVm
        return scale[:, None] * J

    def flows_hess(x, mu):
        th, vm, _pg, _qg = split(x); V = vm * np.exp(1j * th)
        dSf_dVa, dSf_dVm, dSt_dVa, dSt_dVm, Sf, St = dSbr_dV(br, Yfr, Ytr, V)
        H = np.zeros((nx, nx)); mu = scale * mu
        for dVa, dVm, S, C, Y, m in ((dSf_dVa, dSf_dVm, Sf, Cf, Yfr, mu[:nl]), (dSt_dVa, dSt_dVm, St, Ct, Ytr, mu[nl:])):
            Haa, Hav, Hva, Hvv = (dense(h) for h in d2ASbr_dV2(dVa, dVm, S, C, Y, V, m))
            H[:2 * n, :2 * n] += np.block([[Haa, Hav], [Hva, Hvv]]).real
        return H

    return SimpleNamespace(**{k: v for k, v in locals().items() if not k.startswith("_")})


def _gradient_condition(gradient_norm: float, multiplier: float) -> float:
    """The gradient condition of Wang, Murillo-Sanchez, Zimmerman & Thomas 2007, Fig. 5 (gcond), as in PIPS
    (pypower/pips.py, gradcond): the infinity norm of the Lagrangian's gradient over one plus the largest
    multiplier in absolute value."""
    return gradient_norm / (1.0 + multiplier)


def ac_opf_scipy(ppc: dict, start: dict | None = None, tol: float = 1e-9, maxiter: int = 3000,
                 hessian: str = "bfgs") -> AcOpfResult:
    """AC OPF in polar coordinates (Bukhsh et al. 2013, Sec. II-A, eqs. (1)-(10) without the
    line limits when ratings are zero) solved by scipy's trust-region constrained method. Meant
    for small cases and as an independent check of PYPOWER's interior-point solver, which fails
    numerically on WB2 and WB3. Variables (theta, |V|, P_g, Q_g); equalities: the power balance
    S_j(V) = S_g,j - S_d,j at every bus and theta_ref = 0; bounds on |V|, P_g, Q_g; apparent-power
    limits at both ends of rated branches. Costs polynomial of degree <= 2.

    The Jacobians of the power balance and of the flow limits, the latter normalized as
    (|S| / rating)^2 <= 1, are exact (Zimmerman 2010, MATPOWER Technical Note 2, Secs. 3-5, via
    PYPOWER's dSbus_dV, dSbr_dV, dAbr_dV). hessian='bfgs' (default) lets the method build
    quasi-Newton Hessians, which are positive definite, so the iteration does not follow
    negative curvature (which basin a start ends in is still a property of the path, and the
    first derivatives alone are exact); hessian='exact' uses the second derivatives of Technical Note 2, converges in fewer steps,
    but follows negative curvature and leaves even the published local optima of WB5 and
    case9mod for the global one. `success` requires feasibility, every constraint met to 1e-6 per
    unit (`max_violation`: the balance, the bounds on |V|, P_g, Q_g and the flow limits), and
    first-order optimality: `optimality`, the infinity norm of the Lagrangian's gradient, divided
    by 1 plus the largest multiplier below 1e-6, the gradient condition of Wang, Murillo-Sanchez,
    Zimmerman & Thomas 2007 (Fig. 5, gcond), with PIPS's default tolerance (pypower/pips.py, gradtol), and a
    barrier parameter below 1e-7 at the end (`barrier`), which stands for the complementarity condition of
    the same figure: the method solves a sequence of barrier problems, a stationary point of one of them
    passes the gradient condition with every active limit about the barrier parameter short of its bound,
    and scipy's own gradient test would end a run there, so it is switched off (gtol = 0) and only the
    step-size test ends a run. An absolute
    threshold depends on the cost's scale: on case39 a run stopped at PIPS's optimum (objective
    5e-9 relative) has optimality 1.6e-5 against multipliers of 1.4e3. The optimality test follows
    the warning of Bukhsh et al. 2013, Sec. IV, that a solver may stop at a point that is not a
    local optimum. `status` is scipy's message, which says when `maxiter` ended the run.

    With hessian='bfgs' the quasi-Newton approximations of the constraint Hessians are positive
    definite while those of the power balance are indefinite, so the model is poor and from a far
    start the method crawls on small trust radii (LMBM3, 21 starts: four converge and 17 do not,
    with 12000 iterations as with 3000, measured 2026-11-30; with 'exact' 16 converged in a median
    of 72 iterations, measured 2026-10-31, before `success` asked for the barrier). LMBM3 is the
    exception, so
    'bfgs' stays the default: over the nine Bukhsh cases' random starts 'exact' converges less
    often elsewhere, most of its runs ending infeasible (case22loop 1 of 21 against 20, case30loop
    2 against 20, case9mod 9 against 14 to 16; measured 2026-10-31). A run that ends on the step
    size (`xtol`, status 2) short of optimality is a symptom of the same, not a separate failure,
    and is reported as not converged. A restart from the end point would be a new run, not a
    continuation: scipy's interior-point method sets every slack to at least 1 whatever the start
    (`tr_interior_point`, s0 = max(-1.5 c, 1)), which is also why 'exact' leaves even a published
    local optimum it is started at."""
    _require_supported(ppc)
    from pypower.idx_bus import VA, VM, VMAX, VMIN
    from pypower.idx_gen import PG, PMAX, PMIN, QG, QMAX, QMIN
    from scipy.optimize import BFGS, Bounds, NonlinearConstraint, minimize

    P = _polar_problem(ppc)
    c, bus, gen, base, n, rated, split, balance = P.c, P.bus, P.gen, P.base, P.n, P.rated, P.split, P.balance

    # starting point: the case's own values unless overridden (external order for the override)
    vm0, va0 = bus[:, VM].copy(), np.radians(bus[:, VA]); pg0, qg0 = gen[:, PG] / base, gen[:, QG] / base
    if start:
        on_b = c["order"]["bus"]["status"]["on"]; on_g = _gen_index(c)
        if "vm" in start: vm0 = np.asarray(start["vm"])[on_b]
        if "va_deg" in start: va0 = np.radians(np.asarray(start["va_deg"])[on_b])
        if "pg" in start: pg0 = np.asarray(start["pg"])[on_g] / base
        if "qg" in start: qg0 = np.asarray(start["qg"])[on_g] / base
    x0 = np.r_[va0, vm0, pg0, qg0]
    # no bounds on the angles: a configuration wound around a loop must cross +-pi somewhere, and an
    # angle stuck at such a bound produced a spurious first-order point on the 22-bus loop
    lb = np.r_[np.full(n, -np.inf), bus[:, VMIN], gen[:, PMIN] / base, gen[:, QMIN] / base]
    ub = np.r_[np.full(n, np.inf), bus[:, VMAX], gen[:, PMAX] / base, gen[:, QMAX] / base]
    if hessian not in ("bfgs", "exact"):
        raise ValueError("hessian must be 'bfgs' or 'exact'")
    exact = hessian == "exact"
    cons = [NonlinearConstraint(P.balance, 0.0, 0.0, jac=P.balance_jac, hess=P.balance_hess if exact else BFGS())]
    if rated.size:
        cons.append(NonlinearConstraint(P.flows, -np.inf, 1.0, jac=P.flows_jac, hess=P.flows_hess if exact else BFGS()))
    res = minimize(P.cost, np.clip(x0, lb, ub), jac=P.cost_grad, hess=P.cost_hess, method="trust-constr",
                   bounds=Bounds(lb, ub), constraints=cons, options={"xtol": tol, "gtol": 0.0, "maxiter": maxiter})
    th, vm, pg, qg = split(res.x)
    violation = max(float(np.max(np.abs(balance(res.x)))), float(np.max(np.r_[lb - res.x, res.x - ub, 0.0])),
                    float(np.max(np.r_[P.flows(res.x) - 1.0, 0.0])) if rated.size else 0.0)
    feasible = violation < 1e-6
    # first-order optimality relative to the multipliers, Wang et al. 2007, Fig. 5, gcond, as in PIPS (pypower/pips.py,
    # gradcond = |L_x|_inf / (1 + max(|lam|_inf, |mu|_inf)) < gradtol = 1e-6); res.v holds the multipliers
    # of every constraint block, the bounds included
    multiplier = max((float(np.max(np.abs(v))) for v in res.v if np.size(v)), default=0.0)
    gradcond = _gradient_condition(float(res.optimality), multiplier)
    # complementarity: the method solves barrier problems, and a stationary point of one of them keeps
    # every active inequality about the barrier parameter over its multiplier short of its bound. The
    # gradient test of scipy ends a run at any barrier parameter (hence gtol = 0 above); the step-size
    # test waits for it to fall below 1e-8 (barrier_tol), and a run that maxiter ended may hold any
    barrier = float(getattr(res, "barrier_parameter", 0.0))
    vm_ext = np.full(len(ppc["bus"]), np.nan); va_ext = np.full(len(ppc["bus"]), np.nan)   # NaN at buses out of service
    on_b = c["order"]["bus"]["status"]["on"]; on_g = _gen_index(c)
    vm_ext[on_b], va_ext[on_b] = vm, np.degrees(th)
    pg_ext = np.zeros(len(ppc["gen"])); qg_ext = np.zeros(len(ppc["gen"])); pg_ext[on_g], qg_ext[on_g] = base * pg, base * qg
    return AcOpfResult(bool(feasible and gradcond < 1e-6 and barrier < 1e-7), float(res.fun), vm_ext, va_ext, pg_ext, qg_ext,
                       optimality=float(res.optimality), status=str(res.message), max_violation=violation, barrier=barrier)


# --- classification of a first-order point -----------------------------------------------------

@dataclass
class KktResult:
    objective: float
    vm: NDArray
    va_deg: NDArray
    pg: NDArray
    qg: NDArray
    residual: float                  # infinity norm of the KKT system at the point found
    moved: float                     # infinity norm of the step from the start, in per unit and rad
    multipliers_ok: bool             # signs of the multipliers of the active bounds and flow limits
    licq: bool                       # active constraint gradients linearly independent
    min_multiplier: float            # smallest multiplier of an active inequality (+inf: none active)
    min_curvature: float             # smallest eigenvalue of the reduced Hessian (+inf: no tangent)
    is_strict_minimum: bool
    lam_p: NDArray = None            # multipliers of the active power balance per bus, $/MWh (MATPOWER's LAM_P); 0 at buses out
    lam_q: NDArray = None            # multipliers of the reactive power balance per bus, $/Mvarh (LAM_Q)


def _solve_equilibrated(K: NDArray, rhs: NDArray, sweeps: int = 20) -> NDArray:
    """Solve the symmetric KKT system K s = rhs after symmetric equilibration D K D, D diagonal
    with every row of D K D of infinity norm near one (Ruiz 2001, 'A scaling algorithm to
    equilibrate both rows and columns norms in matrices', RAL-TR-2001-034, Algorithm 2.1). In per
    unit the Hessian block reaches 1e7 while the constraint block is of order one, so K itself can
    have a condition number of 1e15 with D K D near 1e5 (case39mod1 of Bukhsh et al.), and an
    unscaled least-squares solve cuts the smallest singular value off as rank deficiency and
    stalls Newton's method. Least squares remains the fallback for a singular K (LICQ fails)."""
    d = np.ones(len(K))
    for _ in range(sweeps):
        r = np.abs(d[:, None] * K * d[None, :]).max(axis=1)
        d = d / np.sqrt(np.where(r > 0, r, 1.0))
    try:
        return d * np.linalg.solve(d[:, None] * K * d[None, :], d * rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(K, rhs, rcond=None)[0]


def kkt_point(ppc: dict, start: dict, active_tol: float = 1e-6, tol: float = 1e-11, maxiter: int = 50) -> KktResult:
    """Polish a near-optimal point of the AC OPF to a first-order point and classify it, without
    an optimization run whose path could leave the basin.

    The active set is read off the start: variables within `active_tol` of a bound are fixed
    there, flow limits within `active_tol` of 1 become equalities, the reference angle is
    fixed; a bound implied by the others (whose gradient makes the active ones dependent) is
    released again. On the remaining variables z the problem is equality constrained, min f s.t. g(z) = 0
    with g the power balance and the active flows, and Newton's method is applied to its KKT
    system (grad f + J^T lam, g) = 0 with the exact Hessian of the Lagrangian (derivatives:
    Zimmerman 2010, MATPOWER Technical Note 2, via `_polar_problem`). The point is a strict
    local minimum if the multipliers of the active inequalities are strictly positive and the
    Hessian of the Lagrangian is positive definite on the null space of J, the second-order
    sufficient conditions in their projected form (Nocedal & Wright 1999, Thm. 12.6 and Sec. 12.4,
    'Second-order conditions and projected Hessians': with a unique multiplier, i.e. linearly
    independent active gradients (LICQ, Def. 12.1), and strict complementarity (Def. 12.2) the
    critical cone is the null space of the active gradients and the condition reads Z^T H Z > 0).
    Bukhsh et al. 2013, Sec. IV, check first-order optimality and restarts from a small box;
    this adds the second-order test. `start` needs 'vm', 'va_deg', 'pg', 'qg' in external order.

    The unit of the cost moves no optimum, so it must not move the verdict: the cost is divided by
    the largest entry of its gradient at the start, and the residual of the stationarity condition
    and the multipliers are tested in that unit (the thresholds 1e-8 and 1e-7 are then relative to
    the marginal cost, as the optimality test of `ac_opf_scipy` is relative to the multipliers).
    `residual` is reported in that unit, the multipliers, the prices and the curvature in the
    unit of the case."""
    _require_supported(ppc)
    from pypower.idx_gen import GEN_BUS, GEN_STATUS
    g = np.asarray(ppc["gen"], dtype=float)
    on_bus = g[g[:, GEN_STATUS] > 0, GEN_BUS]
    if len(set(on_bus.tolist())) != len(on_bus):
        raise NotImplementedError("two generators at one bus split their reactive output along a direction of zero "
                                  "curvature, so the second-order test cannot certify the point")
    from pypower.idx_bus import VMAX, VMIN
    from pypower.idx_gen import PMAX, PMIN, QMAX, QMIN
    from scipy.linalg import null_space

    P = _polar_problem(ppc)
    c, bus, gen, base, n = P.c, P.bus, P.gen, P.base, P.n
    on_b = c["order"]["bus"]["status"]["on"]; on_g = _gen_index(c)
    x = np.r_[np.radians(np.asarray(start["va_deg"], dtype=float)[on_b]), np.asarray(start["vm"], dtype=float)[on_b],
              np.asarray(start["pg"], dtype=float)[on_g] / base, np.asarray(start["qg"], dtype=float)[on_g] / base]
    x[:n] -= x[P.ref]                                                  # reference angle zero
    x0 = x.copy()
    lb = np.r_[np.full(n, -np.inf), bus[:, VMIN], gen[:, PMIN] / base, gen[:, QMIN] / base]
    ub = np.r_[np.full(n, np.inf), bus[:, VMAX], gen[:, PMAX] / base, gen[:, QMAX] / base]
    at_lb, at_ub = x - lb < active_tol, ub - x < active_tol
    x[at_lb], x[at_ub] = lb[at_lb], ub[at_ub]
    fixed = at_lb | at_ub; fixed[P.ref] = True
    free = np.flatnonzero(~fixed)
    act = np.flatnonzero(P.flows(x) > 1.0 - active_tol) if P.rated.size else np.zeros(0, dtype=int)
    nb = 2 * n                                                         # balance rows without the reference row
    unit = float(np.max(np.abs(P.cost_grad(x)))) or 1.0                # the cost's unit: its largest marginal cost at the start

    def cost_grad(x):
        return P.cost_grad(x) / unit

    def g(x):
        return np.r_[P.balance(x)[:nb], P.flows(x)[act] - 1.0] if act.size else P.balance(x)[:nb]

    def J(x):
        return np.vstack([P.balance_jac(x)[:nb], P.flows_jac(x)[act]]) if act.size else P.balance_jac(x)[:nb]

    def hess_lagrangian(x, lam):
        H = P.cost_hess(x) / unit + P.balance_hess(x, np.r_[lam[:nb], 0.0])
        if act.size:
            mu = np.zeros(2 * len(P.rated)); mu[act] = lam[nb:]
            H = H + P.flows_hess(x, mu)
        return H

    # A bound can be implied by the others: a bus without load at the end of a line takes the voltage of
    # its neighbor, and with the neighbor at a limit it sits at the same limit. Fixing both makes the
    # active gradients dependent (LICQ fails), the Newton matrix singular and the multipliers not unique.
    # Such a bound is released, one at a time, among the bounds whose columns carry a dependency of the
    # rows: a strict local minimum without it that satisfies it is one with it (the feasible set only
    # grows when a constraint is dropped), and the bound test below checks that it is satisfied.
    while True:
        Jx = J(x)
        u, s, _ = np.linalg.svd(Jx[:, free], full_matrices=True)
        s = np.r_[s, np.zeros(Jx.shape[0] - len(s))]
        W = u[:, s <= 1e-9 * s.max()]                                  # left null space: the dependencies
        if not W.shape[1]:
            break
        weight = np.abs(W.T @ Jx).max(axis=0); weight[~fixed] = 0.0; weight[P.ref] = 0.0
        if weight.max() <= 1e-9 * s.max():
            break                                                      # a dependency no bound explains
        # of the bounds that carry the dependency, the one farther from its limit in the start is the
        # one that does not bind (a leaf with a small load sits just below its neighbor's limit, and
        # releasing the neighbor's bound instead leaves the neighbor above it); equal distances, as
        # for a leaf without load, are decided by the weight
        cand = np.flatnonzero(weight > 0.1 * weight.max())
        dist = np.round(np.where(at_lb[cand], x0[cand] - lb[cand], ub[cand] - x0[cand]) / 1e-12)
        k = int(cand[np.lexsort((weight[cand], dist))[-1]])
        fixed[k] = at_lb[k] = at_ub[k] = False
        free = np.flatnonzero(~fixed)

    lam = np.linalg.lstsq(J(x)[:, free].T, -cost_grad(x)[free], rcond=None)[0]
    best = (np.inf, x, lam)                                            # the iterate of the smallest residual
    for _ in range(maxiter):
        Jx = J(x); Jf = Jx[:, free]
        F = np.r_[cost_grad(x)[free] + Jf.T @ lam, g(x)]
        if np.max(np.abs(F)) < best[0]:
            best = (float(np.max(np.abs(F))), x, lam)
        if np.max(np.abs(F)) < tol:
            break
        H = hess_lagrangian(x, lam)[np.ix_(free, free)]
        K = np.block([[H, Jf.T], [Jf, np.zeros((len(lam), len(lam)))]])
        with np.errstate(all="ignore"):
            step = _solve_equilibrated(K, -F)
        x_new = x.copy(); x_new[free] += step[:len(free)]
        # a wrong active set can make the iteration diverge: stop at the last finite iterate, which
        # then fails the tests below instead of raising
        with np.errstate(all="ignore"):
            finite = np.all(np.isfinite(step)) and np.all(np.isfinite(P.balance(x_new))) and np.isfinite(P.cost(x_new))
        if not finite:
            break
        x = x_new; lam = lam + step[len(free):]
    # at the rounding floor of the Newton matrix further steps only add noise and can leave the basin:
    # the result is the iterate of the smallest residual, not the last one
    Jx = J(x); Jf = Jx[:, free]
    if np.max(np.abs(np.r_[cost_grad(x)[free] + Jf.T @ lam, g(x)])) > best[0]:
        _, x, lam = best
    Jx = J(x); Jf = Jx[:, free]
    residual = float(np.max(np.abs(np.r_[cost_grad(x)[free] + Jf.T @ lam, g(x)])))
    # multipliers of the fixed variables: the reduced gradient must point into the feasible side
    red = cost_grad(x) + Jx.T @ lam
    sign_tol = 1e-7
    both = at_lb & at_ub                                               # lb = ub: any sign is admissible
    ok = bool(np.all(red[at_lb & ~both] > -sign_tol) and np.all(red[at_ub & ~both] < sign_tol)
              and np.all(lam[nb:] > -sign_tol) and np.all(x >= lb - 1e-9) and np.all(x <= ub + 1e-9)
              and (not P.rated.size or np.all(P.flows(x) <= 1.0 + 1e-9)))
    # strict complementarity: with a vanishing multiplier the critical cone is larger than the null
    # space of J and the test below would not be sufficient
    mults = np.r_[red[at_lb & ~both], -red[at_ub & ~both], lam[nb:]]
    min_mult = float(mults.min()) if mults.size else float("inf")
    licq = bool(np.linalg.matrix_rank(Jf) == Jf.shape[0])             # bounds are unit vectors, already eliminated
    Z = null_space(Jf) if len(free) else np.zeros((0, 0))
    if Z.shape[1]:
        Hf = hess_lagrangian(x, lam)[np.ix_(free, free)]
        eig = np.linalg.eigvalsh(Z.T @ Hf @ Z)
        curv = float(eig.min())
        curv_scale = max(1.0, float(np.abs(eig).max()))                 # the test below is relative to the reduced Hessian
    else:
        curv, curv_scale = float("inf"), 1.0
    th, vm, pg, qg = P.split(x)
    vm_ext = np.full(len(ppc["bus"]), np.nan); va_ext = np.full(len(ppc["bus"]), np.nan)   # NaN at buses out of service
    vm_ext[on_b], va_ext[on_b] = vm, np.degrees(th)
    pg_ext = np.zeros(len(ppc["gen"])); qg_ext = np.zeros(len(ppc["gen"])); pg_ext[on_g], qg_ext[on_g] = base * pg, base * qg
    # the balance rows are S(V) - (S_g - S_d) per bus, so grad f + J^T lam = 0 gives lam_i = dcost/dP_g,i in $/h per
    # unit: the price per MWh is lam / base (MATPOWER's LAM_P and LAM_Q, manual Sec. 6.1)
    lam_p = np.zeros(len(ppc["bus"])); lam_q = np.zeros(len(ppc["bus"]))
    lam_p[on_b], lam_q[on_b] = unit * lam[:n] / base, unit * lam[n:nb] / base
    return KktResult(P.cost(x), vm_ext, va_ext, pg_ext, qg_ext, residual, float(np.max(np.abs(x - x0))), ok, licq, unit * min_mult, unit * curv,
                     bool(residual < 1e-8 and ok and licq and min_mult > 1e-7 and curv > 1e-10 * curv_scale), lam_p, lam_q)
