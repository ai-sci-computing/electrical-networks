"""DC power flow, PTDF, LODF, islanding detection, and N-1 post-outage flows.

Formulas from the MATPOWER User's Manual 8.0 (Zimmerman & Murillo-Sanchez 2024),
Sec. 4.5, eqs. (4.35)-(4.39); the LODF formula in terms of pre-contingency PTDFs is
also Guo, Fu, Li & Shahidehpour, IEEE Trans. Power Systems 24(3) (2009), eq. (3).

For the mathematician
---------------------
Everything here is linear algebra on the weighted Laplacian L = A diag(b) A^T of the
network (`gridnet.graph`), with b = 1/(x tau) per branch (`gridnet.admittance`):

* DC power flow: nodal injections P (generation minus demand, per-unit) determine
  angles by L theta = P - P_shift, and branch flows by f = diag(b) A^T theta + Pf_shift.
  L is singular, so one bus is fixed as the angle reference ("slack" bus) or, more
  generally, the mismatch is distributed over buses by weights w. All choices give the
  same flows for balanced P (sum zero).
* PTDF ("power transfer distribution factors"): the linear map H from injections to
  flows, H = diag(b) A^T L_k^{-1} with L_k the Laplacian with the slack row and column
  removed and a zero column reinserted (eq. 4.36). Its columns depend on the slack; the
  differences of columns do not.
* Branch-endpoint sensitivities Hbr = H A (eq. 4.38): column k is the flow pattern of a
  unit transfer from the from-bus to the to-bus of branch k. The diagonal element
  h_kk = b_k R_k with R_k the effective resistance across branch k is, for positive
  reactances, the fraction of that transfer carried by the branch itself (the
  "self-sensitivity", in [0, 1]; with negative reactances, series capacitors, h_kk can leave
  [0, 1], as on 22 branches of PEGASE), and
  sum_k h_kk = tr(diag(b) A^T L^+ A) = tr(L^+ L) = rank L = n - c, the identity known as
  Foster's theorem.
* LODF ("line outage distribution factors"): removing branch k is the rank-one update
  L -> L - b_k a_k a_k^T. By the Sherman-Morrison formula the flow change on branch l per
  unit of pre-outage flow on k is l_lk = h_lk / (1 - h_kk) (eq. 4.39). The denominator
  vanishes exactly when h_kk = 1, i.e. when all of the endpoint transfer goes through k
  itself: k is a bridge and its outage islands the network. Those columns are undefined
  and are returned as NaN.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse.linalg as spla
from numpy.typing import ArrayLike, NDArray

from gridnet.admittance import dc_model
from gridnet.network import Network

ISLAND_TOL = 1e-9
SPARSE_ABOVE = 1000        # buses; above this the sparse path is the default


def _dc_unknowns(net: Network, slack: int) -> NDArray[np.bool_]:
    """Mask of the buses whose angle the DC power flow solves for: all but the slack and the
    buses typed isolated (4). Raises ValueError when a branch is in service at an isolated bus
    or the slack is one."""
    isolated = net.bus_type == 4
    tied = (net.status != 0) & (isolated[net.from_bus] | isolated[net.to_bus])
    if tied.any():
        raise ValueError(f"branch(es) {np.flatnonzero(tied).tolist()} in service at a bus typed isolated (4); "
                         "switch them off or retype the bus")
    if isolated[slack]:
        raise ValueError(f"the slack bus {slack} is typed isolated (4)")
    return (np.arange(net.n_bus) != slack) & ~isolated


class _ReducedLaplacian:
    """The DC Laplacian with the slack row and column removed, factored once; `solve`
    maps a right-hand side on the non-slack buses to angles there. Dense LU or SuperLU.
    Buses typed isolated (4) are left out as well: they have no branch in service
    (`gridnet.network.from_ppc` switches them off, as MATPOWER's ext2int does), their rows
    would be zero and the matrix singular. Their angle stays zero and they take no injection.
    A network with a branch in service at such a bus is refused."""

    def __init__(self, net: Network, slack: int, sparse: bool):
        self.n = net.n_bus
        self.k = slack
        self.keep = _dc_unknowns(net, slack)
        self.Bbus, self.Bf, self.Pbus_shift, self.Pf_shift = dc_model(net, sparse=sparse)
        self.sparse = sparse
        if sparse:
            idx = np.flatnonzero(self.keep)
            self._lu = spla.splu(self.Bbus[idx][:, idx].tocsc())
            self.Bf_keep = self.Bf[:, idx].tocsr()
        else:
            self._Bk = self.Bbus[np.ix_(self.keep, self.keep)]
            self.Bf_keep = self.Bf[:, self.keep]

    def solve(self, rhs_keep: NDArray) -> NDArray:
        return self._lu.solve(rhs_keep) if self.sparse else np.linalg.solve(self._Bk, rhs_keep)

    def transfer_column(self, i: int, j: int) -> NDArray:
        """H (e_i - e_j): the flow on every branch of a unit transfer from bus i to bus j."""
        e = np.zeros(self.n); e[i] += 1.0; e[j] -= 1.0
        return self.Bf_keep @ self.solve(e[self.keep])


def _use_sparse(net: Network, sparse: bool | None) -> bool:
    return (net.n_bus > SPARSE_ABOVE) if sparse is None else bool(sparse)


def _reference_bus(net: Network) -> int:
    ref = np.flatnonzero(net.bus_type == 3)
    if ref.size != 1:
        raise ValueError(f"the network must have exactly one reference bus (type 3), it has {ref.size}; pass `slack`")
    return int(ref[0])


def dc_power_flow(
    net: Network, p: ArrayLike, slack: int | None = None, theta_ref: float = 0.0, sparse: bool | None = None
) -> tuple[NDArray, NDArray]:
    """Angles theta (rad) and from-end branch flows f (per-unit) of the DC power flow.

    Solves L_k theta = (p - Pbus_shift) with the slack bus angle fixed to `theta_ref`
    (manual eqs. 3.27, 3.32 without the generator/demand split, which is folded into
    `p`), then f = Bf theta + Pf_shift (eq. 3.29). `p` is the net injection per bus in
    per-unit; any imbalance is absorbed by the slack bus, as in MATPOWER's rundcpf. MATPOWER keeps
    the reference bus at the angle of the case data (case118: 30 deg); here its angle is
    `theta_ref`, zero unless passed, so the angles differ from rundcpf's by a constant.
    Flows do not depend on `theta_ref`; angles shift by it.
    """
    k = _reference_bus(net) if slack is None else int(slack)
    red = _ReducedLaplacian(net, k, _use_sparse(net, sparse))
    n = net.n_bus
    theta = np.full(n, float(theta_ref))
    col_k = red.Bbus[:, k].toarray().ravel() if red.sparse else red.Bbus[:, k]
    rhs = np.asarray(p, dtype=float) - red.Pbus_shift - col_k * theta_ref
    theta[red.keep] = red.solve(rhs[red.keep])
    return theta, red.Bf @ theta + red.Pf_shift


def self_sensitivities(net: Network, sparse: bool | None = None) -> NDArray[np.float64]:
    """h_kk = b_k R_k for every branch, the diagonal of eq. (4.38), by one solve per branch
    with the factored Laplacian; equal to the diagonal of `branch_sensitivities` and
    usable where the full matrix would not fit (16,049 branches of PEGASE)."""
    red = _ReducedLaplacian(net, _reference_bus(net), _use_sparse(net, sparse))
    h = np.zeros(net.n_branch)
    for k in range(net.n_branch):
        if net.status[k] == 0:
            continue
        h[k] = red.transfer_column(int(net.from_bus[k]), int(net.to_bus[k]))[k]
    return h


@dataclass
class ScreenResult:
    worst_loading: NDArray[np.float64]   # per outage k: max over rated branches of |post-outage flow| / rating; nan for islanding branches
    worst_branch: NDArray[np.int64]      # the branch attaining it (-1 for islanding outages)
    overloads: NDArray[np.int64]         # number of rated branches above their rating after the outage
    new_overloads: NDArray[np.int64]     # of those, the ones within their rating before the outage
    worst_loading_within: NDArray[np.float64]  # max loading after the outage over the rated branches within their rating before it
    island: NDArray[np.bool_]            # outages that disconnect the network
    h: NDArray[np.float64]               # the self-sensitivities h_kk


def contingency_screen(net: Network, f0: ArrayLike, ratings: ArrayLike | None = None,
                       sparse: bool | None = None) -> ScreenResult:
    """The N-1 screen: for every single branch outage the post-outage flows by eq. (4.39),
    f0 + l_{.k} f0_k with l_{.k} = h_{.k} / (1 - h_kk), compared with the ratings. The
    column h_{.k} = H a_k is one solve with the factored Laplacian, so the full LODF matrix
    is never formed. Branches without a rating (rating <= 0) are not screened; the loading
    of an islanding outage is nan (its factors are undefined, manual Sec. 4.5). Ratings and
    flows in per unit.
    """
    f0 = np.asarray(f0, dtype=float)
    ratings = net.rate_a if ratings is None else np.asarray(ratings, dtype=float)
    rated = ratings > 0
    red = _ReducedLaplacian(net, _reference_bus(net), _use_sparse(net, sparse))
    m = net.n_branch
    worst = np.full(m, np.nan); wb = np.full(m, -1, dtype=np.int64); worst_within = np.full(m, np.nan)
    over = np.zeros(m, dtype=np.int64); new = np.zeros(m, dtype=np.int64); island = np.zeros(m, dtype=bool); h = np.zeros(m)
    within_before = np.abs(f0[rated]) / ratings[rated] <= 1.0
    for k in range(m):
        if net.status[k] == 0:
            continue
        col = red.transfer_column(int(net.from_bus[k]), int(net.to_bus[k]))
        h[k] = col[k]
        if abs(1.0 - h[k]) < ISLAND_TOL:
            island[k] = True
            continue
        F = f0 + col / (1.0 - h[k]) * f0[k]
        F[k] = 0.0
        loading = np.abs(F[rated]) / ratings[rated]
        if loading.size:
            j = int(np.argmax(loading))
            worst[k] = loading[j]
            wb[k] = int(np.flatnonzero(rated)[j])
            over[k] = int(np.sum(loading > 1.0))
            new[k] = int(np.sum((loading > 1.0) & within_before))
            if within_before.any():
                worst_within[k] = float(loading[within_before].max())
    return ScreenResult(worst_loading=worst, worst_branch=wb, overloads=over, new_overloads=new,
                        worst_loading_within=worst_within, island=island, h=h)


def ptdf(net: Network, slack: int | ArrayLike | None = None) -> NDArray[np.float64]:
    """PTDF matrix H (branches x buses), manual eqs. (4.36)-(4.37).

    slack : None  -> the network's reference bus (type 3), MATPOWER's default;
            int   -> that bus as single slack, eq. (4.36): H_k = Bf[:, -k] Bbus[-k, -k]^{-1}
                     with a zero column at k;
            array -> weights w (nonnegative, summing to 1) of a distributed slack,
                     eq. (4.37): H_w = H_k (I - w 1^T).
    Rows of out-of-service branches are zero, and so are the columns of buses typed isolated
    (4), which are no unknowns of the DC power flow (`_dc_unknowns`).
    """
    Bbus, Bf, _, _ = dc_model(net)
    n = net.n_bus
    if slack is None or np.isscalar(slack):
        k = _reference_bus(net) if slack is None else int(slack)
        w = None
    else:
        w = np.asarray(slack, dtype=float)
        if w.shape != (n,) or np.any(w < 0) or not np.isclose(w.sum(), 1.0):
            raise ValueError("slack weights must be a nonnegative vector of length n_bus summing to 1")
        k = _reference_bus(net)
    keep = _dc_unknowns(net, k)
    H = np.zeros((net.n_branch, n))
    H[:, keep] = np.linalg.solve(Bbus[np.ix_(keep, keep)].T, Bf[:, keep].T).T   # Bf_k Bbus_k^{-1}
    if w is not None:
        H = H @ (np.eye(n) - np.outer(w, np.ones(n)))
    return H


def branch_sensitivities(net: Network, H: NDArray | None = None) -> NDArray[np.float64]:
    """Hbr = H (Cf - Ct)^T, eq. (4.38): flow on branch l per unit transfer across branch k."""
    H = ptdf(net) if H is None else H
    Cft = np.zeros((net.n_branch, net.n_bus))
    Cft[np.arange(net.n_branch), net.from_bus] = 1.0
    Cft[np.arange(net.n_branch), net.to_bus] -= 1.0
    return H @ Cft.T


def islanding_branches(net: Network, H: NDArray | None = None) -> NDArray[np.bool_]:
    """Mask of branches whose outage disconnects the network: h_kk = 1 (bridges).

    For a connected network h_kk = b_k R_k = 1 exactly when branch k is the only path
    between its endpoints. Out-of-service branches are not flagged.
    """
    h = np.diag(branch_sensitivities(net, H))
    return (np.abs(1.0 - h) < ISLAND_TOL) & (net.status != 0)


def lodf(net: Network, H: NDArray | None = None) -> NDArray[np.float64]:
    """LODF matrix (branches x branches), eq. (4.39) / Guo et al. 2009 eq. (3).

    l_lk = h_lk / (1 - h_kk) for l != k, l_kk = -1. Columns of islanding branches are
    NaN except for the -1 on the diagonal. The column of a branch out of service is zero but for
    the -1: it carries no flow, so its outage changes none.
    """
    Hbr = branch_sensitivities(net, H)
    h = np.diag(Hbr)
    den = 1.0 - h
    island = np.abs(den) < ISLAND_TOL
    with np.errstate(divide="ignore", invalid="ignore"):
        L = Hbr / den[None, :]
    L[:, island] = np.nan
    L[:, np.asarray(net.status) == 0] = 0.0
    np.fill_diagonal(L, -1.0)
    return L


def lodf_column(net: Network, k: int, sparse: bool | None = None) -> NDArray[np.float64]:
    """Column k of the LODF matrix, eq. (4.39), from one solve with the factored reduced
    Laplacian: the outage factors of every branch when branch k trips, for grids whose full
    matrix does not fit. With h = H (e_f - e_t) the flows of a unit transfer across branch k,
    l = h / (1 - h_k) and l_k = -1; the column of an islanding branch (h_k = 1) is nan but
    for the -1, as in `lodf`, and that of a branch out of service zero but for the -1. The
    factors do not depend on the slack."""
    if net.status[k] == 0:
        col = np.zeros(net.n_branch); col[k] = -1.0
        return col
    red = _ReducedLaplacian(net, _reference_bus(net), _use_sparse(net, sparse))
    h = red.transfer_column(int(net.from_bus[k]), int(net.to_bus[k]))
    den = 1.0 - h[k]
    col = np.full(net.n_branch, np.nan) if abs(den) < ISLAND_TOL else h / den
    col[k] = -1.0
    return col


def post_outage_flows(f0: ArrayLike, L: NDArray) -> NDArray[np.float64]:
    """Flows after each single-branch outage: column k is f0 + L[:, k] f0_k (eq. 4.39).

    Entry (k, k) is zero (the branch is out); columns of islanding branches are NaN.
    """
    f0 = np.asarray(f0, dtype=float)
    F = f0[:, None] + L * f0[None, :]
    np.fill_diagonal(F, 0.0)
    return F


@dataclass
class TransferLimitN1:
    limit: float                 # the largest transfer that no single non-islanding outage brings any rated branch beyond its rating
    outage: int                  # the lost branch of that minimum
    limiting_branch: int         # the branch that reaches its rating then
    limit_intact: float          # the same with all branches in service
    limiting_branch_intact: int  # that branch
    lower: float = -np.inf       # the largest lower end of the admissible transfers over the losses (the limit is the upper end)
    lower_intact: float = -np.inf  # the lower end with all branches in service


def _transfer_limiter(unit: NDArray, base: NDArray, ratings: NDArray) -> tuple[float, int, float]:
    """The transfers that keep every branch inside its rating form an interval; this returns its
    upper end, the transfer at which the first branch reaches its rating, that branch (its
    position in the arrays) and the lower end. With `unit` the flows per unit of the transfer,
    `base` those of the base case and `ratings` > 0, a branch admits the transfers between
    (-R - base) / unit and (R - base) / unit (in this order for unit > 0, reversed for unit < 0),
    and the upper end is the smallest of the upper limiters (Wood & Wollenberg 2014, Sec. 11.10,
    pp. 547-548: T_M = (Limit_M - MW_M) / PTDF_M). Without a base case this is R / |unit|, and the
    lower end is its negative. A negative upper end says that the base case itself exceeds a
    rating in the direction of the transfer, a positive lower end that it exceeds one against it,
    and a lower end above the upper one that no transfer is admissible.

    A branch that the transfer does not reach has unit = 0 only in exact arithmetic; from the
    factored Laplacian it comes out as 0 or as rounding of either sign. A flow below 1e-12 of the
    largest is therefore taken as zero. Such a branch admits every transfer when its base flow is
    inside its rating and none when it is outside: the upper end is then minus infinity and the
    lower end plus infinity, with that branch as the limiting one. Returns (inf, -1, -inf) when no
    branch carries any of the transfer and none is outside its rating."""
    if unit.size == 0:
        return np.inf, -1, -np.inf
    reached = np.abs(unit) > 1e-12 * np.abs(unit).max()
    outside = ~reached & (np.abs(base) > ratings)
    if outside.any():
        return -np.inf, int(np.argmax(outside)), np.inf
    if not reached.any():
        return np.inf, -1, -np.inf
    u = np.where(reached, unit, 1.0)
    first, second = (ratings - base) / u, (-ratings - base) / u
    upper = np.where(reached, np.maximum(first, second), np.inf)
    lower = np.where(reached, np.minimum(first, second), -np.inf)
    e = int(np.argmin(upper))
    return float(upper[e]), e, float(lower.max())


def transfer_limit_n1(net: Network, injections: ArrayLike, ratings: ArrayLike | None = None,
                      sparse: bool | None = None, base_flows: ArrayLike | None = None) -> TransferLimitN1:
    """The transfer of the pattern `injections` (sums to zero) that the ratings admit under the
    N-1 criterion over the whole network: every branch in service whose loss does not island the
    network is lost in turn, and every rated branch is checked. With f the flows of a unit
    transfer and h = H (e_f - e_t) those of a unit transfer across the lost branch k, the flows
    after the loss are f + h f_k / (1 - h_k) (eq. 4.39), one solve of the factored reduced
    Laplacian per branch; the transfer t reaches a rating where max_e |t f_e| / R_e = 1. A branch
    whose loss islands the network (h_k = 1) is skipped, as the outage factors are not defined
    there. Unlike `cut_transfer_limits` the losses and the ratings are not restricted to a cut.
    As there, f is the response to the pattern alone, without the flows that phase shifters
    drive (Pf_shift of eq. 3.29), and `base_flows` are the flows of a base case on every branch
    (from `dc_power_flow` of its injections, the shifter flows included), above which the
    transfer is counted: a branch then reaches its rating at (R - base) / f or (-R - base) / f
    by the sign of f (Wood & Wollenberg 2014, Sec. 11.10, `_transfer_limiter`), after a loss
    with the base flows after it, base + h base_k / (1 - h_k). Without `base_flows` the limits
    are those of the pattern on an otherwise empty grid. The limits are the upper ends of the
    admissible transfers; `lower_intact` and `lower` are the lower ends, intact and the largest
    over the losses. A lower end above zero says that the base case exceeds a rating against the
    transfer, one above the limit that no transfer is admissible, and a limit of minus infinity
    that a branch the transfer does not reach is outside its rating. Ratings in per unit."""
    ratings = net.rate_a if ratings is None else np.asarray(ratings, dtype=float)
    rated = ratings > 0
    red = _ReducedLaplacian(net, _reference_bus(net), _use_sparse(net, sparse))
    inj = np.asarray(injections, dtype=float)
    f = np.asarray(red.Bf_keep @ red.solve(inj[red.keep])).ravel()
    base = np.zeros(net.n_branch) if base_flows is None else np.asarray(base_flows, dtype=float)
    which = np.flatnonzero(rated)

    def first(flows, base_now):
        t, e, low = _transfer_limiter(flows[which], base_now[which], ratings[which])
        return t, (int(which[e]) if e >= 0 else int(np.argmax(rated))), low

    t0, e0, low0 = first(f, base)
    best, best_k, best_e, low_best = np.inf, -1, -1, -np.inf
    for k in np.flatnonzero(net.status):
        h = red.transfer_column(int(net.from_bus[k]), int(net.to_bus[k]))
        den = 1.0 - h[k]
        if abs(den) < ISLAND_TOL:
            continue
        post = f + h * (f[k] / den)
        post[k] = 0.0
        base_post = base + h * (base[k] / den)
        base_post[k] = 0.0
        t, e, low = first(post, base_post)
        low_best = max(low_best, low)
        if t < best:
            best, best_k, best_e = t, int(k), e
    return TransferLimitN1(limit=float(best), outage=best_k, limiting_branch=best_e,
                           limit_intact=float(t0), limiting_branch_intact=e0,
                           lower=float(low_best), lower_intact=float(low0))


@dataclass
class CutTransferLimits:
    shares: NDArray[np.float64]            # flow on each cut branch per unit of the transfer, along the branch's orientation
    limit_intact: float                    # the transfer at which the first cut branch reaches its rating
    limiting_branch_intact: int            # that branch
    limit_single_loss: float               # the transfer at which, after the loss of one cut branch, another reaches its rating, minimized over the lost branch
    worst_outage: int                      # the lost cut branch of that minimum
    limiting_branch_single_loss: int       # the branch that reaches its rating then
    shares_after_worst_outage: NDArray[np.float64]  # flow on the remaining cut branches per unit of the transfer after that loss
    lower_intact: float = -np.inf          # the lower end of the admissible transfers, intact (the limit is the upper end)
    lower_single_loss: float = -np.inf     # the largest lower end over the losses of one cut branch


def cut_transfer_limits(net: Network, cut, injections: ArrayLike, ratings: ArrayLike | None = None,
                        sparse: bool | None = None, base_flows: ArrayLike | None = None) -> CutTransferLimits:
    """The transfer across a cut that its ratings admit, intact and under the N-1 criterion
    restricted to the cut. `injections` is the pattern of a unit transfer between the two
    sides (sums to zero, one unit crosses the cut), `cut` the branches whose removal
    separates the sides. The flows of the pattern on the cut branches are the shares, the
    response to the pattern alone, without the flows that phase shifters drive without any
    injection (Pf_shift of eq. 3.29). The intact cut reaches a rating at t with
    max_k |t share_k| / R_k = 1. After the loss of cut branch k the others carry
    share_e + l_ek share_k by the outage factors (eq. 4.39), and the single-loss limit is the
    smallest t over k at which one of them reaches its rating. `base_flows` are the flows of a
    base case on every branch (from `dc_power_flow` of its injections, the shifter flows
    included), above which the transfer is counted: cut branch k then reaches its rating at
    (R_k - base_k) / share_k or (-R_k - base_k) / share_k by the sign of its share (Wood &
    Wollenberg 2014, Sec. 11.10, `_transfer_limiter`), after a loss with the base flows after
    it, base_e + l_ek base_k. Without `base_flows` the limits are those of the pattern on an
    otherwise empty grid, as in `transfer_limit_n1`. The limits are the upper ends of the
    admissible transfers and `lower_intact`, `lower_single_loss` the lower ends, read as in
    `transfer_limit_n1`. Only the cut branches are checked, not the rest of the grid. Ratings in
    per unit."""
    cut = [int(k) for k in cut]
    if len(cut) < 2:
        raise ValueError("the N-1 criterion inside a cut needs at least two branches in the cut")
    ratings = net.rate_a if ratings is None else np.asarray(ratings, dtype=float)
    R = ratings[cut]
    if np.any(R <= 0):
        raise ValueError(f"cut branch(es) {[k for k, r in zip(cut, R) if r <= 0]} unrated (rating 0, MATPOWER's 'unlimited')")
    injections = np.asarray(injections, dtype=float)
    if abs(injections.sum()) > 1e-9 * max(1.0, np.abs(injections).sum()):
        raise ValueError(f"the injections must sum to zero to be a transfer, not {injections.sum():.3g}")
    red = _ReducedLaplacian(net, _reference_bus(net), _use_sparse(net, sparse))
    shares = np.asarray(red.Bf_keep @ red.solve(injections[red.keep])).ravel()[cut]   # without Pf_shift: the pattern's own flows
    base = np.zeros(len(cut)) if base_flows is None else np.asarray(base_flows, dtype=float)[cut]
    t0, j, low0 = _transfer_limiter(shares, base, R)
    lim0 = cut[j] if j >= 0 else -1
    t1, worst, lim1, post_worst, low1 = np.inf, -1, -1, None, -np.inf
    for i, k in enumerate(cut):
        col = lodf_column(net, k, sparse=sparse)
        if not np.all(np.isfinite(np.delete(col, k))):
            raise ValueError(f"the loss of cut branch {k} islands the network, so it has no outage factors")
        rest = [m for m in range(len(cut)) if m != i]
        post = np.array([shares[m] + col[cut[m]] * shares[i] for m in rest])
        base_post = np.array([base[m] + col[cut[m]] * base[i] for m in rest])
        t, jj, low = _transfer_limiter(post, base_post, R[rest])
        low1 = max(low1, low)
        if t < t1:
            t1, worst, lim1, post_worst = t, k, cut[rest[jj]], post
    return CutTransferLimits(shares=shares, limit_intact=float(t0), limiting_branch_intact=lim0,
                             limit_single_loss=float(t1), worst_outage=worst, limiting_branch_single_loss=lim1,
                             shares_after_worst_outage=post_worst,
                             lower_intact=float(low0), lower_single_loss=float(low1))

