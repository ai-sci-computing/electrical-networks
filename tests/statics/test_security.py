"""Tests for gridnet.security: DC power flow, PTDF, LODF, islanding, N-1 flows.

References (MATPOWER User's Manual 8.0, Zimmerman & Murillo-Sanchez 2024, Sec. 4.5):
  PTDF for slack bus k, eq. (4.36); general slack distribution, eq. (4.37);
  branch-to-branch sensitivities H = Hw (Cf - Ct)^T, eq. (4.38); LODF, eq. (4.39).
  LODF via the pre-contingency PTDFs: Guo, Fu, Li & Shahidehpour, IEEE Trans. Power
  Systems 24(3) (2009), eq. (3).
  Effective resistance: Dorfler & Bullo, IEEE Trans. Circuits Syst. I 60(1) (2013), eq. (1.3).
Closed forms on a triangle and a ring; machine precision against pandapower's makePTDF,
makeLODF and its DC power flow (Thurner et al. 2018), which port MATPOWER's.
"""

from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from gridnet.admittance import dc_model
from gridnet.examples import lossless_network
from gridnet.graph import effective_resistance, laplacian
from gridnet.network import from_ppc, read_matpower_case, read_matpower_dict
from gridnet.security import (
    branch_sensitivities,
    dc_power_flow,
    islanding_branches,
    lodf,
    post_outage_flows,
    ptdf,
)

CASES = Path(__file__).resolve().parents[2] / "data" / "matpower"


# --- closed forms ------------------------------------------------------------------

def test_triangle_ptdf_is_the_parallel_path_split():
    # edges (0,1), (0,2), (1,2) with couplings b01, b02, b12. Inject at 0, withdraw at 1
    # (slack = 1): the direct edge carries b01 / (b01 + b02 b12 / (b02 + b12)); the rest
    # goes 0 -> 2 -> 1, on edge (0,2) forward and on edge (1,2) against its orientation.
    b01, b02, b12 = 2.0, 1.0, 3.0
    net = lossless_network(3, [(0, 1), (0, 2), (1, 2)], [b01, b02, b12])
    H = ptdf(net, slack=1)
    direct = b01 / (b01 + b02 * b12 / (b02 + b12))
    np.testing.assert_allclose(H[:, 0], [direct, 1 - direct, -(1 - direct)])
    np.testing.assert_allclose(H[:, 1], 0, atol=1e-15)                 # slack column is zero


def test_ring_endpoint_transfer_and_lodf():
    n = 6
    edges = [(i, i + 1) for i in range(n - 1)] + [(n - 1, 0)]         # consistent orientation
    net = lossless_network(n, edges, np.ones(n))
    H = ptdf(net)
    _, Bf, _, _ = dc_model(net)
    A_T = np.sign(Bf)                                                  # (Cf - Ct) for unit b
    Hbr = H @ A_T.T                                                    # eq. (4.38)
    np.testing.assert_allclose(np.diag(Hbr), (n - 1) / n)              # direct edge vs n-1 in series
    L = lodf(net)
    # removing edge k reroutes its flow backward through every other edge: -1
    expected = -np.ones((n, n))
    np.testing.assert_allclose(L, expected)
    # a branch oriented the other way round the ring has +1 against every other branch
    edges[2] = (3, 2)
    L = lodf(lossless_network(n, edges, np.ones(n)))
    expected[2, :] = expected[:, 2] = 1.0
    expected[2, 2] = -1.0
    np.testing.assert_allclose(L, expected)


def test_tree_every_branch_islands():
    net = lossless_network(5, [(0, 1), (1, 2), (1, 3), (3, 4)], [1, 2, 3, 4])
    assert islanding_branches(net).all()
    L = lodf(net)
    assert np.isnan(L[~np.eye(4, dtype=bool)]).all()
    np.testing.assert_array_equal(np.diag(L), -1)


@pytest.mark.data("matpower")
def test_branch_self_sensitivity_equals_b_times_effective_resistance():
    """h_kk = b_k R_k, and sum_k b_k R_k = n - c (trace of L^+ L; Foster's theorem)."""
    net = read_matpower_case(CASES / "case14.m")
    H = ptdf(net)
    _, Bf, _, _ = dc_model(net)
    b = net.status / (net.x * net.tap)
    Hbr = H @ np.sign(Bf).T
    R = effective_resistance(laplacian(net.n_bus, net.edges, b))
    R_edge = np.array([R[i, j] for i, j in net.edges])
    np.testing.assert_allclose(np.diag(Hbr), b * R_edge, atol=1e-12)
    assert np.isclose(np.sum(b * R_edge), net.n_bus - 1)


@pytest.mark.data("matpower")
def test_islanding_branches_are_exactly_the_bridges():
    net = read_matpower_case(CASES / "case14.m")
    G = nx.Graph(net.edges)
    bridges = {frozenset(e) for e in nx.bridges(G)}
    mask = islanding_branches(net)
    assert {frozenset(net.edges[l]) for l in np.flatnonzero(mask)} == bridges
    assert mask.sum() == 1                                             # branch 7-8 (bus 8 is a leaf)


@pytest.mark.data("matpower")
def test_ptdf_slack_distribution_eq_4_37_and_slack_independence():
    net = read_matpower_case(CASES / "case30.m")
    Hk = ptdf(net, slack=0)
    w = np.ones(net.n_bus) / net.n_bus
    Hw = ptdf(net, slack=w)
    np.testing.assert_allclose(Hw, Hk @ (np.eye(net.n_bus) - np.outer(w, np.ones(net.n_bus))), atol=1e-12)
    rng = np.random.default_rng(0)
    p = rng.normal(size=net.n_bus); p -= p.mean()                      # balanced injection
    np.testing.assert_allclose(Hk @ p, Hw @ p, atol=1e-12)
    np.testing.assert_allclose(ptdf(net, slack=7) @ p, Hw @ p, atol=1e-12)


# --- machine precision against pandapower -------------------------------------------

@pytest.mark.parametrize("case", ["case14", "case57", "case118"])
def test_ptdf_and_lodf_match_pandapower(case):
    pp = pytest.importorskip("pandapower")
    pn = pytest.importorskip("pandapower.networks")
    from pandapower.pypower.makeLODF import makeLODF
    from pandapower.pypower.makePTDF import makePTDF

    net_pp = getattr(pn, case)()
    pp.rundcpp(net_pp, numba=False)
    ppc = net_pp._ppc
    net = from_ppc(ppc)
    slack = int(np.flatnonzero(net.bus_type == 3)[0])
    H_ref = makePTDF(ppc["baseMVA"], ppc["bus"], ppc["branch"], slack=slack)
    H = ptdf(net, slack=slack)
    np.testing.assert_allclose(H, H_ref, rtol=1e-10, atol=1e-10)
    L_ref = makeLODF(ppc["branch"], H_ref)
    L = lodf(net, H)
    finite = np.isfinite(L_ref) & np.isfinite(L)
    np.testing.assert_allclose(L[finite], L_ref[finite], rtol=1e-9, atol=1e-9)
    # our NaN columns are exactly the islanding branches; pandapower has non-finite there
    assert set(np.flatnonzero(np.isnan(L).any(axis=0))) == set(np.flatnonzero(islanding_branches(net)))


@pytest.mark.parametrize("case", ["case14", "case118"])
def test_dc_power_flow_matches_pandapower(case):
    pp = pytest.importorskip("pandapower")
    pn = pytest.importorskip("pandapower.networks")
    from pandapower.pypower.idx_brch import PF
    from pandapower.pypower.idx_bus import VA
    from pandapower.pypower.idx_gen import GEN_BUS, PG

    net_pp = getattr(pn, case)()
    pp.rundcpp(net_pp, numba=False)
    ppc = net_pp._ppc
    net = from_ppc(ppc)
    # net injection per bus in per-unit: generation minus demand minus shunt conductance (eq. 3.32)
    p = -net.pd - net.gs
    for row in ppc["gen"]:
        p[int(row[GEN_BUS])] += row[PG] / ppc["baseMVA"]
    slack = int(np.flatnonzero(net.bus_type == 3)[0])
    theta, flows = dc_power_flow(net, p, theta_ref=np.deg2rad(ppc["bus"][slack, VA]))
    np.testing.assert_allclose(theta, np.deg2rad(ppc["bus"][:, VA]), atol=1e-10)
    np.testing.assert_allclose(flows, ppc["branch"][:, PF] / ppc["baseMVA"], atol=1e-10)


# --- published numbers: the six-bus system of Wood and Wollenberg ----------------------


@pytest.mark.data("matpower")
def test_factors_of_wood_and_wollenbergs_six_bus_system():
    """Wood, Wollenberg & Sheble, Power Generation, Operation, and Control, 3rd ed. (2014),
    Example 7A with Figures 7.4 and 7.5: on their six-bus system (MATPOWER's case6ww) the
    line outage distribution factor of line 1-2 for the outage of line 1-4 is 0.6353, that
    of line 3-5 for the outage of line 3-6 is 0.4747, and the transfer distribution factor
    of line 1-4 for a transfer from bus 1 to bus 3 is 0.2949. Their Appendix 7B.2 derives
    the outage factor by the transfer between the ends of the lost line that the line
    itself carries completely, LODF = PTDF_l / (1 - PTDF_k)."""
    net = read_matpower_case(CASES / "case6ww.m")
    ids = [int(b) for b in net.bus_id]
    edge = {(ids[i], ids[j]): k for k, (i, j) in enumerate(net.edges)}
    L, H = lodf(net), ptdf(net)
    assert L[edge[(1, 2)], edge[(1, 4)]] == pytest.approx(0.6353, abs=5e-5)
    assert L[edge[(3, 5)], edge[(3, 6)]] == pytest.approx(0.4747, abs=5e-5)
    assert H[edge[(1, 4)], ids.index(1)] - H[edge[(1, 4)], ids.index(3)] == pytest.approx(0.2949, abs=5e-5)


# --- N-1 -----------------------------------------------------------------------------

@pytest.mark.data("matpower")
def test_post_outage_flows_equal_a_fresh_dc_power_flow_without_the_branch():
    net = read_matpower_case(CASES / "case14.m")
    rng = np.random.default_rng(3)
    p = rng.normal(size=net.n_bus); p -= p.mean()
    _, f0 = dc_power_flow(net, p)
    F = post_outage_flows(f0, lodf(net))
    for k in np.flatnonzero(~islanding_branches(net)):
        cut = read_matpower_case(CASES / "case14.m")
        cut.status[k] = 0
        _, fk = dc_power_flow(cut, p)
        np.testing.assert_allclose(F[:, k], fk, atol=1e-10)
        assert np.isclose(F[k, k], 0)
    assert np.isnan(F[:, islanding_branches(net)][~np.eye(20, dtype=bool)[:, islanding_branches(net)]]).all()


# --- sparse path and the N-1 screen ----------------------------------------------------


def _case(case):
    from gridnet.network import from_ppc, read_matpower_dict

    ppc = {k: (np.array(v, dtype=float) if k != "baseMVA" else v)
           for k, v in read_matpower_dict(CASES / f"{case}.m").items() if v is not None}
    return from_ppc(ppc)


@pytest.mark.data("matpower")
@pytest.mark.parametrize("sparse", [False, True])
def test_one_lodf_column_by_one_solve_equals_the_matrix(sparse):
    """Column k of eq. (4.39) from one solve with the factored Laplacian, as for grids whose
    full matrix does not fit; the bridge of case14 (branch 7-8) islands bus 8, its column is
    nan but for the -1 of the branch itself."""
    from gridnet.security import lodf_column
    net = read_matpower_case(CASES / "case14.m")
    L = lodf(net)
    for k in range(net.n_branch):
        np.testing.assert_allclose(lodf_column(net, k, sparse=sparse), L[:, k], atol=1e-10, equal_nan=True)
    bridge = int(np.flatnonzero(islanding_branches(net))[0])
    col = lodf_column(net, bridge, sparse=sparse)
    assert col[bridge] == -1.0 and np.all(np.isnan(np.delete(col, bridge)))


@pytest.mark.data("matpower")
def test_sparse_dc_model_matches_dense():
    from gridnet.admittance import dc_model

    net = _case("case118")
    Bbus, Bf, Ps, Pfs = dc_model(net)
    Bbus_s, Bf_s, Ps_s, Pfs_s = dc_model(net, sparse=True)
    np.testing.assert_allclose(Bbus_s.toarray(), Bbus, atol=1e-12)
    np.testing.assert_allclose(Bf_s.toarray(), Bf, atol=1e-12)
    np.testing.assert_allclose(Ps_s, Ps); np.testing.assert_allclose(Pfs_s, Pfs)


@pytest.mark.data("matpower")
def test_self_sensitivities_sparse_match_dense():
    from gridnet.security import branch_sensitivities, self_sensitivities

    net = _case("case118")
    h_dense = np.diag(branch_sensitivities(net))
    np.testing.assert_allclose(self_sensitivities(net, sparse=True), h_dense, atol=1e-10)
    np.testing.assert_allclose(self_sensitivities(net, sparse=False), h_dense, atol=1e-12)


@pytest.mark.data("matpower")
def test_contingency_screen_matches_the_outage_matrix():
    """The screen computes every outage by one solve; on a small case it must equal the
    post-outage flows from the full LODF matrix, with synthetic ratings."""
    from gridnet.security import contingency_screen, dc_power_flow

    net = _case("case14")
    p = net.pg - net.pd
    _, f0 = dc_power_flow(net, p)
    ratings = 1.2 * np.abs(f0) + 0.1
    ratings[:3] = 0.5 * np.abs(f0[:3]) + 1e-3                 # three branches overloaded already at the base case
    F = post_outage_flows(f0, lodf(net))
    loading = np.abs(F) / ratings[:, None]
    scr = contingency_screen(net, f0, ratings, sparse=False)
    island = islanding_branches(net)
    assert np.array_equal(scr.island, island)
    for k in range(net.n_branch):
        if island[k]:
            assert np.isnan(scr.worst_loading[k])
        else:
            assert np.isclose(scr.worst_loading[k], np.nanmax(loading[:, k]), atol=1e-10)
            assert scr.worst_branch[k] == int(np.nanargmax(loading[:, k]))
            assert scr.overloads[k] == int(np.sum(loading[:, k] > 1.0))
            within = np.abs(f0) / ratings <= 1.0
            assert scr.new_overloads[k] == int(np.sum((loading[:, k] > 1.0) & within))
            # the worst loading among the branches within their rating before the outage
            assert np.isclose(scr.worst_loading_within[k], np.nanmax(np.where(within, loading[:, k], np.nan)), atol=1e-10)
    scr_s = contingency_screen(net, f0, ratings, sparse=True)
    np.testing.assert_allclose(scr_s.worst_loading_within, scr.worst_loading_within, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(scr_s.worst_loading, scr.worst_loading, atol=1e-10, equal_nan=True)


@pytest.mark.data("matpower")
def test_contingency_screen_on_the_polish_grid_equals_a_fresh_flow():
    """One outage of the fully rated Polish grid (2,383 buses): the screen's post-outage
    loadings equal a DC power flow with the branch removed."""
    from gridnet.security import contingency_screen, dc_power_flow

    net = _case("case2383wp")
    p = net.pg - net.pd
    _, f0 = dc_power_flow(net, p, sparse=True)
    scr = contingency_screen(net, f0, net.rate_a)
    k = int(np.nanargmax(scr.worst_loading))
    status = net.status.copy(); status[k] = 0
    from dataclasses import replace
    _, fk = dc_power_flow(replace(net, status=status), p, sparse=True)
    loading = np.abs(fk) / net.rate_a
    loading[k] = 0.0
    assert np.isclose(scr.worst_loading[k], loading.max(), atol=1e-8)
    assert scr.worst_branch[k] == int(np.argmax(loading))


# --- the transfer a cut admits before and after a single loss within it -------------------

def test_cut_transfer_limits_on_two_parallel_paths():
    # Two sides, buses {0, 1} and {2, 3}, joined by the cut branches (1, 2) with coupling b1
    # and (0, 3) with coupling b2; inside each side one branch of coupling c. A unit transfer
    # from side one to side two crosses the cut, and the shares of the two cut branches are
    # those of two parallel paths, b_k' / (b_1' + b_2') with the effective couplings of the
    # paths. With the sides internally rigid (c large) they are b1 / (b1 + b2) and
    # b2 / (b1 + b2). The intact cut reaches a rating at t0 = min_k R_k / share_k, and after
    # the loss of one cut branch the other carries the whole transfer, so t1 = min_k R_k.
    from gridnet.security import cut_transfer_limits
    b1, b2, c = 2.0, 1.0, 1e6
    net = lossless_network(4, [(0, 1), (2, 3), (1, 2), (0, 3)], [c, c, b1, b2])
    cut = [2, 3]
    ratings = np.array([0.0, 0.0, 1.5, 1.0])
    injections = np.array([0.5, 0.5, -0.5, -0.5])
    res = cut_transfer_limits(net, cut, injections, ratings)
    shares = np.array([b1, b2]) / (b1 + b2)
    np.testing.assert_allclose(res.shares, shares, rtol=1e-5)
    np.testing.assert_allclose(res.limit_intact, min(1.5 / shares[0], 1.0 / shares[1]), rtol=1e-5)
    assert res.limiting_branch_intact == 2                      # 1.5 / (2/3) = 2.25 < 1.0 / (1/3) = 3
    np.testing.assert_allclose(res.limit_single_loss, 1.0, rtol=1e-5)
    assert res.worst_outage == 2 and res.limiting_branch_single_loss == 3
    np.testing.assert_allclose(res.shares_after_worst_outage, [1.0], atol=1e-6)


def test_the_transfer_limits_leave_the_flows_of_a_phase_shifter_out():
    # Both limits are those of the pattern alone: the shares are the flows a unit transfer adds,
    # and the limit is the transfer at which these flows alone reach a rating. A phase shifter
    # drives a flow without any injection (MATPOWER manual eq. 3.29, the term Pf_shift); like
    # the flows of a dispatch it is not part of the pattern's response. The two parallel paths
    # of the test above with a shift of 10 degrees on cut branch 2: shares, intact limit and
    # single-loss limit as without the shift, b1 / (b1 + b2) = 2/3 and 1/3 for rigid sides, and
    # `transfer_limit_n1` with the cut's ratings gives the same two limits.
    from gridnet.security import cut_transfer_limits, transfer_limit_n1
    net = lossless_network(4, [(0, 1), (2, 3), (1, 2), (0, 3)], [1e6, 1e6, 2.0, 1.0])
    shifted = replace(net, shift=np.array([0.0, 0.0, 10.0, 0.0]))
    ratings = np.array([0.0, 0.0, 1.5, 1.0])
    injections = np.array([0.5, 0.5, -0.5, -0.5])
    plain, res = cut_transfer_limits(net, [2, 3], injections, ratings), cut_transfer_limits(shifted, [2, 3], injections, ratings)
    np.testing.assert_allclose(res.shares, [2 / 3, 1 / 3], rtol=1e-5)
    np.testing.assert_allclose(res.shares, plain.shares, rtol=1e-12)
    np.testing.assert_allclose([res.limit_intact, res.limit_single_loss], [2.25, 1.0], rtol=1e-5)
    whole = transfer_limit_n1(shifted, injections, ratings)
    np.testing.assert_allclose([whole.limit_intact, whole.limit], [res.limit_intact, res.limit_single_loss], rtol=1e-9)


def test_the_transfer_limits_above_a_base_case_count_the_margin_left_by_its_flows():
    # Wood & Wollenberg 2014, Sec. 11.10 (pp. 547-548): with MW_M the present flow of line M and
    # PTDF_M its flow per unit of the transfer, the transfer limiter of the line is
    # (Limit_M - MW_M) / PTDF_M for PTDF_M > 0 and (-Limit_M - MW_M) / PTDF_M for PTDF_M < 0, the
    # same for every contingency with the flows after the outage, and the limit is the smallest.
    # The base case here is the flow a phase shifter drives without any injection: the two
    # parallel paths with internal couplings c = 10, a shift of phi = 10 degrees on cut branch 2.
    # Around the one loop the series reactance is 1/10 + 1/10 + 1/2 + 1/1 = 1.7, so the shifter
    # circulates phi / 1.7 = 0.1027 against the orientation of branch 2 and along that of branch
    # 3. The shares are those without the base case, which the tests above pin. The limits follow
    # by hand: branch 2 reaches its rating 1.5 at (1.5 + 0.1027) / share_2 = 2.477 and branch 3
    # its rating 1 at (1 - 0.1027) / share_3 = 2.542, against 2.318 without the base case. After the loss
    # of either cut branch the loop is open and the shifter drives nothing, so the single-loss
    # limit is the 1.0 of the case without a shifter. `transfer_limit_n1` gives the same two limits.
    from gridnet.security import cut_transfer_limits, transfer_limit_n1
    net = replace(lossless_network(4, [(0, 1), (2, 3), (1, 2), (0, 3)], [10.0, 10.0, 2.0, 1.0]), shift=np.array([0.0, 0.0, 10.0, 0.0]))
    ratings = np.array([0.0, 0.0, 1.5, 1.0])
    injections = np.array([0.5, 0.5, -0.5, -0.5])
    _, base = dc_power_flow(net, np.zeros(4))
    circ = np.deg2rad(10.0) / 1.7
    np.testing.assert_allclose(base, [-circ, -circ, -circ, circ], rtol=1e-12)
    plain = cut_transfer_limits(net, [2, 3], injections, ratings)
    res = cut_transfer_limits(net, [2, 3], injections, ratings, base_flows=base)
    np.testing.assert_allclose(res.shares, plain.shares, rtol=1e-12)
    by_hand = min((1.5 + circ) / plain.shares[0], (1.0 - circ) / plain.shares[1])
    assert res.limit_intact == pytest.approx(by_hand, rel=1e-12) and res.limiting_branch_intact == 2
    assert res.limit_intact == pytest.approx(2.4769, abs=1e-4) and plain.limit_intact == pytest.approx(2.3182, abs=1e-4)
    assert res.limit_single_loss == pytest.approx(1.0, rel=1e-9) and res.worst_outage == 2
    whole = transfer_limit_n1(net, injections, ratings, base_flows=base)
    np.testing.assert_allclose([whole.limit_intact, whole.limit], [res.limit_intact, res.limit_single_loss], rtol=1e-9)
    # a base flow against the transfer on the limiting branch raises the limit, one along it lowers it
    one = np.zeros(4); one[2] = 0.3
    assert cut_transfer_limits(net, [2, 3], injections, ratings, base_flows=one).limit_intact == pytest.approx(min(1.2 / plain.shares[0], 1.0 / plain.shares[1]), rel=1e-12)


def test_transfer_limit_under_every_single_loss_finds_a_limit_outside_the_cut():
    # Bus 0 on one side feeds buses 1 and 2 on the other over the cut branches (0, 1) and
    # (0, 2); inside the far side the branch (1, 2) of rating 0.3. A unit transfer, put in at 0
    # and taken out half at 1 and half at 2, splits evenly and leaves (1, 2) without flow. After
    # the loss of (0, 1) the whole transfer runs over (0, 2) and half of it on over (1, 2), so
    # (1, 2) reaches its rating at t = 0.3 / 0.5 = 0.6, while the cut branches alone would admit
    # 10. The loss of (1, 2) changes nothing (0.5 on each cut branch, t = 20).
    from gridnet.security import cut_transfer_limits, transfer_limit_n1
    net = lossless_network(3, [(0, 1), (0, 2), (1, 2)], [1.0, 1.0, 1.0])
    ratings = np.array([10.0, 10.0, 0.3])
    injections = np.array([1.0, -0.5, -0.5])
    assert np.isclose(cut_transfer_limits(net, [0, 1], injections, ratings).limit_single_loss, 10.0)
    res = transfer_limit_n1(net, injections, ratings)
    np.testing.assert_allclose(res.limit, 0.6, rtol=1e-9)
    assert res.outage in (0, 1) and res.limiting_branch == 2
    np.testing.assert_allclose(res.limit_intact, 20.0, rtol=1e-9)


def test_transfer_limit_n1_against_removing_each_branch():
    # The limit by the outage factors (eq. 4.39) equals the one from a power flow on the network
    # with each branch removed in turn, on case30 with ratings of 1.3 times the flow of the
    # transfer plus 0.05 per unit; bridges are skipped, since their loss islands the network.
    from dataclasses import replace

    from gridnet.security import transfer_limit_n1
    net = read_matpower_case(CASES / "case30.m")
    rng = np.random.default_rng(3)
    inj = rng.normal(size=net.n_bus); inj -= inj.mean()
    _, f = dc_power_flow(net, inj)
    ratings = 1.3 * np.abs(f) + 0.05
    res = transfer_limit_n1(net, inj, ratings)
    bridge = islanding_branches(net)
    best, best_k, best_e = np.inf, -1, -1
    for k in np.flatnonzero(~bridge):
        st = net.status.copy(); st[k] = 0
        _, fk = dc_power_flow(replace(net, status=st), inj)
        fk[k] = 0.0
        t = np.where(np.abs(fk) > 1e-12, ratings / np.maximum(np.abs(fk), 1e-300), np.inf)
        if t.min() < best:
            best, best_k, best_e = t.min(), k, int(np.argmin(t))
    np.testing.assert_allclose(res.limit, best, rtol=1e-8)
    assert (res.outage, res.limiting_branch) == (best_k, best_e)


@pytest.mark.parametrize("sparse", [False, True])
def test_lodf_column_of_a_branch_out_of_service_is_zero(sparse):
    """A branch out of service carries no flow, so its outage changes nothing: its LODF column is
    zero but for the -1 on the diagonal. Before, the column held the flows of a transfer between
    its two ends (found on 2026-10-22, harmless in `post_outage_flows`, which
    multiplies it by the zero flow, but wrong in the matrix returned)."""
    from dataclasses import replace

    from gridnet.security import lodf_column

    net = lossless_network(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], [1.0, 2.0, 1.0, 3.0, 1.5])
    net = replace(net, status=np.array([1, 1, 1, 1, 0]))
    expected = np.zeros(5); expected[4] = -1.0
    np.testing.assert_allclose(lodf(net)[:, 4], expected, atol=1e-12)
    np.testing.assert_allclose(lodf_column(net, 4, sparse=sparse), expected, atol=1e-12)


@pytest.mark.data("matpower")
def test_guo_2009_multiple_outage_lodf_on_ieee14():
    """Guo, Fu, Li & Shahidehpour 2009, Sec. III (p. 1634): IEEE 14 without taps (the lossless DC model,
    b = 1/x), outages of the lines 1-5, 3-4 and 6-11 with the lines 2-5 and 6-13 monitored. Every printed
    number to its last digit: the base-case PTDF blocks over the outaged lines (PTDF^0_{O,O}, PTDF^0_{M,O},
    the flow on a line per unit transfer across an outaged one, eq. 4.38 of MATPOWER's manual), the
    multiple-outage LODF of their eq. (3), LODF_{M,O} = PTDF^0_{M,O} (E - PTDF^0_{O,O})^{-1}, and the flows
    before and after in MW. The post-outage flows are also checked against a DC power flow on the network
    with the three lines removed, which does not use eq. (3). With the case's taps kept, the 6-11 entries
    differ in the third digit (0.7381 for the printed 0.7407): their IEEE 14 has none."""
    from dataclasses import replace

    from gridnet.security import branch_sensitivities

    net = read_matpower_case(CASES / "case14.m").lossless()
    index = {(int(net.bus_id[f]), int(net.bus_id[t])): k for k, (f, t) in enumerate(zip(net.from_bus, net.to_bus))}
    O = [index[(1, 5)], index[(3, 4)], index[(6, 11)]]
    M = [index[(2, 5)], index[(6, 13)]]
    S = branch_sensitivities(net)
    np.testing.assert_allclose(S[np.ix_(O, O)], [[0.3894, 0.0790, -0.0092], [0.1031, 0.6193, 0.0078],
                                                 [-0.0103, 0.0067, 0.7407]], atol=5e-5)
    np.testing.assert_allclose(S[np.ix_(M, O)], [[0.2918, 0.1283, -0.0149], [-0.0053, 0.0034, 0.0817]], atol=5e-5)
    LODF = S[np.ix_(M, O)] @ np.linalg.inv(np.eye(3) - S[np.ix_(O, O)])
    np.testing.assert_allclose(LODF, [[0.5551, 0.4511, -0.0637], [-0.0120, 0.0121, 0.3159]], atol=5e-5)
    _, f = dc_power_flow(net, net.pg - net.pd)
    f = 100 * f                                                            # MW on the 100 MVA base
    np.testing.assert_allclose(f[M], [40.9040, 17.0337], atol=5e-5)
    np.testing.assert_allclose(f[O], [71.1194, -24.1498, 6.3048], atol=5e-5)
    after = f[M] + LODF @ f[O]
    np.testing.assert_allclose(after, [69.0880, 17.8806], atol=5e-5)
    keep = np.setdiff1d(np.arange(net.n_branch), O)
    out = replace(net, **{k: getattr(net, k)[keep] for k in ("from_bus", "to_bus", "r", "x", "b", "tap", "shift", "status", "rate_a")})
    _, f_out = dc_power_flow(out, out.pg - out.pd)
    np.testing.assert_allclose(100 * f_out[[np.flatnonzero(keep == k)[0] for k in M]], after, atol=1e-9)


@pytest.mark.data("matpower")
def test_strake_2019_table_1_rank_correlation_of_lodf_and_distance():
    """Strake, Kaiser, Basiri, Ronellenfitsch & Witthaut 2019 (NJP 21, 053009), Table I: the mean over every
    failing branch that is not a bridge of Kendall's tau between |LODF| and the distance to every other
    branch, for the geodesic edge distance (their Definition 1: the node distance between the nearest ends
    plus (w_rs + w_mn) / 2) and the rerouting distance (Definition 2, the shortest simple cycle through both),
    unweighted and weighted with w = 1/b. They state neither the tau variant nor the treatment of ties;
    here tau-b over every other branch, the LODFs of branches outside the failing branch's block being zero
    exactly (ties). That reproduces every column of case30 and case118 to within 0.04, ours weaker by 0.004
    to 0.04 throughout (a recorded deviation), and the order the paper reports: rerouting far above geodesic,
    unweighted above weighted. Their Lemma 4 words the computation with edge-independent paths, but its
    proof and Definition 2 need vertex-independent ones; the edge-disjoint variant stays at -0.66 and -0.73
    or weaker under every convention tried, so the printed numbers are those of simple cycles."""
    import scipy.sparse.csgraph as csg
    from scipy.sparse import coo_matrix
    from scipy.stats import kendalltau

    from gridnet.graph import rerouting_distances

    printed = {"case30": (-0.4027, -0.4015, -0.8528, -0.8440), "case118": (-0.6069, -0.5233, -0.8211, -0.7920)}
    for case, values in printed.items():
        net = read_matpower_case(CASES / f"{case}.m")
        assert np.all(net.status == 1)
        n, m, f, t = net.n_bus, net.n_branch, net.from_bus, net.to_bus
        D = np.abs(lodf(net)); D[D < 1e-10] = 0.0                       # outside the block: zero, exactly
        bridge = islanding_branches(net)
        w = net.x * np.where(net.tap == 0, 1.0, net.tap)                  # 1/b with MATPOWER's b = 1/(x tap)

        def geodesic(weights, f=f, t=t, n=n):
            A = coo_matrix((np.r_[weights, weights], (np.r_[f, t], np.r_[t, f])), shape=(n, n)).tocsr()
            d = csg.shortest_path(A, directed=False)
            near = np.minimum.reduce([d[np.ix_(f, f)], d[np.ix_(f, t)], d[np.ix_(t, f)], d[np.ix_(t, t)]])
            return near + (weights[:, None] + weights[None, :]) / 2

        edges = list(zip(f.tolist(), t.tolist()))
        distances = [geodesic(np.ones(m)), geodesic(w)]
        distances += [np.array([rerouting_distances(n, edges, k, weights=ws) if not bridge[k] else np.zeros(m)
                                for k in range(m)]) for ws in (None, w)]
        ours = []
        for E in distances:
            taus = []
            for k in np.flatnonzero(~bridge):
                others = np.arange(m) != k
                x = np.where(np.isinf(E[k, others]), 1e9, E[k, others])
                taus.append(kendalltau(x, D[others, k]).statistic)
            ours.append(np.mean(taus))
        np.testing.assert_allclose(ours, values, atol=0.045)
        assert np.all(np.asarray(ours) > np.asarray(values) - 1e-3)        # ours weaker throughout
        assert ours[2] < ours[0] - 0.2 and ours[3] < ours[1] - 0.2         # rerouting far above geodesic
        assert ours[2] <= ours[3] and ours[0] <= ours[1] + 0.002            # unweighted at least as strong


def test_cut_transfer_limits_refuses_a_cut_of_one_branch_and_an_islanding_loss():
    """The N-1 criterion inside a cut needs at least two branches, and a cut branch whose loss
    islands the network has no outage factors; both used to pass silently (a crash on the first,
    an infinite limit on the second, until 2026-10-24)."""
    from gridnet.security import cut_transfer_limits
    # a path 0-1-2: every branch is a bridge
    net = lossless_network(3, [(0, 1), (1, 2)], [1.0, 1.0])
    inj = np.array([1.0, 0.0, -1.0])
    with pytest.raises(ValueError, match="at least two"):
        cut_transfer_limits(net, [0], inj, np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="islands"):
        cut_transfer_limits(net, [0, 1], inj, np.array([1.0, 1.0]))


@pytest.mark.data("matpower")
def test_bridges_equal_networkx_bridges_on_the_polish_grid():
    """The bridge mask |1 - h_kk| < ISLAND_TOL against networkx on case2383wp, with its six phase shifters: a
    branch is a bridge when its edge is a bridge of the simple graph and no other in-service branch joins the
    same two buses (parallel branches are no bridges). The Foster sum of the h_kk is n - 1."""
    from gridnet.network import read_matpower_case
    net = read_matpower_case(CASES / "case2383wp.m")
    mask = islanding_branches(net)
    on = net.status != 0
    pairs = [tuple(sorted((int(i), int(j)))) for i, j in zip(net.from_bus, net.to_bus)]
    count = {}
    for k, pr in enumerate(pairs):
        if on[k]:
            count[pr] = count.get(pr, 0) + 1
    G = nx.Graph(); G.add_nodes_from(range(net.n_bus)); G.add_edges_from(pr for k, pr in enumerate(pairs) if on[k])
    simple_bridges = {tuple(sorted(e)) for e in nx.bridges(G)}
    expected = np.array([on[k] and pr in simple_bridges and count[pr] == 1 for k, pr in enumerate(pairs)])
    assert np.array_equal(mask, expected) and expected.sum() > 100
    h = np.diag(branch_sensitivities(net))
    np.testing.assert_allclose(h[on].sum(), net.n_bus - 1, rtol=1e-9)


@pytest.mark.data("matpower")
def test_the_dc_functions_leave_an_isolated_bus_out():
    """A bus typed isolated (4) has no branch in service (the reader switches them off, as
    MATPOWER's ext2int does) and is no unknown of the DC power flow: its row and column are left
    out of the reduced Laplacian, which would be singular with them. Case14 with bus 8 typed 4
    and given a load of 5 MW, which goes with the bus: the flows are those of PYPOWER's rundcpf,
    which drops the bus; the distribution factors are finite with a zero column at the bus and a
    zero row at its branch, and so are the outage factors between the branches that are no
    bridges. A network handed over with a branch still in service at an isolated bus is refused."""
    from pypower.api import ppoption, rundcpf
    from pypower.idx_brch import PF

    ppc = read_matpower_dict(CASES / "case14.m")
    ppc["bus"] = np.array(ppc["bus"], dtype=float); ppc["branch"] = np.array(ppc["branch"], dtype=float)
    ppc["bus"][7, 1] = 4
    ppc["bus"][7, 2] = 5.0
    link = int(np.flatnonzero((ppc["branch"][:, 0] == 7) & (ppc["branch"][:, 1] == 8))[0])
    net = from_ppc(ppc)
    ref = rundcpf({k: (np.array(v) if k != "baseMVA" else v) for k, v in ppc.items() if v is not None}, ppoption(VERBOSE=0, OUT_ALL=0))[0]
    assert ref["success"]
    theta, f = dc_power_flow(net, net.pg - net.pd - net.gs)
    live = np.arange(len(f)) != link
    np.testing.assert_allclose(f[live] * net.base_mva, ref["branch"][live, PF], atol=1e-8)
    assert f[link] == 0 and theta[7] == 0
    H = ptdf(net)
    assert np.all(H[:, 7] == 0) and np.all(H[link] == 0) and np.isfinite(H).all()
    loop = live & ~islanding_branches(net)
    assert np.isfinite(lodf(net)[np.ix_(loop, loop)]).all()
    with pytest.raises(ValueError, match="isolated"):
        ptdf(replace(net, status=np.ones_like(net.status)))


def test_cut_transfer_limits_refuses_an_unrated_cut_branch_and_an_unbalanced_pattern():
    """A rating of zero means unrated in MATPOWER, and its limit would be 0 with a division warning; injections
    that do not sum to zero are no transfer, as the docstring requires (code/02 first #15)."""
    from gridnet.security import cut_transfer_limits
    net = lossless_network(4, [(0, 1), (2, 3), (1, 2), (0, 3)], [10.0, 10.0, 2.0, 1.0])
    balanced = np.array([0.5, 0.5, -0.5, -0.5])
    with pytest.raises(ValueError, match="unrated"):
        cut_transfer_limits(net, [2, 3], balanced, np.array([0.0, 0.0, 1.5, 0.0]))
    with pytest.raises(ValueError, match="sum to zero"):
        cut_transfer_limits(net, [2, 3], np.array([0.5, 0.5, -0.5, -0.4]), np.array([0.0, 0.0, 1.5, 1.0]))


def test_dc_power_flow_matches_pypsa_lpf_on_a_mesh():
    """Meshed 5-bus 220 kV network with one 380 kV branch through a transformer, read by
    `gridnet.pypsa_io.from_pypsa`: the flows of `dc_power_flow` are those of PyPSA's linear power flow."""
    pypsa = pytest.importorskip("pypsa")
    from gridnet.pypsa_io import from_pypsa

    n = pypsa.Network()
    for i in range(5):
        n.add("Bus", f"b{i}", v_nom=220.0 if i < 4 else 380.0)
    for name, b0, b1, x in [("l01", 0, 1, 30.0), ("l12", 1, 2, 20.0), ("l23", 2, 3, 25.0), ("l30", 3, 0, 35.0), ("l02", 0, 2, 40.0)]:
        n.add("Line", name, bus0=f"b{b0}", bus1=f"b{b1}", x=x, r=0.0, s_nom=1000.0)
    n.add("Transformer", "t34", bus0="b3", bus1="b4", x=0.12, s_nom=800.0)
    n.add("Generator", "g0", bus="b0", p_set=300.0, control="Slack")
    n.add("Load", "d2", bus="b2", p_set=120.0)
    n.add("Load", "d4", bus="b4", p_set=180.0)
    n.lpf()
    net = from_pypsa(n)
    p = np.zeros(5); p[2] -= 1.2; p[4] -= 1.8; p[0] += 3.0
    _, flows = dc_power_flow(net, p, slack=0)
    ref = np.concatenate([n.lines_t.p0.iloc[0].values, n.transformers_t.p0.iloc[0].values]) / 100
    np.testing.assert_allclose(flows, ref, atol=1e-10)


@pytest.mark.data("matpower")
@pytest.mark.parametrize("case", ["case300", "case2383wp"])
def test_dc_power_flow_against_rundcpf(case):
    """MATPOWER's DC power flow (manual eqs. 3.27 to 3.32) through PYPOWER's rundcpf, shunt conductances counted as
    load at unit voltage and phase shifters included: `dc_power_flow` with the case's injections and its slack gives
    the same branch flows to 1e-8 MW."""
    from pypower.api import ppoption, rundcpf
    from pypower.idx_brch import PF

    ppc = read_matpower_dict(CASES / f"{case}.m")
    ref = rundcpf(ppc, ppoption(VERBOSE=0, OUT_ALL=0))[0]
    assert ref["success"]
    net = read_matpower_case(CASES / f"{case}.m")
    p = net.pg - net.pd - net.gs
    _, f = dc_power_flow(net, p)
    np.testing.assert_allclose(f * net.base_mva, ref["branch"][:, PF], atol=1e-8)


def test_an_overloaded_branch_that_the_transfer_does_not_reach_leaves_no_admissible_transfer():
    # Two triangles 0-1-2 and 2-3-4 joined at bus 2. The transfer runs from bus 0 to bus 1 inside the first, the
    # base case sends 0.9 from bus 3 to bus 4 inside the second, where branch 3-4 (rated 0.5) carries 0.6 of it.
    # The pattern's flow on that branch is zero in exact arithmetic and 0 or +-1e-17 in floating point, by the
    # rounding of the solve, so (R - base) / flow was skipped or about -1e15 by the sign of the rounding (audit of
    # 2026-11-29, L1). No transfer brings the branch inside its rating: the limit is minus infinity, with every
    # reactance of the first triangle, intact and after a loss, and the admissible range is empty.
    from gridnet.security import cut_transfer_limits, transfer_limit_n1
    for x12 in (1.0, 0.7, 1.3, 0.9, 1.7):
        net = lossless_network(5, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)], [1.0, 1.0 / x12, 1.0, 1.0, 1.0, 1.0])
        injections = np.array([1.0, -1.0, 0.0, 0.0, 0.0])
        ratings = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 1.0])
        _, base = dc_power_flow(net, np.array([0.0, 0.0, 0.0, 0.9, -0.9]))
        assert base[4] == pytest.approx(0.6, rel=1e-12)
        whole = transfer_limit_n1(net, injections, ratings, base_flows=base)
        assert whole.limit_intact == -np.inf and whole.limiting_branch_intact == 4
        assert whole.limit == -np.inf and whole.limiting_branch == 4
        assert whole.lower_intact == np.inf and whole.lower == np.inf
        cut = cut_transfer_limits(net, [0, 2, 4], injections, ratings, base_flows=base)
        assert cut.limit_intact == -np.inf and cut.limit_single_loss == -np.inf
        # within its rating the same branch does not limit the transfer at all
        fine = transfer_limit_n1(net, injections, ratings, base_flows=base * 0.5)
        assert np.isfinite(fine.limit_intact) and fine.limit_intact > 0 and fine.limiting_branch_intact != 4


def test_the_lower_end_of_the_admissible_transfers_shows_a_base_case_outside_its_ratings():
    # The two parallel paths, cut branches 2 and 3 rated 1.5 and 1.0. A base flow of -2.0 on branch 2 exceeds its
    # rating against the transfer: the transfers that keep both branches inside their ratings are
    # [0.5 / share_2, 0.8 / share_3], and the base case (transfer 0) is not among them. The upper end alone, which
    # the limit is, does not show that (audit of 2026-11-29, L2); the lower end does. With base flows of 2.0 and
    # -1.5 no transfer is admissible, and the lower end lies above the limit.
    from gridnet.security import cut_transfer_limits, transfer_limit_n1
    net = lossless_network(4, [(0, 1), (2, 3), (1, 2), (0, 3)], [10.0, 10.0, 2.0, 1.0])
    ratings = np.array([0.0, 0.0, 1.5, 1.0])
    injections = np.array([0.5, 0.5, -0.5, -0.5])
    s = cut_transfer_limits(net, [2, 3], injections, ratings).shares
    plain = cut_transfer_limits(net, [2, 3], injections, ratings)
    assert plain.lower_intact == pytest.approx(-plain.limit_intact, rel=1e-12)       # no base case: symmetric about zero
    res = cut_transfer_limits(net, [2, 3], injections, ratings, base_flows=np.array([0.0, 0.0, -2.0, 0.2]))
    assert res.limit_intact == pytest.approx(0.8 / s[1], rel=1e-12) and res.lower_intact == pytest.approx(0.5 / s[0], rel=1e-12)
    assert 0 < res.lower_intact < res.limit_intact
    whole = transfer_limit_n1(net, injections, ratings, base_flows=np.array([0.0, 0.0, -2.0, 0.2]))
    assert whole.lower_intact == pytest.approx(res.lower_intact, rel=1e-9)
    empty = cut_transfer_limits(net, [2, 3], injections, ratings, base_flows=np.array([0.0, 0.0, 2.0, -1.5]))
    assert empty.lower_intact > empty.limit_intact
    assert empty.limit_intact == pytest.approx(-0.5 / s[0], rel=1e-12) and empty.lower_intact == pytest.approx(0.5 / s[1], rel=1e-12)
