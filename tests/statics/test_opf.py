"""Tests for gridnet.opf: DC optimal power flow with nodal prices, AC optimal power flow from
several starts, and the SDP and SOCP relaxations.

References
----------
* DC OPF: MATPOWER User's Manual 8.0 (Zimmerman & Murillo-Sanchez 2024), Sec. 6.2, eqs.
  (6.28)-(6.33); nodal prices are the multipliers of the balance constraints (6.29), the
  LAM_P column of the results (manual Sec. 6, results.bus).
* Closed forms used below: two buses with a cheap and an expensive generator and a rating on
  the line between them; a triangle with equal susceptances, on which the price at every bus
  equals the system price minus the congestion price times the transfer distribution factor
  of the congested line (the LMP decomposition, a consequence of the KKT conditions of
  (6.28)-(6.33) with the PTDF of `gridnet.security`, reference bus as the slack).
* Local optima: Bukhsh, Grothey, McKinnon & Trodden 2013, Sec. III (WB2, WB5, LMBM3) with
  the published solutions in data/bukhsh_local_optima/data.
* Relaxations: Low 2014 Part I, Sec. IV-C (SDP relaxation, rank-1 recovery) and the 2x2
  positive semidefinite relaxation on the edges; Part II for exactness on radial networks.
"""

from pathlib import Path

import numpy as np
import pytest

from gridnet.network import read_matpower_dict

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "data" / "matpower"
BUKHSH = ROOT / "data" / "bukhsh_local_optima" / "testcases"
BASE = 100.0


def two_bus(cheap=10.0, dear=30.0, load=100.0, rating=60.0, x=0.1):
    """Bus 1: cheap generator; bus 2: expensive generator and the load; one line with a rating."""
    return {
        "baseMVA": BASE,
        "bus": np.array([[1, 3, 0, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9],
                         [2, 2, load, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9]], dtype=float),
        "gen": np.array([[1, 0, 0, 300, -300, 1, BASE, 1, 300, 0] + [0] * 11,
                         [2, 0, 0, 300, -300, 1, BASE, 1, 300, 0] + [0] * 11], dtype=float),
        "branch": np.array([[1, 2, 0.0, x, 0.0, rating, rating, rating, 0, 0, 1, -360, 360]], dtype=float),
        "gencost": np.array([[2, 0, 0, 2, cheap, 0], [2, 0, 0, 2, dear, 0]], dtype=float),
    }


def triangle(load=150.0, rating=1e4):
    """Generators at buses 1 and 2, load at bus 3, equal reactances; the line 1-3 may be rated."""
    ppc = {
        "baseMVA": BASE,
        "bus": np.array([[1, 3, 0, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9],
                         [2, 2, 0, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9],
                         [3, 1, load, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9]], dtype=float),
        "gen": np.array([[1, 0, 0, 300, -300, 1, BASE, 1, 300, 0] + [0] * 11,
                         [2, 0, 0, 300, -300, 1, BASE, 1, 300, 0] + [0] * 11], dtype=float),
        "branch": np.array([[1, 2, 0, 0.1, 0, 1e4, 1e4, 1e4, 0, 0, 1, -360, 360],
                            [1, 3, 0, 0.1, 0, rating, rating, rating, 0, 0, 1, -360, 360],
                            [2, 3, 0, 0.1, 0, 1e4, 1e4, 1e4, 0, 0, 1, -360, 360]], dtype=float),
        "gencost": np.array([[2, 0, 0, 2, 10.0, 0], [2, 0, 0, 2, 20.0, 0]], dtype=float),
    }
    return ppc


# --- DC OPF ---------------------------------------------------------------------------------


def test_dc_opf_two_bus_congested_prices():
    pytest.importorskip("cvxpy")
    from gridnet.opf import dc_opf

    r = dc_opf(two_bus())
    np.testing.assert_allclose(r.pg, [60.0, 40.0], atol=1e-6)          # line full, the rest local
    np.testing.assert_allclose(r.lmp, [10.0, 30.0], atol=1e-6)         # each bus pays its marginal unit
    np.testing.assert_allclose(r.objective, 60 * 10 + 40 * 30, atol=1e-6)
    assert r.mu_flow[0] == pytest.approx(20.0, abs=1e-6)               # congestion rent per MW
    np.testing.assert_allclose(r.flow, [60.0], atol=1e-6)


def test_dc_opf_uncongested_prices_are_uniform():
    pytest.importorskip("cvxpy")
    from gridnet.opf import dc_opf

    r = dc_opf(two_bus(rating=1e4))
    np.testing.assert_allclose(r.pg, [100.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(r.lmp, [10.0, 10.0], atol=1e-6)
    assert np.all(np.abs(r.mu_flow) < 1e-9)


def test_dc_opf_counts_the_shunt_conductance_as_demand():
    """The balance (6.30) holds G_sh, the shunt conductance at nominal voltage (GS in MW): 20 MW of
    it at bus 2 is served like 20 MW of load, as in PYPOWER's rundcopf."""
    pytest.importorskip("cvxpy")
    pytest.importorskip("pypower")
    from pypower.api import ppoption, rundcopf
    from pypower.idx_gen import PG

    from gridnet.opf import dc_opf

    ppc = two_bus(rating=1e4)
    ppc["bus"][1, 4] = 20.0                                             # GS at bus 2
    r = dc_opf(ppc)
    np.testing.assert_allclose(r.pg, [120.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(r.objective, 1200.0, atol=1e-6)
    ref = rundcopf(ppc, ppoption(VERBOSE=0, OUT_ALL=0))
    np.testing.assert_allclose(r.pg, ref["gen"][:, PG], atol=1e-6)


def test_dc_opf_lmp_decomposition_on_a_triangle():
    """lmp_i = lambda - sum_l mu_l H_li with the PTDF whose slack is bus 1, the reference bus (zero column there)."""
    pytest.importorskip("cvxpy")
    from gridnet.network import from_ppc
    from gridnet.opf import dc_opf
    from gridnet.security import ptdf

    ppc = triangle(load=150.0, rating=60.0)
    r = dc_opf(ppc)
    assert r.flow[1] == pytest.approx(60.0, abs=1e-6)                  # line 1-3 at its rating
    assert r.mu_flow[1] > 0 and abs(r.mu_flow[0]) < 1e-9 and abs(r.mu_flow[2]) < 1e-9
    H = ptdf(from_ppc(ppc), slack=0)
    lam = r.lmp[0]
    np.testing.assert_allclose(r.lmp, lam - H.T @ r.mu_flow, atol=1e-6)
    assert r.lmp[2] > r.lmp[1] > r.lmp[0]                               # the load bus behind the congestion pays most


def test_dc_opf_lmp_with_the_pseudoinverse_and_the_average_price():
    """The form psi_i = psi_bar - sum_e zeta_e H_ei with H = diag(b) A^T L^+ (the pseudoinverse, no slack)
    and psi_bar the average price over the buses, which the constant is because every row of H sums to zero."""
    pytest.importorskip("cvxpy")
    from gridnet.admittance import dc_model
    from gridnet.network import from_ppc
    from gridnet.opf import dc_opf

    ppc = triangle(load=150.0, rating=60.0)
    r = dc_opf(ppc)
    Bbus, Bf, _, _ = dc_model(from_ppc(ppc))                            # Bbus = L, Bf = diag(b) A^T, dense
    H = Bf @ np.linalg.pinv(Bbus)
    np.testing.assert_allclose(H.sum(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(r.lmp, r.lmp.mean() - H.T @ r.mu_flow, atol=1e-6)    # "six digits"


@pytest.mark.data("matpower")
def test_dc_opf_matches_pypower_on_case14():
    pytest.importorskip("cvxpy")
    from gridnet.opf import dc_opf

    pytest.importorskip("pypower")
    from pypower.api import ppoption, rundcopf
    from pypower.idx_bus import LAM_P
    from pypower.idx_gen import PG

    ppc = read_matpower_dict(CASES / "case14.m")
    r = dc_opf(ppc)
    ref = rundcopf(ppc, ppoption(VERBOSE=0, OUT_ALL=0))
    assert ref["success"]
    np.testing.assert_allclose(r.objective, ref["f"], rtol=1e-6)
    np.testing.assert_allclose(r.pg, ref["gen"][:, PG], atol=1e-4)
    np.testing.assert_allclose(r.lmp, ref["bus"][:, LAM_P], atol=1e-4)


@pytest.mark.data("matpower", "matpower_code")
def test_dc_opf_against_matpower_on_the_grids_with_phase_shifters():
    """MATPOWER 8.1's rundcopf under Octave (tests/matpower_octave.py) on case2383wp and
    case1354pegase, six phase shifters each (PYPOWER's rundcopf reports failure on case2383wp). The
    objective agrees within 1e-7 relative on both, and the prices within 0.02 $/MWh (0.010 measured, on
    prices from 61 to 666); case2383wp's quadratic costs fix the dispatch, which agrees within 0.01 MW
    (0.007), while case1354pegase's linear costs leave it free among units of equal price, so there only
    the objective and the prices are compared."""
    pytest.importorskip("cvxpy")
    from matpower_octave import run

    from gridnet.opf import dc_opf

    cases = ["case2383wp", "case1354pegase"]
    for case, m in zip(cases, run([("dcopf", case, 0.0) for case in cases])):
        ppc = read_matpower_dict(CASES / f"{case}.m")
        assert int(np.sum(np.asarray(ppc["branch"])[:, 9] != 0)) == 6
        r = dc_opf(ppc)
        assert m.success
        assert r.objective == pytest.approx(m.lam, rel=1e-7), case
        np.testing.assert_allclose(r.lmp, m.vm, atol=2e-2, err_msg=case)
        if case == "case2383wp":
            np.testing.assert_allclose(r.pg, m.gen[:, 1], atol=1e-2)


@pytest.mark.data("matpower")
@pytest.mark.parametrize("out", [None, 1])
def test_generators_in_the_case_order_on_case30(out):
    """case30 lists its generators at buses 1, 2, 22, 27, 23, 13, not sorted by bus, and PYPOWER
    sorts them internally (ext2int); every per-generator result comes back in the order of the
    case, as PYPOWER's own. With a generator out of service (`out`) its output is zero and the
    others keep their places (without the generator at bus 2 the AC problem stays feasible;
    without the one at bus 27 PYPOWER finds none)."""
    pytest.importorskip("cvxpy")
    pytest.importorskip("pypower")
    from pypower.api import ppoption, rundcopf, runopf
    from pypower.idx_bus import VA, VM
    from pypower.idx_gen import GEN_STATUS, PG, QG

    from gridnet.opf import ac_opf_scipy, dc_opf, kkt_point

    ppc = read_matpower_dict(CASES / "case30.m")
    if out is not None:
        ppc["gen"][out, GEN_STATUS] = 0
    opt = ppoption(VERBOSE=0, OUT_ALL=0)
    ref = rundcopf(ppc, opt)
    r = dc_opf(ppc)
    assert ref["success"] and r.objective == pytest.approx(ref["f"], rel=1e-6)
    np.testing.assert_allclose(r.pg, ref["gen"][:, PG], atol=1e-4)
    ref_ac = runopf(ppc, opt)
    ac = ac_opf_scipy(ppc)
    assert ref_ac["success"] and ac.objective == pytest.approx(ref_ac["f"], rel=1e-6)
    np.testing.assert_allclose(ac.pg, ref_ac["gen"][:, PG], atol=1e-3)
    # started at PYPOWER's optimum, the KKT polish stays there to PYPOWER's accuracy (before the
    # generators were mapped in the case's order it moved 0.24 p.u.); an interior-point optimum sits a
    # few 1e-6 inside the bounds it touches (|V| at bus 29), hence the wider active tolerance
    start = {"vm": ref_ac["bus"][:, VM], "va_deg": ref_ac["bus"][:, VA], "pg": ref_ac["gen"][:, PG], "qg": ref_ac["gen"][:, QG]}
    k = kkt_point(ppc, start, active_tol=1e-4)
    assert k.moved < 1e-3 and k.is_strict_minimum
    np.testing.assert_allclose(k.pg, ref_ac["gen"][:, PG], atol=1e-3)


# --- AC OPF: two solvers, Bukhsh's cases -------------------------------------------------------


def published_solutions(csv):
    """Bus voltages and generation of the local solutions in Bukhsh's archive files."""
    from gridnet.opf import read_bukhsh_solutions
    return read_bukhsh_solutions(ROOT / "data" / "bukhsh_local_optima" / "data" / csv)


@pytest.mark.data("bukhsh")
def test_pypower_fails_on_wb2_and_wb3_and_scipy_finds_their_global_optima():
    """PYPOWER's interior-point method fails numerically on Bukhsh's two smallest cases (the step
    size explodes in the line search, whatever the bounds or scaling).
    The trust-region solver on the polar formulation reaches the published global optima,
    Bukhsh et al. 2013, Tables I and II: 877.78 for WB2 and 417.25 for WB3."""
    from gridnet.opf import ac_opf, ac_opf_scipy

    for name, opt in (("WB2", 877.7778), ("WB3", 417.2453)):
        ppc = read_matpower_dict(BUKHSH / f"{name}.m")
        assert not ac_opf(ppc).success
        r = ac_opf_scipy(ppc)
        assert r.success and r.objective == pytest.approx(opt, abs=1e-2)


@pytest.mark.data("bukhsh")
@pytest.mark.parametrize("shifted", [False, True])
def test_polar_derivatives_against_finite_differences(shifted):
    """Jacobians and Hessians of the power balance and of the squared apparent flows (MATPOWER
    Technical Note 2, via PYPOWER) against central differences at a random point of case9mod,
    which has rated lines, off-nominal magnitudes included; and of case9mod with a phase shifter of
    5 degrees and a tap of 1.05 on its fourth branch, where the branch admittances are not symmetric."""
    from gridnet.opf import _polar_problem

    ppc = read_matpower_dict(BUKHSH / "case9mod.m")
    if shifted:
        ppc["branch"] = np.array(ppc["branch"], dtype=float)
        ppc["branch"][3, 8], ppc["branch"][3, 9] = 1.05, 5.0          # TAP, SHIFT
    P = _polar_problem(ppc)
    rng = np.random.default_rng(1)
    nx = 2 * P.n + 2 * P.ng
    x = np.r_[rng.uniform(-0.5, 0.5, P.n), rng.uniform(0.9, 1.1, P.n), rng.uniform(0.1, 2.0, 2 * P.ng)]

    def num_jac(fun, x, h=1e-6):
        return np.array([(fun(x + h * e) - fun(x - h * e)) / (2 * h) for e in np.eye(nx)]).T

    assert np.allclose(P.cost_grad(x), num_jac(lambda y: np.array([P.cost(y)]), x)[0], rtol=1e-6, atol=1e-5)
    assert np.allclose(P.cost_hess(x), num_jac(P.cost_grad, x), rtol=1e-5, atol=1e-4)
    for fun, jac, hess in ((P.balance, P.balance_jac, P.balance_hess), (P.flows, P.flows_jac, P.flows_hess)):
        assert np.allclose(jac(x), num_jac(fun, x), rtol=1e-6, atol=1e-6)
        lam = rng.normal(size=len(fun(x)))
        assert np.allclose(hess(x, lam), num_jac(lambda y, jac=jac, lam=lam: jac(y).T @ lam, x), rtol=1e-5, atol=1e-5)


@pytest.mark.data("bukhsh")
def test_pypower_offers_no_start():
    """PYPOWER's interior-point OPF always starts from the midpoint of the bounds with all angles
    at the reference (pypower/pipsopf_solver.py, 'x0 = (ll + uu) / 2'), so `ac_opf` takes no
    start; a start argument would be silently without effect."""
    from pypower.api import ppoption, runopf
    from pypower.idx_bus import VA, VM

    from gridnet.opf import ac_opf

    with pytest.raises(TypeError):
        ac_opf(read_matpower_dict(BUKHSH / "WB5.m"), start={"vm": np.ones(5)})
    # what PYPOWER itself does: two different voltage starts in the case give the same optimum and point
    results = []
    for vm, va in ((1.0, 0.0), (0.95, -20.0)):
        ppc = read_matpower_dict(BUKHSH / "WB5.m")
        ppc["bus"][:, VM] = vm; ppc["bus"][:, VA] = va
        r = runopf(ppc, ppoption(VERBOSE=0, OUT_ALL=0))
        results.append((r["f"], r["bus"][:, VM].copy()))
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=1e-10)      # equal up to Accelerate's last bit
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-10)


@pytest.mark.data("bukhsh")
def test_wb5_two_optima_and_where_the_solvers_land():
    """Bukhsh et al. 2013, Sec. III: WB5 has a global solution at 946.58 and a local one at
    1082.33. PYPOWER lands in the local one; random starts of the trust-region solver find
    both and nothing else. (That both are strict minima: test_published_optima_...) The basin a
    far start falls into can change with the last bit of a BLAS product (`ac_opf_multistart`), so
    no single draw is asserted: every draw lands on the two optima only, and the draws together
    find both."""
    from gridnet.opf import ac_opf, ac_opf_multistart

    ppc = read_matpower_dict(BUKHSH / "WB5.m")
    assert ac_opf(ppc).objective == pytest.approx(1082.332, abs=1e-2)
    found = set()
    for seed in range(3):
        ms = ac_opf_multistart(ppc, n_starts=10, seed=seed)
        draw = {round(o, 1) for o in ms.distinct}
        assert draw <= {946.6, 1082.3}, (seed, draw)
        found |= draw
    assert found == {946.6, 1082.3}


@pytest.mark.data("bukhsh")
def test_loop_case_two_optima_by_start():
    """Bukhsh et al. 2013, Sec. III-B and Table IV: the 22-bus loop (case22loop.m, loads 95 MW
    and 20 MVAr scaled by 2.15 in the file's last lines) has its global optimum at 4538.80 and
    a loop-flow optimum at 5929.14. PYPOWER, which ignores the start, and the trust-region
    solver from a flat start reach the global one; from the file's own start, written by the
    archive's write_loop.m as 'initial condition for loop solution' with the angles wound once
    around the ring, the trust-region solver reaches the loop flow. The SDP relaxation is exact
    (Bukhsh Sec. VI: 'worked successfully for ... the 22-bus loop case')."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import ac_opf, ac_opf_scipy, relaxation

    ppc = read_matpower_dict(BUKHSH / "case22loop.m")
    n = len(ppc["bus"])
    assert ac_opf(ppc).objective == pytest.approx(4538.80, abs=1e-1)
    assert ac_opf_scipy(ppc, {"vm": np.ones(n), "va_deg": np.zeros(n)}).objective == pytest.approx(4538.80, abs=1e-1)
    assert ac_opf_scipy(ppc).objective == pytest.approx(5929.14, abs=1e-1)
    r = relaxation(ppc, kind="sdp")
    assert r.rank == 1 and r.objective == pytest.approx(4538.80, rel=2e-4)
    assert r.mismatch < 1e-3                                            # the recovered voltage meets the relaxed injections (1.3e-4 MVA)


@pytest.mark.data("bukhsh")
def test_loop_flow_optimum_from_a_wound_start():
    """Bukhsh et al. 2013, Sec. III-B, eq. (14) and Table IV: the 22-bus loop has a second
    optimum, 5929.14, with the angles wound once around the ring and all generators equal.
    A start with flat magnitudes and the angles wound one turn reaches it, with winding number
    1 (gridnet.cycles), and success requires first-order optimality. Two defects this test
    guards against: feasibility alone counted as success, and bounds of +-pi on the angles stopped
    the iteration at an uneven dispatch, 5929.73, which is no first-order point of the OPF."""
    from gridnet.cycles import winding_numbers
    from gridnet.opf import ac_opf_scipy

    ppc = read_matpower_dict(BUKHSH / "case22loop.m")
    n = len(ppc["bus"])
    edges = [(int(f) - 1, int(t) - 1) for f, t in ppc["branch"][:, :2]]
    r = ac_opf_scipy(ppc, {"vm": np.ones(n), "va_deg": -360.0 * np.arange(n) / n})
    assert r.success and r.optimality < 1e-6
    assert r.objective == pytest.approx(5929.14, abs=1e-1)
    assert np.allclose(r.pg, 269.51, atol=0.05)
    assert abs(int(winding_numbers(np.radians(r.va_deg), n, edges)[0])) == 1


def _start(sol):
    return {"vm": sol["bus"][:, 1], "va_deg": sol["bus"][:, 2], "pg": sol["gen"][:, 1], "qg": sol["gen"][:, 2]}


@pytest.mark.data("bukhsh")
def test_published_optima_are_strict_local_minima():
    """Second-order sufficient conditions (Nocedal & Wright 1999, Thm. 12.6, Sec. 12.4) at the published
    solutions of Bukhsh et al. 2013, independent of any solver's path: Newton's method on the
    KKT system with the active set of the published point moves it only by its rounding, the
    objective equals the published one, the multipliers of the active bounds have the right
    sign and the Hessian of the Lagrangian is positive definite on the tangent space."""
    from gridnet.opf import kkt_point

    for case, csv, values in (("WB5", "WB5data_2solns.csv", [946.58, 1082.33]),
                              ("case9mod", "case9data_4solns.csv", [3087.84, 4246.48, 3398.03, 4265.15]),
                              ("case22loop", "case22loopdata_2solns.csv", [4538.80, 5929.14]),
                              # the published values of case39mod1 leave out the constant cost terms, 10 x 0.2 $/h;
                              # its second point has a KKT matrix of condition 1e15 that only equilibration resolves
                              # (the second is a vertex, fixed by its active constraints with a Jacobian of condition
                              # 6e5: the published point misses the balance by 2e-6 p.u., and closing that gap moves
                              # it 1e-4 p.u., from 24176.97 to 24177.03)
                              ("case39mod1", "case39data_2solns_quadratic.csv", [11221.00, 24177.03])):
        ppc = read_matpower_dict(BUKHSH / f"{case}.m")
        for sol, value in zip(published_solutions(csv), values):
            k = kkt_point(ppc, _start(sol))
            assert k.residual < 1e-8, (case, value)
            assert k.objective == pytest.approx(value, abs=5e-2)
            assert k.licq and k.multipliers_ok and k.min_multiplier > 1e-7 and k.min_curvature > 1e-8, (case, value)
            assert k.is_strict_minimum


@pytest.mark.data("bukhsh")
def test_kkt_point_with_a_wrong_active_set_reports_instead_of_raising():
    """With an active tolerance far above the solver's accuracy the active set read off WB3's
    second published point is wrong, and Newton's method on it diverges: the point is then not
    certified, and no exception escapes."""
    from gridnet.opf import kkt_point

    ppc = read_matpower_dict(BUKHSH / "WB3.m")
    k = kkt_point(ppc, _start(published_solutions("WB3data_2solns.csv")[1]), active_tol=1e-3)
    assert not k.is_strict_minimum and np.isfinite(k.objective)


def test_kkt_point_on_two_buses_closed_form():
    """One generator feeding a load P over a lossless line x, |V| fixed to 1 by its bounds at
    both buses: the only free unknowns are the angle and the outputs, the balance fixes them,
    sin(theta) = -P x, and there is no tangent direction left, so the point is a strict
    minimum with an empty tangent space (curvature reported as +inf)."""
    from gridnet.opf import kkt_point

    ppc = two_bus(load=50.0, rating=1e4, x=0.1)
    ppc["bus"][:, 11:13] = 1.0                       # |V| = 1 at both buses
    ppc["gen"][1, 8] = 0.0                           # the second generator only supplies reactive power
    k = kkt_point(ppc, {"vm": np.ones(2), "va_deg": np.array([0.0, -3.0]), "pg": np.array([50.0, 0.0]), "qg": np.array([1.0, 1.0])})
    assert k.residual < 1e-10
    assert np.radians(k.va_deg[1]) == pytest.approx(-np.arcsin(0.5 * 0.1), abs=1e-10)
    assert k.pg[0] == pytest.approx(50.0, abs=1e-8)
    assert k.qg == pytest.approx(100 * (1 - np.sqrt(1 - 0.05 ** 2)) / 0.1 * np.ones(2), abs=1e-8)
    assert k.is_strict_minimum and k.min_curvature == np.inf


@pytest.mark.data("bukhsh")
def test_ac_opf_reproduces_bukhsh_global_optima():
    """From the case's own start the interior-point method reaches the published global optimum
    of LMBM3 (5694.54) and of the 30-bus loop case (2863.06)."""
    from gridnet.opf import ac_opf

    assert ac_opf(read_matpower_dict(BUKHSH / "LMBM3.m")).objective == pytest.approx(5694.537, abs=1e-2)
    assert ac_opf(read_matpower_dict(BUKHSH / "case30loop.m")).objective == pytest.approx(2863.06, abs=1e-1)


# --- relaxations ----------------------------------------------------------------------------


def test_relaxation_is_a_lower_bound_and_exact_on_two_buses():
    """A two-bus network is radial: both relaxations are exact (Low 2014 II) and recover a
    rank-1 W whose voltages solve the AC OPF found by the interior-point method."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import ac_opf, relaxation

    ppc = two_bus(rating=1e4, x=0.1)
    ppc["branch"][0, 2] = 0.02                                          # a resistance so that the cost has a gradient
    ppc["gencost"] = np.array([[2, 0, 0, 3, 0.01, 10.0, 0], [2, 0, 0, 3, 0.01, 30.0, 0]], dtype=float)
    ref = ac_opf(ppc)
    assert ref.success
    for kind in ("sdp", "socp"):
        rel = relaxation(ppc, kind=kind)
        assert rel.status in ("optimal", "optimal_inaccurate")
        assert rel.objective <= ref.objective + 1e-4                    # a relaxation bounds from below
        assert rel.objective == pytest.approx(ref.objective, rel=1e-4)  # and is exact here
        assert rel.rank == 1
        np.testing.assert_allclose(np.abs(rel.voltage), ref.vm, atol=1e-3)


@pytest.mark.data("bukhsh")
def test_case9mod_relaxation_gap():
    """Bukhsh et al. 2013, Sec. VI: the SDP method fails on the 9-bus case.
    The bound equals the optimum of the case without the reactive limit Qmin = -5 MVAr, 2753.04,
    11 % below the global optimum 3087.84, with rank above one."""
    pytest.importorskip("cvxpy")
    from pypower.idx_gen import QMIN

    from gridnet.opf import ac_opf_scipy, relaxation

    p = read_matpower_dict(BUKHSH / "case9mod.m")
    r = relaxation(p, kind="sdp")
    assert r.rank > 1 and r.objective == pytest.approx(2753.04, rel=2e-4)
    free = read_matpower_dict(BUKHSH / "case9mod.m")
    free["gen"][:, QMIN] = -300.0                                    # case9's own lower limits, the -5 MVAr undone
    n = len(free["bus"])
    ac = ac_opf_scipy(free, {"vm": np.ones(n), "va_deg": np.zeros(n)})
    assert ac.success and ac.objective == pytest.approx(r.objective, rel=1e-4)


@pytest.mark.data("bukhsh")
def test_relaxation_bounds_bukhsh_cases_from_below():
    """On every case both relaxations are at most the best known optimum (a lower bound). With
    the full constraint set the SDP relaxation is exact on LMBM3 and the 30-bus loop, rank one
    and equal to the global optimum, the second eigenvalue of the relaxed matrix below 1e-7 of
    the first. On WB5 it is not: the bound lies about 5e-5 below the optimum and the second
    eigenvalue is about 1e-4 of the first (Bukhsh et al. 2013, Sec. VI, report the failure of
    the SDP method at WB5's reactive bound). The SOCP relaxation, which only asks for 2x2
    positive semidefiniteness on the branches, is strictly below the SDP one on WB5 and LMBM3."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import relaxation

    best = {"WB5": 946.5835, "LMBM3": 5694.5366, "case30loop": 2863.06}
    for name, opt in best.items():
        ppc = read_matpower_dict(BUKHSH / f"{name}.m")
        sdp = relaxation(ppc, kind="sdp")
        assert sdp.status in ("optimal", "optimal_inaccurate")
        assert sdp.objective <= opt * (1 + 1e-6)
        if name == "WB5":
            assert sdp.rank >= 2 and sdp.eigenvalues[-2] / sdp.eigenvalues[-1] > 1e-5
            assert sdp.objective < opt * (1 - 2e-5)
            assert np.isnan(sdp.mismatch)                               # no voltage is recovered from rank two
        else:
            assert sdp.rank == 1 and sdp.objective == pytest.approx(opt, rel=2e-4)
            assert sdp.mismatch < 2e-2                                  # the recovered voltage meets the relaxed injections (MVA; 6e-7 and 0.012)
        socp = relaxation(ppc, kind="socp")
        assert socp.status in ("optimal", "optimal_inaccurate")
        assert socp.objective <= sdp.objective + 1e-6 * opt          # the weaker relaxation bounds lower (WB5 differs by 0.08 %)
        if name in ("WB5", "LMBM3"):
            assert socp.objective < sdp.objective - 2e-4 * opt        # and strictly lower on these two
    assert relaxation(read_matpower_dict(BUKHSH / "LMBM3.m"), kind="socp").objective < 5694.5366 * (1 - 5e-4)


# --- inputs the formulations here do not model are refused, not ignored ------------------------

def _unsupported_variants():
    """The triangle with one feature each that MATPOWER's OPF models and the formulations here do
    not (manual Sec. 6.1 and 6.4): an angle-difference limit on a branch, a dispatchable load (a
    generator with negative minimum and zero maximum output), reactive cost rows, a second reference
    bus. Each changed the optimum silently before (869 $/h on case14 for the angle limit)."""
    out = {}
    p = triangle(); p["branch"][0, 11], p["branch"][0, 12] = -10.0, 10.0
    out["angle limit"] = p
    p = triangle(); p["gen"] = np.vstack([p["gen"], p["gen"][1]]); p["gen"][2, 0] = 3
    p["gen"][2, 8], p["gen"][2, 9] = 0.0, -50.0
    p["gencost"] = np.vstack([p["gencost"], [2, 0, 0, 2, 100.0, 0]])
    out["dispatchable load"] = p
    p = triangle(); p["gencost"] = np.vstack([p["gencost"], p["gencost"]])
    out["reactive costs"] = p
    p = triangle(); p["bus"][1, 1] = 3
    out["two reference buses"] = p
    p = triangle(); p["gen"][0, 10], p["gen"][0, 11] = 0.0, 100.0           # PC1 != PC2: a capability curve
    p["gen"][0, 12:16] = [-100.0, 100.0, -50.0, 50.0]
    out["capability curve"] = p
    p = triangle(); p["A"] = np.ones((1, 9)); p["l"] = np.array([-np.inf]); p["u"] = np.array([1.0])
    out["user constraints"] = p
    return out


@pytest.mark.parametrize("feature", ["angle limit", "dispatchable load", "reactive costs", "two reference buses",
                                     "capability curve", "user constraints"])
def test_unsupported_inputs_are_refused(feature):
    pytest.importorskip("cvxpy")
    from gridnet.opf import ac_opf_scipy, dc_opf, relaxation

    p = _unsupported_variants()[feature]
    for f in (dc_opf, ac_opf_scipy, relaxation):
        with pytest.raises(NotImplementedError):
            f(p)


@pytest.mark.data("bukhsh")
def test_relaxation_with_scs_is_solved_to_tight_tolerances():
    """SCS at its default tolerances stopped 1.6e-5 relative from the SDP optimum of WB5 and reported
    'optimal' (on case39 1.7 percent); called through `relaxation` it runs at eps 1e-8, and its bound
    agrees with Clarabel's. Clarabel ends WB5 'optimal_inaccurate' (its status AlmostSolved, a step of
    length zero near the end), and where it stops depends on the last digits of the linear algebra
    library: 946.53121 before and 946.52937 after an update of the operating system (2026-12-05), against
    the 946.53134 of SCS. A bound it did not certify is compared at 1e-5, a certified one at 1e-6."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import relaxation

    p = read_matpower_dict(BUKHSH / "WB5.m")
    a, b = relaxation(p, "sdp"), relaxation(p, "sdp", solver="SCS")
    assert b.status == "optimal"
    tol = 1e-6 if a.status == "optimal" else 1e-5
    assert abs(a.objective - b.objective) < tol * b.objective, (a.status, a.objective, b.objective)


@pytest.mark.data("matpower")
def test_relaxation_of_case9_is_exact_with_the_resistance_of_lavaei_and_low():
    """Lavaei and Low 2012 (abstract and Sec. III) and Bukhsh et al. 2013 (Sec. VI, 1e-5 to 1e-3) give the branches without
    resistance 1e-5 per unit before reading the rank. MATPOWER's case9 has three such transformers;
    with them the SDP relaxation solved by SCS to eps 1e-8 is rank one, its bound is PYPOWER's AC
    optimum to the cost of the added resistance (1.4e-5 relative), and the voltage recovered from it
    meets the relaxed injections (`mismatch`, MVA). Clarabel ends that problem 'optimal_inaccurate'
    with second eigenvalues near 4e-6 of the first, which the rank test of 1e-6 counts; without the
    resistance the relaxed matrix has rank three or four at a gap of 1e-7."""
    pytest.importorskip("cvxpy")
    pytest.importorskip("pypower")
    from pypower.api import ppoption, runopf

    from gridnet.opf import relaxation

    p = read_matpower_dict(CASES / "case9.m")
    assert np.sum(p["branch"][:, 2] == 0) == 3
    r = relaxation(p, "sdp", min_resistance=1e-5, solver="SCS")
    ac = runopf(p, ppoption(VERBOSE=0, OUT_ALL=0))
    assert r.rank == 1 and r.mismatch < 1e-2
    assert abs(r.objective - ac["f"]) < 1e-3 * ac["f"], (r.objective, ac["f"])


def test_kkt_point_refuses_two_generators_at_one_bus():
    """Two generators at one bus can split their reactive output in any way at no cost, a direction
    of zero curvature on the tangent space, so the second-order test can never pass there and a
    'not a strict minimum' would say nothing about the point. kkt_point refuses such a case."""
    from gridnet.opf import kkt_point

    p = triangle(); p["gen"] = np.vstack([p["gen"], p["gen"][1]])
    p["gencost"] = np.vstack([p["gencost"], p["gencost"][1]])
    start = {"vm": np.ones(3), "va_deg": np.zeros(3), "pg": np.array([100.0, 25.0, 25.0]), "qg": np.zeros(3)}
    with pytest.raises(NotImplementedError):
        kkt_point(p, start)


# Kocuk, Dey & Sun 2016 (arXiv v4), Table 2 (PDF p. 28): the SOCP bound over the SDP bound, and Table 3
# (PDF p. 29): the SOCP's percentage gap to the feasible AC point their method finds, 100 (z_UB - z_LB)/z_UB.
KOCUK = [("case6ww", 0.9937, 0.63), ("case9", 1.0000, 0.00), ("case14", 0.9992, 0.08), ("case_ieee30", 0.9996, 0.04),
         ("case30", 0.9943, 0.57), ("case39", 0.9998, 0.02), ("case57", 0.9994, 0.06)]


@pytest.mark.data("matpower")
@pytest.mark.parametrize("case, ratio, gap", KOCUK)
def test_relaxations_reproduce_kocuk_dey_and_sun_tables_2_and_3(case, ratio, gap):
    """The SDP and SOCP relaxations of seven MATPOWER cases against an independent implementation:
    the ratio of the bounds to the four printed digits, and the SOCP gap to the AC optimum of
    `ac_opf_scipy` from the case's own start to the two printed decimals (the paper's AC points come
    from IPOPT started at the SOCP solution, which it reports equal to MATPOWER's). Exercises the map
    from the relaxed matrix to the injections with shunts and taps, which the Bukhsh cases do not have."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import ac_opf_scipy, relaxation

    p = read_matpower_dict(CASES / f"{case}.m")
    sdp, socp = relaxation(p, "sdp"), relaxation(p, "socp")
    ac = ac_opf_scipy(p)
    assert ac.success
    assert abs(socp.objective / sdp.objective - ratio) <= 5e-5 + 1e-6, (socp.objective / sdp.objective, ratio)
    assert abs(100 * (ac.objective - socp.objective) / ac.objective - gap) <= 5e-3 + 1e-6, (ac.objective, socp.objective, gap)


# Lesieutre, Molzahn, Borden & DeMarco 2011, Sec. III: the three-bus case with the limit of line 3-2 at
# 60 MVA (Tables III, IV: the SDP exact, $5707.07) and at 50 MVA (Tables VI, VII: the classical OPF
# $5812.60, the SDP $5789.87, not exact). Operating points: |V| at buses 1-3 and P_g of generators 1, 2.
LESIEUTRE = [(60.0, [1.069, 1.028, 1.001], [131.09, 185.93], 5707.07, 5707.07, True),
             (50.0, [1.100, 0.926, 0.900], [148.07, 170.01], 5812.60, 5789.87, False)]


@pytest.mark.data("bukhsh")
@pytest.mark.parametrize("rating, vm, pg, cost, sdp_bound, exact", LESIEUTRE)
def test_lesieutre_three_bus_case_at_60_and_50_mva(rating, vm, pg, cost, sdp_bound, exact):
    """The one case on disk where a binding line limit decides whether the SDP relaxation is exact
    (in the cases of Bukhsh et al. the limits are inactive). The operating points of PYPOWER's
    interior-point solver agree with the printed ones to their digits; the costs and the SDP bounds lie
    0.04 $/h above the printed ones in all three, as in the solution file of Bukhsh et al.'s archive
    for 50 MVA (a deviation, cause not found)."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import ac_opf, relaxation

    p = read_matpower_dict(BUKHSH / "LMBM3_50.m")
    p["branch"][1, 5] = rating                                  # line 3-2, RATE_A
    r, sdp = ac_opf(p), relaxation(p, "sdp")
    assert r.success
    np.testing.assert_allclose(r.vm, vm, atol=5e-4 + 1e-6)
    np.testing.assert_allclose(r.pg[:2], pg, atol=5e-3 + 1e-6)
    assert abs(r.objective - cost) < 0.05 and abs(sdp.objective - sdp_bound) < 0.05
    assert (sdp.rank == 1) == exact


@pytest.mark.data("bukhsh")
@pytest.mark.parametrize("v_max, exact", [(0.97, True), (0.98, False), (1.00, False), (1.03, False), (1.04, True)])
def test_wb2_exactness_window_of_bukhsh_figure_8(v_max, exact):
    """Bukhsh et al. 2013, Sec. VI and Fig. 8 (p. 4787): on WB2 with the upper voltage bound of bus 2
    varied, the SDP method recovers the global optimum for v_max >= 1.035 and for v_max <= 0.976 and
    fails in between. Here: rank one and equal to the AC optimum outside the window, rank two inside."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import ac_opf_scipy, relaxation

    p = read_matpower_dict(BUKHSH / "WB2.m")
    p["bus"][1, 11] = v_max                                      # VMAX of bus 2
    r = relaxation(p, "sdp")
    assert (r.rank == 1) == exact
    if exact:
        ac = ac_opf_scipy(p)
        assert ac.success and abs(r.objective - ac.objective) < 1e-5 * ac.objective


@pytest.mark.data("matpower")
def test_congested_dc_prices_match_pypower_on_case14():
    """The nodal prices with congestion: case14 with a rating of 120 MW on the branch from bus 1 to bus 2 (the
    example), `dc_opf` against PYPOWER's rundcopf (LAM_P), the dispatch and the objective likewise; the branch runs at
    its rating, and the prices differ from bus to bus."""
    pytest.importorskip("cvxpy")
    pytest.importorskip("pypower")
    from pypower.api import ppoption, rundcopf
    from pypower.idx_brch import RATE_A
    from pypower.idx_bus import LAM_P
    from pypower.idx_gen import PG

    from gridnet.opf import dc_opf

    ppc = read_matpower_dict(CASES / "case14.m")
    assert (ppc["branch"][0, 0], ppc["branch"][0, 1]) == (1, 2)
    ppc["branch"][:, RATE_A] = 0.0
    ppc["branch"][0, RATE_A] = 120.0
    r = dc_opf(ppc)
    ref = rundcopf(ppc, ppoption(VERBOSE=0, OUT_ALL=0))
    assert ref["success"]
    np.testing.assert_allclose(r.objective, ref["f"], rtol=1e-6)
    np.testing.assert_allclose(r.pg, ref["gen"][:, PG], atol=1e-4)
    np.testing.assert_allclose(r.lmp, ref["bus"][:, LAM_P], atol=1e-4)
    assert np.ptp(r.lmp) > 5.0


@pytest.mark.data("bukhsh")
def test_bukhsh_thresholds_of_the_sdp_method_on_wb5_and_lmbm3():
    """Bukhsh et al. 2013, Sec. VI (p. 4787): on WB5 "the SDP method succeeds for Q_2^LB < -30.8 and fails
    otherwise"; on LMBM3 (Fig. 9) it "recovers the global solution for all value of" the rating of line 3-2
    "above 52.7, and fails for all lower values". Here, by the rank of the relaxed matrix solved by SCS to
    eps 1e-8 and found by bisection: WB5 is exact up to -30.766 Mvar, his -30.8 to its digits (Clarabel ends
    "optimal_inaccurate" between -36 and -31 with second eigenvalues of 1e-6 to 1e-5 of the first and blurs
    the threshold); LMBM3 is exact from 53.60 MVA on, with either solver, against his 52.7 (at 52.7 MVA the
    second eigenvalue is 4e-3 of the first and the bound lies 1.9e-4 below the optimum; a recorded deviation)."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import relaxation

    def exact(case, value):
        p = read_matpower_dict(BUKHSH / f"{case}.m")
        if case == "WB5":
            p["gen"][1, 4] = value                               # QMIN of generator 2
        else:
            p["branch"][1, 5] = value                            # RATE_A of line 3-2
        return relaxation(p, "sdp", solver="SCS").rank == 1

    def threshold(case, lo, hi):                                 # exactness changes between lo and hi
        at_lo = exact(case, lo)
        assert exact(case, hi) != at_lo
        while hi - lo > 0.005:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if exact(case, mid) == at_lo else (lo, mid)
        return 0.5 * (lo + hi)
    assert exact("WB5", -35.0) and exact("WB5", -32.0) and not exact("WB5", -30.0)
    assert round(threshold("WB5", -40.0, -25.0), 1) == -30.8
    assert not exact("LMBM3", 52.0) and exact("LMBM3", 55.0)
    assert threshold("LMBM3", 40.0, 70.0) == pytest.approx(53.60, abs=0.01)


def _case9_variant(kind):
    """case9 (or case5, case39) with one feature changed: bus shunts, an off-nominal tap, a phase shifter,
    a branch out of service, or the unit at bus 2 split into two units of half its output and limit."""
    name = kind if kind in ("case5", "case39") else "case9"
    p = {k: (np.array(v, dtype=float) if k != "baseMVA" else v) for k, v in read_matpower_dict(CASES / f"{name}.m").items() if v is not None}
    if kind == "shunts":
        p["bus"][4, 4], p["bus"][6, 5] = 10.0, -25.0                    # GS at bus 5, BS at bus 7
    elif kind == "tap":
        p["branch"][3, 8] = 1.05
    elif kind == "shifter":
        p["branch"][3, 8], p["branch"][3, 9] = 1.0, 5.0
    elif kind == "branch out":
        p["branch"][5, 10] = 0
    elif kind == "second unit":
        g = p["gen"][1].copy(); g[[1, 8]] /= 2
        p["gen"][1, [1, 8]] /= 2
        p["gen"] = np.vstack([p["gen"], g]); p["gencost"] = np.vstack([p["gencost"], p["gencost"][1]])
    return p


@pytest.mark.data("matpower")
@pytest.mark.parametrize("kind", ["case5", "case39", "shunts", "tap", "shifter", "branch out", "second unit"])
def test_ac_opf_scipy_agrees_with_pypower_on_the_features_of_the_case_format(kind):
    """The trust-region OPF (`ac_opf_scipy`, from the case's own start) against PYPOWER's runopf on cases
    that exercise the parts of the format case30 does not: bus shunts, an off-nominal tap, a phase shifter,
    a branch out of service, two units at one bus, and case5 and case39. Objectives within 1e-6 relative
    (5e-7 at most measured), voltage magnitudes within 1e-3 per unit (9e-4 with the two units, whose
    reactive split is free) and outputs within 0.01 MW."""
    from gridnet.opf import ac_opf, ac_opf_scipy

    p = _case9_variant(kind)
    copy = lambda: {k: (v.copy() if hasattr(v, "copy") else v) for k, v in p.items()}
    ref, ours = ac_opf(copy()), ac_opf_scipy(copy())
    assert ref.success and ours.success
    assert ours.objective == pytest.approx(ref.objective, rel=1e-6)
    np.testing.assert_allclose(ours.vm, ref.vm, atol=1e-3)
    np.testing.assert_allclose(ours.pg, ref.pg, atol=1e-2)


@pytest.mark.data("bukhsh")
@pytest.mark.parametrize("rating, lam", [(60.0, [33.84, 32.81, 35.96]), (50.0, [37.57, 30.10, 45.54])])
def test_kkt_point_returns_the_prices_of_lesieutres_tables_5_and_8(rating, lam):
    """The multipliers of the AC power balance at the point `kkt_point` certifies, in $/MWh and $/Mvarh per
    bus (MATPOWER's LAM_P and LAM_Q), against PYPOWER's runopf at the same optimum and against Lesieutre,
    Molzahn, Borden & DeMarco 2011, Table V (60 MVA: 33.84, 32.81, 35.96 $/MWh, the reactive prices zero) and
    Table VIII (50 MVA: 37.57, 30.10, 45.54, zero)."""
    from pypower.api import ppoption, runopf
    from pypower.idx_bus import LAM_P, LAM_Q

    from gridnet.opf import ac_opf, kkt_point

    p = read_matpower_dict(BUKHSH / "LMBM3_50.m")
    p["branch"][1, 5] = rating                                  # line 3-2, RATE_A
    r = ac_opf(p)
    k = kkt_point(p, {"vm": r.vm, "va_deg": r.va_deg, "pg": r.pg, "qg": r.qg}, active_tol=1e-4)   # interior point: bounds approached, not met
    assert k.is_strict_minimum
    ref = runopf({kk: (v.copy() if hasattr(v, "copy") else v) for kk, v in p.items()}, ppoption(VERBOSE=0, OUT_ALL=0))
    np.testing.assert_allclose(k.lam_p, ref["bus"][:, LAM_P], atol=1e-4)
    np.testing.assert_allclose(k.lam_q, ref["bus"][:, LAM_Q], atol=1e-4)
    np.testing.assert_allclose(k.lam_p, lam, atol=5e-3 + 1e-9)
    np.testing.assert_allclose(k.lam_q, 0.0, atol=5e-3)


def _lavaei_low_system(k, v1=None):
    """Lavaei & Low 2012, Example 2, Fig. 3 and Tables I, II: three small systems in per unit on 400 kV and
    100 MVA, a slack at bus 1 whose voltage is fixed at V_1^max, loads at the other buses, the active power
    injected at bus 1 to be minimized. The shunts ybar of Table I are taken at each end of a line (MATPOWER's
    b = 2 ybar), the reading under which System 2 reproduces Table III; load voltages are free (0.1 to 3)."""
    systems = {1: ([(1, 2, 0.05, 0.25, 0.03), (1, 3, 0.04, 0.40, 0.025), (2, 3, 0.02, 0.25, 0.01)], {2: (0.95, 0.4), 3: (0.9, 0.6)}, 1.05),
               2: ([(1, 2, 0.1, 0.5, 0.01), (2, 3, 0.02, 0.20, 0.01)], {2: (0.7, 0.02), 3: (0.65, 0.02)}, 1.4),
               3: ([(1, 2, 0.10, 0.1, 0.03), (2, 3, 0.01, 0.1, 0.01), (1, 4, 0.01, 0.2, 0.01)], {2: (0.9, 0.02), 3: (0.6, 0.02), 4: (0.9, 0.02)}, 1.0)}
    lines, loads, v = systems[k]
    v = v if v1 is None else v1
    n = 1 + len(loads)
    bus = np.array([[i, 3 if i == 1 else 1, 100 * loads.get(i, (0, 0))[0], 100 * loads.get(i, (0, 0))[1], 0, 0, 1, 1.0, 0, 400, 1,
                     v if i == 1 else 3.0, v if i == 1 else 0.1] for i in range(1, n + 1)], dtype=float)
    gen = np.array([[1, 0, 0, 1e4, -1e4, v, 100, 1, 1e4, 0] + [0] * 11], dtype=float)
    branch = np.array([[f, t, r, x, 2 * b, 0, 0, 0, 0, 0, 1, -360, 360] for f, t, r, x, b in lines], dtype=float)
    return {"baseMVA": 100.0, "bus": bus, "gen": gen, "branch": branch, "gencost": np.array([[2, 0, 0, 2, 1.0, 0]], dtype=float)}, loads


def test_lavaei_and_low_example_2_the_three_small_systems():
    """Lavaei & Low 2012, Example 2, Table III: System 2 to the printed digits (|V| 1.4, 1.10, 1.08, angles
    -25.73 and -31.96 degrees, active loss 0.1588), the SDP relaxation exact (rank one) and equal to the
    trust-region optimum from a flat start. Systems 1 and 3: the relaxation is exact on both and equal to the
    AC optimum, which is therefore global, but the printed states are not solutions of the printed data
    (a recorded deviation): System 1's loss 0.2259 here against 0.2193, System 3's 0.3873 against 0.3877."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import ac_opf_scipy, relaxation

    for k, loss in ((1, 0.2259), (2, 0.1588), (3, 0.3873)):
        p, loads = _lavaei_low_system(k)
        n = len(p["bus"])
        ac = ac_opf_scipy(p, {"vm": np.ones(n), "va_deg": np.zeros(n)})
        r = relaxation(p, "sdp", solver="SCS")
        assert ac.success and r.rank == 1
        assert r.objective == pytest.approx(ac.objective, rel=1e-5)
        assert ac.pg[0] / 100 - sum(v[0] for v in loads.values()) == pytest.approx(loss, abs=5e-5)
        if k == 2:
            np.testing.assert_allclose(ac.vm, [1.4, 1.10, 1.08], atol=5e-3)
            np.testing.assert_allclose(ac.va_deg, [0.0, -25.73, -31.96], atol=1.5e-2)


def test_relaxation_reports_lavaei_and_lows_infeasible_system_1():
    """Lavaei & Low 2012, Example 2: with the slack voltage of System 1 lowered from 1.05 to 1 "the optimal
    value of Optimization 4 becomes" infinite, "which simply implies that the corresponding OPF problem is
    infeasible". The relaxation reports it so, status 'infeasible' and an infinite bound, and does not raise."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import relaxation

    p, _ = _lavaei_low_system(1, v1=1.0)
    for solver in (None, "SCS"):
        r = relaxation(p, "sdp", solver=solver)
        assert r.status.startswith("infeasible") and r.objective == np.inf and r.voltage is None and r.rank == 0


@pytest.mark.data("matpower")
def test_dc_opf_reports_an_infeasible_problem():
    """A load above the total generating capacity has no DC dispatch: `dc_opf` returns success False with
    the solver's status in the objective's place (+inf) instead of raising on the missing solution."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import dc_opf

    p = {k: (np.array(v, dtype=float) if k != "baseMVA" else v) for k, v in read_matpower_dict(CASES / "case9.m").items() if v is not None}
    p["bus"][4, 2] = 10 * p["gen"][:, 8].sum()                         # PD at bus 5 ten times the capacity
    r = dc_opf(p)
    assert not r.success and r.objective == np.inf
    assert np.all(np.isnan(r.pg)) and np.all(np.isnan(r.lmp))


@pytest.mark.data("bukhsh")
def test_the_three_published_optima_of_case118mod_are_strict_local_minima():
    """Bukhsh et al. 2013, Table V: case118mod has three local solutions, published at 129625.03, 177984.32
    and 195695.54 (case118data_3solns). Each is a strict local minimum by the second-order test of
    `kkt_point` with the active set read at 1e-5: the first point holds one constraint to about 1e-5, which
    the default 1e-6 does not count as active (it then moves 0.015 p.u. and fails the sign test), and 1e-3
    counts one too many."""
    from gridnet.opf import kkt_point

    ppc = read_matpower_dict(BUKHSH / "case118mod.m")
    for sol, value in zip(published_solutions("case118data_3solns.csv"), [129625.03, 177984.32, 195695.54]):
        k = kkt_point(ppc, _start(sol), active_tol=1e-5)
        assert k.residual < 1e-8 and k.moved < 1e-4
        assert k.objective == pytest.approx(value, abs=5e-2)
        assert k.is_strict_minimum


def test_a_bound_implied_by_the_others_is_released_and_the_point_certified():
    """A bus without load at the end of a line takes the voltage of its neighbor. With the neighbor's upper
    limit binding (losses push the voltages up) the leaf sits at the same limit, and fixing both makes the
    two balance rows of the leaf depend on one angle alone: the active gradients are dependent (LICQ fails),
    the Newton matrix is singular and the multipliers are not unique. `kkt_point` releases such a bound; a
    strict local minimum without it that satisfies it is one with it, since dropping a constraint only
    enlarges the feasible set (Nocedal & Wright 1999, Def. 12.1 and Thm. 12.6 on the reduced problem)."""
    from gridnet.opf import ac_opf_scipy, kkt_point

    p = {"baseMVA": BASE,
         "bus": np.array([[1, 3, 0, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9],
                          [2, 1, 100, 20, 0, 0, 1, 1, 0, 100, 1, 1.0, 0.9],
                          [3, 1, 0, 0, 0, 0, 1, 1, 0, 100, 1, 1.0, 0.9]], dtype=float),   # bus 3: no load, one line
         "gen": np.array([[1, 0, 0, 300, -300, 1, BASE, 1, 300, 0] + [0] * 11], dtype=float),
         "branch": np.array([[1, 2, 0.05, 0.1, 0, 0, 0, 0, 0, 0, 1, -360, 360],
                             [2, 3, 0.02, 0.05, 0, 0, 0, 0, 0, 0, 1, -360, 360]], dtype=float),
         "gencost": np.array([[2, 0, 0, 2, 10.0, 0]], dtype=float)}
    r = ac_opf_scipy(p)
    assert r.success and r.vm[1] == pytest.approx(1.0, abs=1e-5) and r.vm[2] == pytest.approx(1.0, abs=1e-5)
    k = kkt_point(p, {"vm": r.vm, "va_deg": r.va_deg, "pg": r.pg, "qg": r.qg}, active_tol=1e-5)
    assert k.licq and k.residual < 1e-8 and k.is_strict_minimum
    assert k.vm[2] <= 1.0 + 1e-9 and k.objective == pytest.approx(r.objective, abs=1e-3)


@pytest.mark.data("bukhsh")
def test_the_seven_published_optima_of_case300mod_are_strict_local_minima():
    """Bukhsh et al. 2013, Table V: case300mod has seven local solutions (case300data_7solns; buses numbered
    by position 1 to 300, generators by the bus numbers of the case). At every one bus 250, without load at
    the end of a line from bus 249, sits at the lower voltage limit 0.94 together with bus 249; the bound of
    bus 250 is implied and released (test above), and each point is then a strict local minimum. Until that
    release Newton's method reached a residual of 1e-8 in three steps, kept stepping on the singular matrix
    and left the basin (a recorded deviation). Newton's method moves each point by 0.016 to 0.043 p.u. to a
    strict local minimum 1.2 to 19.3 $/h (at most 5e-5 of the objective) below the printed value, and the
    seven minima stay distinct: the published points are feasible but not stationary to this accuracy
    (with Q_D = 0 instead of the file's -3 Mvar at bus 205, which they do not balance, the gaps shrink by
    0.3 only)."""
    from gridnet.opf import kkt_point

    ppc = read_matpower_dict(BUKHSH / "case300mod.m")
    printed = [float(line.split("=")[1]) for line in (BUKHSH.parent / "data" / "case300data_7solns.csv").read_text().splitlines()
               if line.startswith("Objective Value")]
    assert len(printed) == 7
    b250 = int(np.flatnonzero(ppc["bus"][:, 0] == 250)[0])
    found = []
    for sol, value in zip(published_solutions("case300data_7solns.csv"), printed):
        start = {"vm": sol["bus"][:, 1], "va_deg": sol["bus"][:, 2], "pg": sol["gen"][:, 1], "qg": sol["gen"][:, 2]}
        k = kkt_point(ppc, start, active_tol=1e-5)
        assert k.licq and k.residual < 1e-8 and k.is_strict_minimum
        assert k.vm[b250] == pytest.approx(0.94, abs=1e-9)
        assert 0 < value - k.objective < 5e-5 * value and k.moved < 0.05
        found.append(k.objective)
    assert np.min(np.diff(np.sort(found))) > 10.0                       # seven distinct minima (closest 15.7 apart)


def test_a_case_without_a_reference_bus_is_refused():
    pytest.importorskip("cvxpy")
    from gridnet.opf import ac_opf_scipy, dc_opf, relaxation

    p = triangle(); p["bus"][0, 1] = 2
    for f in (dc_opf, ac_opf_scipy, relaxation):
        with pytest.raises(ValueError, match="reference"):
            f(p)


def test_dc_opf_holds_the_reference_angle_of_the_case_and_marks_buses_out_of_service():
    """MATPOWER fixes the reference angle at the case's VA (manual eq. 6.32), not at zero; the other angles
    move by the same constant and the prices do not. A bus out of service has no angle and no price (NaN)."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import dc_opf

    p = triangle()
    r0 = dc_opf(p)
    p["bus"][0, 8] = 10.0                                                  # VA of the reference bus, degrees
    r = dc_opf(p)
    np.testing.assert_allclose(r.theta - r0.theta, np.radians(10.0), atol=1e-9)
    np.testing.assert_allclose(r.lmp, r0.lmp, atol=1e-6)
    q = triangle()
    q["bus"] = np.vstack([q["bus"], [4, 4, 0, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9]])
    rq = dc_opf(q)
    assert np.isnan(rq.theta[3]) and np.isnan(rq.lmp[3])


def test_ac_opf_scipy_reports_the_solver_status_and_the_largest_violation():
    """`ac_opf_scipy` keeps scipy's message and counts every constraint in `max_violation` (balance, bounds,
    flow limits); `success` requires it below 1e-6 and first-order optimality. A run cut off by `maxiter`
    says so in its status and does not succeed."""
    from gridnet.opf import ac_opf_scipy

    p = two_bus(rating=1e4)
    r = ac_opf_scipy(p)
    assert r.success and r.max_violation < 1e-6 and r.status
    short = ac_opf_scipy(p, maxiter=2)
    assert not short.success and "maximum" in short.status.lower()


@pytest.mark.data("matpower")
def test_ac_opf_scipy_judges_optimality_relative_to_the_multipliers():
    """First-order optimality is read relative to the multipliers, the gradient condition of Wang, Murillo-Sanchez,
    Zimmerman & Thomas 2007, Fig. 5: gcond = |grad_x L|_inf / (1 + max(|lambda|_inf, |mu|_inf)), below PIPS's
    default gradtol 1e-6 (pypower/pips.py; the paper leaves the tolerance open). On case39 with exact Hessians trust-constr stops on the step size at
    PYPOWER's optimum (objective 5e-9 relative) with |grad L|_inf 1.6e-5 and multipliers of 1.4e3; an
    absolute 1e-5 called that a failure, and with BFGS Hessians the same case passed or failed by run."""
    from gridnet.opf import ac_opf, ac_opf_scipy

    p = read_matpower_dict(CASES / "case39.m")
    copy = lambda: {k: (v.copy() if hasattr(v, "copy") else v) for k, v in p.items()}
    ref, ours = ac_opf(copy()), ac_opf_scipy(copy(), hessian="exact")
    assert ours.success
    assert ours.objective == pytest.approx(ref.objective, rel=1e-6)


def test_the_gradient_condition_is_relative_to_the_multipliers():
    """The numbers of the run on case39 that the test above was written for: |grad L|_inf 1.6e-5 with
    multipliers of 1.4e3 passes PIPS's gradtol 1e-6, the same gradient without multipliers does not. Where
    trust-constr stops depends on the last digits of the linear algebra library (after an update of the
    operating system it ended the same case at 1.4e-8, 2026-12-05), so the criterion is tested on its own."""
    from gridnet.opf import _gradient_condition

    assert _gradient_condition(1.6e-5, 1.4e3) == pytest.approx(1.6e-5 / 1401.0)
    assert _gradient_condition(1.6e-5, 1.4e3) < 1e-6 < _gradient_condition(1.6e-5, 0.0)


def test_multistart_records_a_failed_run_and_goes_on(monkeypatch):
    """An exception inside one run marks that start as failed (None, with its message) instead of ending the
    whole multistart; `distinct` holds the distinct objective values of the first-order points found."""
    from gridnet import opf

    real = opf.ac_opf_scipy
    calls = {"n": 0}

    def flaky(ppc, start=None, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("a start the solver refuses")
        return real(ppc, start, **kw)

    monkeypatch.setattr(opf, "ac_opf_scipy", flaky)
    ms = opf.ac_opf_multistart(two_bus(rating=1e4), n_starts=3, seed=0)
    assert len(ms.objectives) == 4 and ms.objectives[1] is None
    assert "refuses" in ms.errors[1] and len(ms.distinct) >= 1


@pytest.mark.data("matpower")
def test_ac_opf_refuses_a_case_without_a_rated_branch_by_name():
    """PYPOWER's interior-point solver fails on a case with no rated branch (case14) with an opaque error from
    stacking an empty flow-limit block; `ac_opf` says what it is and points to `ac_opf_scipy`, which solves it."""
    from gridnet.opf import ac_opf, ac_opf_scipy

    p = read_matpower_dict(CASES / "case14.m")
    with pytest.raises(ValueError, match="rated branch"):
        ac_opf(p)
    assert ac_opf_scipy(p).success


def test_relaxation_reports_the_bound_violation_of_the_recovered_voltage():
    """On two buses the relaxation is exact (rank one); the recovered voltage meets the voltage bounds, the
    generator limits and the rating to the solver's tolerance, which `bound_violation` reports in per unit.
    A bus out of service has no injection (NaN)."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import relaxation

    p = two_bus()
    r = relaxation(p)
    assert r.rank == 1 and r.bound_violation < 1e-6
    q = triangle()
    q["bus"] = np.vstack([q["bus"], [4, 4, 0, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9]])
    rq = relaxation(q)
    assert np.isnan(rq.pg[3]) and np.isfinite(rq.pg[:3]).all()


def test_ac_opf_scipy_marks_buses_out_of_service():
    """`ac_opf_scipy` returns NaN magnitude and angle at a bus out of service, not 0."""
    from gridnet.opf import ac_opf_scipy

    q = triangle()
    q["bus"] = np.vstack([q["bus"], [4, 4, 0, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9]])
    r = ac_opf_scipy(q)
    assert r.success and np.isnan(r.vm[3]) and np.isnan(r.va_deg[3]) and np.isfinite(r.vm[:3]).all()


def test_dc_opf_returns_no_dispatch_when_the_solver_gives_up():
    """case30 without ratings and the load one millionth above the generating capacity: Clarabel ends at its
    iteration limit (cvxpy's status user_limit) and leaves its last iterate in the variables, a dispatch of
    1e153 MW that `dc_opf` returned with success False (audit of 2026-11-29, O4). A result that is not a solution
    carries no dispatch and no prices, whatever status ended the solve; the objective is +inf for a problem
    reported infeasible and nan otherwise."""
    pytest.importorskip("cvxpy")
    from gridnet.opf import dc_opf

    p = {k: (np.array(v, dtype=float) if k != "baseMVA" else v) for k, v in read_matpower_dict(CASES / "case30.m").items() if v is not None}
    p["branch"][:, 5] = 0.0                                             # RATE_A: no line limits
    for eps in (1e-6, 1e-4, 1e-2):
        q = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in p.items()}
        q["bus"][:, 2] *= (1 + eps) * q["gen"][:, 8].sum() / q["bus"][:, 2].sum()   # PD against PMAX
        r = dc_opf(q)
        assert not r.success
        assert np.all(np.isnan(r.pg)) and np.all(np.isnan(r.lmp)) and np.all(np.isnan(r.flow))
        assert r.objective == np.inf or np.isnan(r.objective)


@pytest.mark.data("bukhsh")
def test_the_verdict_of_kkt_point_does_not_depend_on_the_unit_of_the_cost():
    """Multiplying every cost coefficient by a constant moves no optimum; it multiplies the objective and the
    multipliers. The residual of the stationarity condition and the multipliers were tested against absolute
    thresholds (1e-8, 1e-7), so that the published optima of case9mod were refused with the cost times 1e3 and
    those of case39mod2 with the cost times 1e-6 (audit of 2026-11-29, O2). The tests are relative to the largest
    multiplier now, as the optimality test of `ac_opf_scipy` is."""
    from gridnet.opf import kkt_point

    for name, csv in (("case9mod", "case9data_4solns.csv"), ("case39mod2", "case39data_16solns_linear.csv")):
        ppc = read_matpower_dict(BUKHSH / f"{name}.m")
        starts = [_start(sol) for sol in published_solutions(csv)]
        plain = [kkt_point(ppc, s, active_tol=1e-5) for s in starts]
        assert sum(k.is_strict_minimum for k in plain) >= 4
        for factor in (1e-6, 1e-3, 1e3, 1e6):
            scaled = dict(ppc)
            scaled["gencost"] = np.array(ppc["gencost"], dtype=float)
            scaled["gencost"][:, 4:] *= factor
            for s, k in zip(starts, plain):
                if not k.is_strict_minimum:
                    continue
                ks = kkt_point(scaled, s, active_tol=1e-5)
                assert ks.is_strict_minimum, (name, factor, ks.residual, ks.min_multiplier, ks.multipliers_ok)
                assert ks.objective == pytest.approx(factor * k.objective, rel=1e-9)


def test_the_released_bound_is_the_one_that_does_not_bind():
    """The three buses of the test above with a small load at the leaf. The leaf then sits a little below the
    limit of its neighbor, so it is the neighbor's bound that binds; read at 1e-5 both count as active and the
    gradients are dependent as before. The loop released the bound whose column carries most of the dependency,
    the neighbor's: the leaf was held at the limit, the neighbor ended above its own, and a strict minimum was
    refused (audit of 2026-11-29, O3). Released is the bound farther from its limit in the start."""
    from gridnet.opf import ac_opf_scipy, kkt_point

    for load in (1e-5, 1e-4, 1e-3, 1e-2):                               # MW at the leaf
        p = {"baseMVA": BASE,
             "bus": np.array([[1, 3, 0, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9],
                              [2, 1, 100, 20, 0, 0, 1, 1, 0, 100, 1, 1.0, 0.9],
                              [3, 1, load, 0, 0, 0, 1, 1, 0, 100, 1, 1.0, 0.9]], dtype=float),
             "gen": np.array([[1, 0, 0, 300, -300, 1, BASE, 1, 300, 0] + [0] * 11], dtype=float),
             "branch": np.array([[1, 2, 0.05, 0.1, 0, 0, 0, 0, 0, 0, 1, -360, 360],
                                 [2, 3, 0.02, 0.05, 0, 0, 0, 0, 0, 0, 1, -360, 360]], dtype=float),
             "gencost": np.array([[2, 0, 0, 2, 10.0, 0]], dtype=float)}
        r = ac_opf_scipy(p)
        k = kkt_point(p, {"vm": r.vm, "va_deg": r.va_deg, "pg": r.pg, "qg": r.qg}, active_tol=1e-5)
        assert k.is_strict_minimum, (load, k.multipliers_ok, k.vm - 1.0)
        assert k.vm[1] == 1.0 and 0 < 1.0 - k.vm[2] < 1e-5              # the neighbor at its limit, the leaf just below
        # the solver's point lies a little inside the bound; where the two objectives agree in every digit
        # but the last ones (5e-13 apart at one load after an update of the operating system, 2026-12-05)
        # their order is that of the rounding
        assert r.objective - 1e-3 < k.objective <= r.objective + 1e-9 * abs(r.objective)


@pytest.mark.data("bukhsh")
def test_a_successful_run_of_ac_opf_scipy_has_brought_the_barrier_down():
    """scipy's trust-constr solves a sequence of barrier problems, and its gradient test ended a run at a
    stationary point of the current one, whatever the barrier parameter: feasible, with a gradient condition of
    1e-12, and every active limit a little short of its bound. Such runs counted as successful with objectives up
    to 0.02 dollars per hour above the optimum, and a run cut off by `maxiter` could pass at any barrier parameter
    (audit of 2026-11-29, O1; PIPS tests complementarity besides the gradient, Wang et al. 2007, Fig. 5). Now only
    the step-size test ends a run, which waits for the barrier parameter, and `success` requires it to be small:
    a successful run agrees with the point polished by `kkt_point` to 1e-5 dollars per hour, and a run stopped
    early is not successful."""
    from gridnet.opf import ac_opf_scipy, kkt_point

    for name in ("WB5", "case9mod"):
        ppc = read_matpower_dict(BUKHSH / f"{name}.m")
        r = ac_opf_scipy(ppc)
        k = kkt_point(ppc, {"vm": r.vm, "va_deg": r.va_deg, "pg": r.pg, "qg": r.qg}, active_tol=1e-5)
        assert r.success and k.is_strict_minimum
        assert r.barrier < 1e-7
        assert abs(r.objective - k.objective) < 1e-5, (name, r.objective - k.objective)
    early = ac_opf_scipy(read_matpower_dict(BUKHSH / "case9mod.m"), maxiter=20)
    assert not early.success and early.barrier > 1e-7
