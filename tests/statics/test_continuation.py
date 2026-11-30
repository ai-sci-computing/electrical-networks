"""Tests for gridnet.continuation: the continuation power flow and the fold (point of collapse).

References: Ajjarapu & Christy 1992, the continuation power flow (tangent predictor,
local parameterization, corrector, choice of the continuation parameter); Canizares &
Alvarado 1993, the point-of-collapse method (the fold as the solution of the flow
equations together with a null vector of the Jacobian); MATPOWER manual 8.0, chapter 5,
for PYPOWER's runcpf as the independent implementation.

Closed form (derived here): two buses, reference at 1 p.u., load lambda (p + jq) through
a reactance x. With u = |V_2|^2 the balance is u^2 - (1 - 2 lambda q x) u
+ x^2 lambda^2 (p^2 + q^2) = 0 (test_powerflow), whose discriminant vanishes at
4 x^2 p^2 lambda^2 + 4 q x lambda - 1 = 0, so the nose is at
lambda_max = (sqrt(p^2 + q^2) - q) / (2 x p^2), with |V_2|^2 = (1 - 2 lambda_max q x)/2
there; for q = 0 this is the textbook P_max = 1/(2x).
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gridnet.continuation import continuation, fold_point, scaled
from gridnet.network import Network, read_matpower_case
from gridnet.powerflow import newton_raphson

CASES = Path(__file__).resolve().parents[2] / "data" / "matpower"


def two_bus(p, q, x=0.1):
    return Network(
        base_mva=100.0, bus_id=np.array([1, 2]), bus_type=np.array([3, 1]),
        pd=np.array([0.0, p]), qd=np.array([0.0, q]), gs=np.zeros(2), bs=np.zeros(2),
        from_bus=np.array([0]), to_bus=np.array([1]), r=np.array([0.0]), x=np.array([x]), b=np.array([0.0]),
        tap=np.ones(1), shift=np.zeros(1), status=np.ones(1, dtype=int), rate_a=np.zeros(1),
    )


def two_bus_nose(p, q, x):
    lam = (np.sqrt(p**2 + q**2) - q) / (2 * x * p**2)
    u = (1 - 2 * lam * q * x) / 2
    return lam, np.sqrt(u)


def case14():
    net = read_matpower_case(CASES / "case14.m")
    vset = np.ones(net.n_bus)
    vset[[0, 1, 2, 5, 7]] = [1.06, 1.045, 1.01, 1.07, 1.09]
    return net, vset


def test_two_bus_nose_in_closed_form():
    p, q, x = 0.4, 0.2, 0.1
    lam_max, v_nose = two_bus_nose(p, q, x)
    res = continuation(two_bus(p, q, x), lam_start=1.0, step=0.5, max_steps=400)
    assert res.lam.max() == pytest.approx(lam_max, abs=1e-2)      # the tracing's resolution; the fold is exact
    assert res.vm[res.nose, 1] == pytest.approx(v_nose, abs=2e-2)
    fold = fold_point(two_bus(p, q, x), lam0=res.lam[res.nose], vm0=res.vm[res.nose], va0=res.va[res.nose])
    assert fold.converged
    assert fold.lam == pytest.approx(lam_max, abs=1e-8)
    assert fold.vm[1] == pytest.approx(v_nose, abs=1e-8)


def test_unity_power_factor_gives_half_over_x():
    """P_max = 1/(2x) for a pure active load at unit sending voltage."""
    p, q, x = 1.0, 0.0, 0.25
    fold = fold_point(two_bus(p, q, x), lam0=1.0)
    assert fold.converged
    assert fold.lam * p == pytest.approx(1 / (2 * x), abs=1e-8)


@pytest.mark.parametrize("q, high, low", [
    (5.0, (1.024, -37.30, 17.03, 0.059), (0.671, -66.70, -39.87, -0.025)),
    (4.0, (0.956, -40.10, 12.41, 0.081), (0.706, -60.30, -20.96, -0.048)),
])
def test_vq_sensitivity_against_kundur_example_14_3(q, high, low):
    """Kundur 1994, Example 14.3, Table E14.1: the two-bus system of his eq. (E14.1), bus 1 at 1.0 per unit, 1,500 MW
    drawn at bus 2 and Q injected there; for each solution of the pair the magnitude, the angle in degrees, the
    eigenvalue of the reduced Jacobian J_R = J_QV - J_Qtheta J_Ptheta^-1 J_PV (eqs. 14.8-14.10, one by one here) and
    the V-Q sensitivity 1/J_R, from gridnet's power-flow Jacobian (manual eq. 4.4). The rows at 306 and 305.9 MVAr lie
    beyond the bottom of the curve that the printed admittances give, 306.03 MVAr (a recorded deviation)."""
    from scipy.optimize import fsolve

    from gridnet.powerflow import jacobian

    y11, y12 = 2.142 - 22.897j, -2.142 + 24.973j                     # his eq. (E14.1), per unit on 100 MVA
    Y = np.array([[y11, y12], [y12, y11]])

    def voltages(x):
        return np.array([1.0, x[1] * np.exp(1j * x[0])])

    def mismatch(x):
        V = voltages(x)
        s = V[1] * np.conj(Y[1] @ V)
        return [s.real + 15.0, s.imag - q]

    for (vm, deg, lam, dvdq), v0 in ((high, 1.0), (low, 0.6)):
        x = fsolve(mismatch, [-0.7, v0], xtol=1e-12)
        assert np.max(np.abs(mismatch(x))) < 1e-10
        J = jacobian(Y, voltages(x), np.array([1]), np.array([1]))
        J = np.asarray(J.todense() if hasattr(J, "todense") else J)
        jr = J[1, 1] - J[1, 0] * J[0, 1] / J[0, 0]
        assert x[1] == pytest.approx(vm, abs=6e-4)                      # his three digits
        assert np.degrees(x[0]) == pytest.approx(deg, abs=0.05)         # 37.32 against 37.30 the most
        assert jr == pytest.approx(lam, abs=0.02)
        assert 1 / jr == pytest.approx(dvdq, abs=6e-4)


@pytest.mark.data("matpower")
def test_continuation_points_are_power_flow_solutions():
    """Every corrected point on the upper branch is the Newton solution of the network
    with its loads and generation scaled by lambda."""
    net, vset = case14()
    res = continuation(net, vset=vset, lam_start=1.0, step=0.2, max_steps=200)
    assert res.nose > 3
    for k in range(0, res.nose, max(1, res.nose // 5)):
        sol = newton_raphson(scaled(net, res.lam[k]), vset=vset, vm0=res.vm[k], va0=res.va[k], tol=1e-12)
        assert sol.converged and sol.iterations <= 2
        np.testing.assert_allclose(sol.vm, res.vm[k], atol=1e-8)
        np.testing.assert_allclose(sol.va, res.va[k], atol=1e-8)


@pytest.mark.data("matpower")
def test_jacobian_is_singular_at_the_fold_and_not_before():
    net, vset = case14()
    res = continuation(net, vset=vset, lam_start=1.0, step=0.2, max_steps=200)
    assert res.sigma_min[0] > 1e-2
    fold = fold_point(net, vset=vset, lam0=res.lam[res.nose], vm0=res.vm[res.nose], va0=res.va[res.nose])
    assert fold.converged
    assert fold.sigma_min < 1e-7
    assert abs(fold.lam - res.lam.max()) < 2e-2
    # the count is of Newton steps, and a run that converges on its last allowed step says so:
    # allowed one step fewer, Newton has not yet reached the point
    k = fold.iterations
    again = fold_point(net, vset=vset, lam0=res.lam[res.nose], vm0=res.vm[res.nose], va0=res.va[res.nose], max_iter=k)
    assert again.converged and again.iterations == k and again.lam == fold.lam
    short = fold_point(net, vset=vset, lam0=res.lam[res.nose], vm0=res.vm[res.nose], va0=res.va[res.nose], max_iter=k - 1)
    assert not short.converged and short.iterations == k - 1 and short.lam != fold.lam


def _shim_pypower_cpf(monkeypatch):
    """PYPOWER 5.1's continuation stacks a scalar and 1-D arrays with scipy.sparse.hstack,
    which newer scipy refuses. This replaces hstack in its two continuation modules by one
    that first shapes such blocks (a scalar to 1x1, a 1-D array to a column beside a
    matrix and to a row otherwise); the algorithm is untouched."""
    import pypower.cpf_corrector as corr
    import pypower.cpf_predictor as pred
    import scipy.sparse as sps

    def hstack(blocks, format=None, dtype=None):
        nrows = max((b.shape[0] for b in blocks if getattr(b, "ndim", 0) == 2), default=None)
        shaped = []
        for b in blocks:
            if np.isscalar(b):
                b = np.array([[b]])
            elif getattr(b, "ndim", 0) == 1:
                b = b.reshape(-1, 1) if (nrows is not None and len(b) == nrows and nrows > 1) else b.reshape(1, -1)
            shaped.append(sps.csr_matrix(b))
        return sps.hstack(shaped, format=format, dtype=dtype)

    monkeypatch.setattr(pred, "hstack", hstack)
    monkeypatch.setattr(corr, "hstack", hstack)


@pytest.mark.data("matpower")
def test_case14_nose_against_pypower(monkeypatch):
    """PYPOWER's runcpf interpolates from the base case to a target case, lambda_mp from 0;
    with the target at twice the loads and the non-reference generation, our lambda is
    1 + lambda_mp."""
    pypower = pytest.importorskip("pypower.api")
    _shim_pypower_cpf(monkeypatch)
    from gridnet.network import read_matpower_dict

    ppc = {k: (np.array(v, dtype=float) if k != "baseMVA" else v)
           for k, v in read_matpower_dict(CASES / "case14.m").items() if v is not None}
    target = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in ppc.items()}
    target["bus"][:, 2:4] *= 2.0                                   # PD, QD
    ref_bus = ppc["bus"][ppc["bus"][:, 1] == 3, 0][0]
    nonref = target["gen"][:, 0] != ref_bus
    target["gen"][nonref, 1] *= 2.0                                # PG
    opt = pypower.ppoption(VERBOSE=0, OUT_ALL=0, CPF_STOP_AT="NOSE", CPF_ADAPT_STEP=True,
                           CPF_STEP=0.05, CPF_STEP_MIN=1e-5, CPF_ERROR_TOL=1e-5, CPF_PARAMETERIZATION=3)
    res_mp, ok = pypower.runcpf(ppc, target, opt)
    assert ok
    net, vset = case14()
    fold = fold_point(net, vset=vset, lam0=1.0)
    assert fold.converged
    cpf = res_mp["cpf"]
    max_lam = float(cpf["max_lam"]) if "max_lam" in cpf else float(np.max(cpf["lam_c"]))
    assert fold.lam == pytest.approx(1.0 + max_lam, abs=1e-5)


def test_the_curve_continues_on_the_low_branch():
    """Past the nose the parameter switches and the curve comes back to lower lambda on
    the low-voltage branch; on two buses that branch is the low root of the quadratic."""
    p, q, x = 0.4, 0.2, 0.1
    res = continuation(two_bus(p, q, x), lam_start=1.0, step=0.5, max_steps=400, stop_lam=1.0)
    assert res.lam[-1] <= 1.05
    lam = res.lam[-1]
    a = 1 - 2 * lam * q * x
    u_lo = (a - np.sqrt(a**2 - 4 * x**2 * lam**2 * (p**2 + q**2))) / 2
    assert res.vm[-1, 1] ** 2 == pytest.approx(u_lo, abs=1e-6)
    assert res.vm[-1, 1] < res.vm[0, 1]


@pytest.mark.data("matpower")
def test_hessian_of_injections_against_finite_differences():
    """The exact second derivatives (Zimmerman TN2 eqs. 35 to 42) against central
    differences of J^T w on the fourteen-bus system."""
    from gridnet.admittance import bus_admittance
    from gridnet.powerflow import hessian_of_injections, jacobian

    net, vset = case14()
    sol = newton_raphson(net, vset=vset, tol=1e-12)
    Y = bus_admittance(net)
    pv = np.flatnonzero(net.bus_type == 2); pq = np.flatnonzero(net.bus_type == 1)
    pvpq = np.concatenate([pv, pq]); npvpq = len(pvpq)
    rng = np.random.default_rng(0)
    w = rng.standard_normal(npvpq + len(pq))
    w_p = np.zeros(net.n_bus); w_q = np.zeros(net.n_bus)
    w_p[pvpq] = w[:npvpq]; w_q[pq] = w[npvpq:]
    V = sol.vm * np.exp(1j * sol.va)
    H = hessian_of_injections(Y, V, w_p, w_q, pvpq, pq)

    def JTw(x):
        va = sol.va.copy(); vm = sol.vm.copy()
        va[pvpq] = x[:npvpq]; vm[pq] = x[npvpq:]
        Vx = vm * np.exp(1j * va)
        return jacobian(Y, Vx, pvpq, pq).T @ w

    x0 = np.concatenate([sol.va[pvpq], sol.vm[pq]])
    h = 1e-6
    D = np.empty_like(H)
    for i in range(len(x0)):
        e = np.zeros_like(x0); e[i] = h
        D[:, i] = (JTw(x0 + e) - JTw(x0 - e)) / (2 * h)
    np.testing.assert_allclose(H, D, atol=1e-6)
    np.testing.assert_allclose(H, H.T, atol=1e-10)


# -------------------------------------------------------------------------------------
# Sensitivity of the loading margin (Greene, Dobson & Alvarado 1997, eq. (7)): at the fold,
# w F_lambda dlambda* + w F_p dp = 0 for a parameter p, so dlambda*/dp = -(w F_p)/(w F_lambda).
# Here F = S(V) - lambda s_1, an unscaled extra injection p at bus i has F_p = -u_i, and a
# scaled demand P_i (a component of s_1 with the sign of a load) has F_p = +lambda u_i.
# Closed form (derived here): on two buses lambda_max = (sqrt(p^2 + q^2) - q) / (2 x p^2), so
#   d lambda_max / dq = (q / sqrt(p^2 + q^2) - 1) / (2 x p^2),
#   d lambda_max / dp = (p / sqrt(p^2 + q^2)) / (2 x p^2) - 2 (sqrt(p^2 + q^2) - q) / (2 x p^3).
# -------------------------------------------------------------------------------------


def test_margin_sensitivity_two_bus_closed_form():
    from gridnet.continuation import margin_sensitivity
    p, q, x = 1.0, 0.4, 0.1
    fold = fold_point(two_bus(p, q, x), lam0=0.5)
    assert fold.converged
    r = np.sqrt(p**2 + q**2)
    dq = (q / r - 1) / (2 * x * p**2)
    dp = (p / r) / (2 * x * p**2) - 2 * (r - q) / (2 * x * p**3)
    sens = margin_sensitivity(two_bus(p, q, x), fold)
    # sens.active[i], sens.reactive[i]: d lambda_max per unit of extra unscaled injection
    # (generation positive) at bus i; a scaled demand is minus lambda_max times that.
    assert sens.active[1] * (-fold.lam) == pytest.approx(dp, rel=1e-6)
    assert sens.reactive[1] * (-fold.lam) == pytest.approx(dq, rel=1e-6)
    assert np.isnan(sens.active[0]) and np.isnan(sens.reactive[0])   # the slack bus


@pytest.mark.data("matpower")
def test_margin_sensitivity_case14_against_finite_differences():
    from dataclasses import replace

    from gridnet.continuation import margin_sensitivity
    net, vset = case14()
    fold = fold_point(net, vset=vset, lam0=1.0)
    sens = margin_sensitivity(net, fold, vset=vset)
    h = 1e-3
    for bus in (13, 4):                                    # bus 14, a weak one, and bus 5
        for field, s in (("pd", sens.active), ("qd", sens.reactive)):
            lams = []
            for sign in (+1, -1):
                arr = getattr(net, field).copy(); arr[bus] += sign * h
                f = fold_point(replace(net, **{field: arr}), vset=vset, lam0=fold.lam - 0.2,
                               vm0=fold.vm, va0=fold.va)
                assert f.converged
                lams.append(f.lam)
            fd = (lams[0] - lams[1]) / (2 * h)              # d lambda_max / d (scaled demand)
            assert fd == pytest.approx(-fold.lam * s[bus], rel=2e-3)


@pytest.mark.data("matpower")
def test_added_load_lowers_the_margin_and_the_margin_in_megawatts():
    from gridnet.continuation import margin_sensitivity
    net, vset = case14()
    fold = fold_point(net, vset=vset, lam0=1.0)
    sens = margin_sensitivity(net, fold, vset=vset)
    pq = np.flatnonzero(net.bus_type == 1)
    assert np.all(sens.active[pq] > 0) and np.all(sens.reactive[pq] > 0)   # injecting raises the limit
    # the margin in MW is (lambda_max - 1) times the base demand; its sensitivity per MW of
    # extra injection is the base demand times the sensitivity of lambda_max
    assert sens.margin_mw == pytest.approx((fold.lam - 1) * net.pd.sum() * net.base_mva)
    assert sens.margin_per_mw_active[pq] == pytest.approx(sens.active[pq] * net.pd.sum())


def test_left_null_vector_is_the_normal_of_the_two_bus_boundary():
    """The left null vector at the fold is the normal of the bifurcation set in the space of the
    loads (Greene, Dobson & Alvarado 1997, the remark after eq. 5). For two buses the set is known
    in closed form: the quadratic in zeta = |V_2|^2 has real roots while its discriminant
    1 - 4 x Q - 4 x^2 P^2 is nonnegative, so the boundary is the parabola 4 x^2 P^2 + 4 x Q = 1 in
    the plane of the loads (P, Q), with the gradient (8 x^2 P, 4 x) as its normal. The equations
    are ordered active balance, reactive balance, so w must be parallel to (2 x P, 1) at the
    point where the loading ray meets the parabola."""
    for p, q, x in [(1.0, 0.5, 0.2), (1.0, 0.0, 0.25), (0.4, 0.2, 0.1), (1.0, -0.3, 0.2)]:
        fold = fold_point(two_bus(p, q, x), lam0=0.5)
        assert fold.converged
        P, Q = fold.lam * p, fold.lam * q
        assert 4 * x**2 * P**2 + 4 * x * Q == pytest.approx(1.0, abs=1e-8)      # the fold lies on the parabola
        normal = np.array([2 * x * P, 1.0])
        w = np.asarray(fold.w, dtype=float)
        assert w.shape == (2,)
        cross = w[0] * normal[1] - w[1] * normal[0]
        assert abs(cross) / (np.linalg.norm(w) * np.linalg.norm(normal)) < 1e-7


@pytest.mark.data("matpower")
@pytest.mark.parametrize("case", ["case30", "case57", "case118", "case300"])
def test_folds_of_larger_cases_against_pypower(case, monkeypatch):
    """As the case14 test, on four more cases with the generator setpoints of the case files and a
    single slack: PYPOWER's runcpf at an error tolerance of 1e-6 (its nose by adaptive steps) and
    `fold_point` (Newton on the extended system) agree within 1e-5 in lambda (5.7e-7 and less when
    measured on 2026-10-24); `fold_point` must report convergence."""
    pypower = pytest.importorskip("pypower.api")
    _shim_pypower_cpf(monkeypatch)
    from gridnet.network import read_matpower_dict

    ppc = {k: (np.array(v, dtype=float) if k != "baseMVA" else v)
           for k, v in read_matpower_dict(CASES / f"{case}.m").items() if v is not None}
    target = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in ppc.items()}
    target["bus"][:, 2:4] *= 2.0
    ref_bus = ppc["bus"][ppc["bus"][:, 1] == 3, 0][0]
    nonref = target["gen"][:, 0] != ref_bus
    target["gen"][nonref, 1] *= 2.0
    opt = pypower.ppoption(VERBOSE=0, OUT_ALL=0, CPF_STOP_AT="NOSE", CPF_ADAPT_STEP=True,
                           CPF_STEP=0.05, CPF_STEP_MIN=1e-6, CPF_ERROR_TOL=1e-6, CPF_PARAMETERIZATION=3)
    res_mp, ok = pypower.runcpf(ppc, target, opt)
    assert ok
    fold = fold_point(read_matpower_case(CASES / f"{case}.m"), lam0=1.0)
    assert fold.converged
    cpf = res_mp["cpf"]
    max_lam = float(cpf["max_lam"]) if "max_lam" in cpf else float(np.max(cpf["lam_c"]))
    assert fold.lam == pytest.approx(1.0 + max_lam, abs=1e-5), (fold.lam, 1.0 + max_lam)


# --- the curve in rectangular coordinates, through the points polar coordinates cannot pass -------

def three_bus():
    """Reference bus 0, a PV bus 1 holding 1.02 with 0.5 of generation, a PQ bus 2 with a load."""
    net = Network(
        base_mva=100.0, bus_id=np.array([1, 2, 3]), bus_type=np.array([3, 2, 1]),
        pd=np.array([0.0, 0.1, 0.6]), qd=np.array([0.0, 0.05, 0.2]), gs=np.zeros(3), bs=np.array([0.0, 0.0, 0.05]),
        from_bus=np.array([0, 1, 0]), to_bus=np.array([1, 2, 2]), r=np.array([0.01, 0.02, 0.015]), x=np.array([0.1, 0.2, 0.15]),
        b=np.array([0.0, 0.02, 0.0]), tap=np.array([1.0, 1.0, 0.98]), shift=np.zeros(3), status=np.ones(3, dtype=int), rate_a=np.zeros(3),
    )
    return replace(net, pg=np.array([0.0, 0.5, 0.0]), vg=np.array([1.0, 1.02, np.nan]))


def test_rectangular_residual_and_jacobian_against_finite_differences():
    """The equations in e and f with the balancing power and the loading as unknowns, their
    Jacobian checked column by column against central differences at a random point."""
    from gridnet.continuation import _RectangularSystem

    sysm = _RectangularSystem(three_bus(), None, np.array([0.5, 0.5, 0.0]), 0.1)
    rng = np.random.default_rng(1)
    z = np.concatenate([1 + 0.1 * rng.normal(size=3), 0.1 * rng.normal(size=3), [0.3, 0.8]])
    g, J = sysm.residual(z), sysm.jacobian(z)
    assert g.shape == (7,) and J.shape == (7, 8)
    h = 1e-6
    for k in range(8):
        dz = np.zeros(8); dz[k] = h
        fd = (sysm.residual(z + dz) - sysm.residual(z - dz)) / (2 * h)
        np.testing.assert_allclose(J[:, k], fd, atol=1e-7)


def test_rectangular_curve_of_two_buses_is_closed_with_two_folds():
    """Two buses in rectangular coordinates: |V_2|^2 = u solves the quadratic of the module
    docstring at every point; the curve rises to the nose of the closed form, comes down the
    low branch through V_2 = 0 at lambda = 0 (where polar coordinates stop), turns at the
    second root of the discriminant at negative loading and closes on the start, so the real
    solution set is one loop with two folds."""
    from gridnet.continuation import continuation_rectangular

    p, q, x = 0.4, 0.2, 0.1
    res = continuation_rectangular(two_bus(p, q, x), lam_start=1.0, step=0.3, max_steps=3000)
    assert res.closed
    u = res.e[:, 1] ** 2 + res.f[:, 1] ** 2
    np.testing.assert_allclose(u**2 - (1 - 2 * res.lam * q * x) * u + x**2 * res.lam**2 * (p**2 + q**2), 0.0, atol=1e-9)
    folds = sorted(lam for _, lam in res.folds)
    lam_plus, _ = two_bus_nose(p, q, x)
    lam_minus = (-np.sqrt(p**2 + q**2) - q) / (2 * x * p**2)
    np.testing.assert_allclose(folds, [lam_minus, lam_plus], rtol=1e-6)
    k = int(np.argmin(u))
    assert u[k] < 1e-3 and abs(res.lam[k]) < 0.5
    assert res.e[k - 1, 1] * res.e[k + 1, 1] < 0 or res.f[k - 1, 1] * res.f[k + 1, 1] < 0     # V_2 passes through zero
    # the two solutions at lambda = 1 are the two roots of the quadratic
    a = 1 - 2 * q * x
    roots = sorted((a - s * np.sqrt(a**2 - 4 * x**2 * (p**2 + q**2))) / 2 for s in (1, -1))
    found = sorted(c["e"][1] ** 2 + c["f"][1] ** 2 for c in res.crossings)
    np.testing.assert_allclose(found, roots, atol=1e-10)


@pytest.mark.data("matpower")
def test_rectangular_curve_of_case14_passes_four_of_the_thirty_real_solutions():
    """The component of the operating point of case14 (single slack, the model of the count
    of the real solutions in studies/statics/solution_set) continued in rectangular coordinates: it crosses lambda = 1 four times, at the
    operating point, the low-voltage solution and two solutions with bus 14 near zero, each a
    row of the certified real solutions, and closes on itself."""
    import csv

    from gridnet.continuation import continuation_rectangular

    net, vset = case14()
    res = continuation_rectangular(net, vset, share="single", lam_start=1.0, step=0.05, max_steps=20000)
    assert res.closed
    certified = CASES.parents[1] / "studies" / "statics" / "solution_set" / "results" / "ieee14_ac_solutions_real.csv"
    if not certified.exists():                                 # a result of the study, not part of the repository
        pytest.skip("the certified real solutions are written by studies/statics/solution_set (its Julia scripts); run that study first")
    rows = list(csv.DictReader(certified.read_text().splitlines()))
    sols = np.array([[float(r[f"e{i}"]) for i in range(2, 15)] + [float(r[f"f{i}"]) for i in range(2, 15)] for r in rows])
    hits = set()
    for c in res.crossings:
        v = np.concatenate([c["e"][1:], c["f"][1:]])
        d = np.abs(sols - v).max(axis=1)
        assert d.min() < 1e-8
        hits.add(int(np.argmin(d)))
    assert len(res.crossings) == 4 and len(hits) == 4
    assert min(np.hypot(res.e[:, 13], res.f[:, 13])) < 1e-2
    assert any(lam > 3 for _, lam in res.folds)


def test_a_network_with_two_or_no_reference_buses_is_refused():
    """One bus holds the angle. A second bus of type 3 was held at angle zero and magnitude one
    without a word (until 2026-10-24), and a network without one raised a
    bare IndexError; both are refused with a message naming the condition."""
    net = two_bus(0.4, 0.2)
    two = replace(net, bus_type=np.array([3, 3]))
    none = replace(net, bus_type=np.array([2, 1]))
    for bad in (two, none):
        with pytest.raises(ValueError, match="reference bus"):
            newton_raphson(bad)
        with pytest.raises(ValueError, match="reference bus"):
            continuation(bad, lam_start=1.0)


def test_fold_point_warns_when_it_does_not_converge():
    """An unconverged fold is returned with converged = False and a RuntimeWarning, not silently (code/02 first #14)."""
    with pytest.warns(RuntimeWarning, match="did not converge"):
        fold = fold_point(two_bus(0.4, 0.2), lam0=1.0, vm0=np.array([1.0, 1.0]), va0=np.zeros(2), max_iter=1)
    assert not fold.converged


def test_a_curve_starts_from_a_given_point_on_the_low_branch():
    """`continuation` takes the start of its first power flow (`vm0`, `va0`); from a point of the low-voltage
    branch it starts on that branch, which the flat start does not reach. `_nose_refined` restarts this way
    from the traced point next to the nose instead of from the flat start, where the basin is small."""
    p, q, x = 0.4, 0.2, 0.1
    net = two_bus(p, q, x)
    lam = 1.0
    a = 1 - 2 * lam * q * x
    u_lo = (a - np.sqrt(a**2 - 4 * x**2 * lam**2 * (p**2 + q**2))) / 2
    v = np.sqrt(u_lo)
    theta = -np.arcsin(lam * p * x / v)                              # P = |V_1||V_2| sin(theta_1 - theta_2) / x, |V_1| = 1
    res = continuation(net, lam_start=lam, step=0.05, max_steps=3, vm0=np.array([1.0, v]), va0=np.array([0.0, theta]))
    assert res.vm[0, 1] == pytest.approx(v, abs=1e-8)
    flat = continuation(net, lam_start=lam, step=0.05, max_steps=3)
    assert flat.vm[0, 1] > 0.8                                       # the flat start lands on the high branch


def test_rectangular_continuation_refuses_a_bus_typed_isolated():
    """A bus of type 4 has no branch in service and no equations. The rectangular system keeps the active balance
    of every bus, which for such a bus reads 0 = 0, and counted it among the buses that hold their voltage: the
    Jacobian was singular and the continuation ended in a LinAlgError (audit of 2026-11-29, L5). It is refused by
    name instead. The polar continuation leaves such a bus out and runs."""
    from gridnet.continuation import continuation_rectangular

    n = 4
    net = Network(base_mva=100.0, bus_id=np.arange(1, n + 1) * 10, bus_type=np.array([3, 2, 1, 4]), pd=np.array([0.0, 0.2, 0.9, 0.0]),
                  qd=np.array([0.0, 0.05, 0.3, 0.0]), gs=np.zeros(n), bs=np.zeros(n), vg=np.array([1.03, 1.02, np.nan, np.nan]),
                  pg=np.array([0.0, 0.6, 0.0, 0.0]), qg_min=np.full(n, np.nan), qg_max=np.full(n, np.nan),
                  from_bus=np.array([0, 1]), to_bus=np.array([1, 2]), r=np.array([0.01, 0.02]), x=np.array([0.1, 0.2]),
                  b=np.zeros(2), tap=np.ones(2), shift=np.zeros(2), rate_a=np.zeros(2), status=np.ones(2, dtype=int))
    with pytest.raises(ValueError, match=r"\[40\] typed isolated"):
        continuation_rectangular(net, share="single", lam_start=1.0, step=0.05, max_steps=50)
    assert continuation(net).lam.max() > 1.0
