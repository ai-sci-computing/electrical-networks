"""Tests for gridnet.limits: the power flow with a shared active balance and with the
reactive limits of the generators, and its continuation in the loading.

References: Van Cutsem & Vournas 1998, Sec. 6.5.4 (the single slack bus as the approximation
in which one generator compensates every change, against the sharing among the generators;
a generator at its reactive limit as a PQ bus); Avalos, Canizares, Milano & Conejo 2009,
eq. (13) (the generation P_G = P_Go + (lambda + K_G) P_S with the variable K_G of the
distributed slack bus) and Sec. III (the two ends of the curve, the saddle-node and the
limit-induced bifurcation); Dobson & Lu 1992 (the loss of the operating point at the moment
a generator reaches its reactive limit); MATPOWER manual 8.0, Sec. 4.1 and 5.5, for the
switching of a bus from PV to PQ at a limit; pandapower's runpp with enforce_q_lims and
distributed_slack as the independent implementation.

Closed form (derived here): two buses, a generator at bus 1 holding |V_1| = 1 with the
reactive limit Q_max, a load Lambda p at bus 2 with no reactive part, a reactance x between
them. While the generator holds, u = |V_2|^2 is the high root of u^2 - u + x^2 Lambda^2 p^2
= 0 and the generator supplies the reactive loss of the branch, Q_1 = x Lambda^2 p^2 / u.
Setting Q_1 = Q_max and eliminating Lambda gives u^2 - u + x Q_max u = 0, so u = 1 - x Q_max
and Lambda = sqrt(Q_max (1 - x Q_max) / x) / p at the limit (the high root needs
x Q_max <= 1/2). Beyond the limit the generator supplies Q_max and |V_1| is free: the
reactive balance of the branch, x Lambda^2 p^2 / u = Q_max, gives u = x Lambda^2 p^2 / Q_max
and |V_1|^2 = u + x Q_max, both growing with Lambda. The side with |V_1| <= 1, the one on
which a generator at its upper limit can be, is therefore the side of smaller Lambda: the
curve has a corner at the limit and the loading limit is the loading at which the limit is
reached, a limit-induced end in the terms of Avalos et al.
"""

import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gridnet.continuation import fold_point
from gridnet.limits import continuation_limited, limited_model, solve_limited
from gridnet.network import Network, from_ppc, read_matpower_dict

CASES = Path(__file__).resolve().parents[2] / "data" / "matpower"


def two_bus(p, q, x):
    return Network(
        base_mva=100.0, bus_id=np.array([1, 2]), bus_type=np.array([3, 1]),
        pd=np.array([0.0, p]), qd=np.array([0.0, q]), gs=np.zeros(2), bs=np.zeros(2),
        from_bus=np.array([0]), to_bus=np.array([1]), r=np.array([0.0]), x=np.array([x]), b=np.array([0.0]),
        tap=np.ones(1), shift=np.zeros(1), status=np.ones(1, dtype=int), rate_a=np.zeros(1),
    )


def case14():
    net = from_ppc(read_matpower_dict(CASES / "case14.m"))
    return net, net.vg.copy()


def no_limits(net):
    return np.full(net.n_bus, -np.inf), np.full(net.n_bus, np.inf)


def pandapower_case14(lam, enforce_q_lims, shares=None):
    pp = pytest.importorskip("pandapower")
    pn = pytest.importorskip("pandapower.networks")
    net = pn.case14()
    net.load[["p_mw", "q_mvar"]] *= lam
    net.gen["p_mw"] *= lam
    if shares is not None:
        net.ext_grid["slack_weight"] = shares[0]
        net.gen["slack_weight"] = shares[1]
    pp.runpp(net, enforce_q_lims=enforce_q_lims, distributed_slack=shares is not None,
             max_iteration=50, tolerance_mva=1e-9, numba=False)
    return net


@pytest.mark.data("matpower")
def test_the_reader_carries_the_limits_and_the_setpoints():
    net, vset = case14()
    gen = [0, 1, 2, 5, 7]
    np.testing.assert_allclose(vset[gen], [1.06, 1.045, 1.01, 1.07, 1.09])
    np.testing.assert_allclose(net.qg_max[gen] * net.base_mva, [10, 50, 40, 24, 24])
    np.testing.assert_allclose(net.qg_min[gen] * net.base_mva, [0, -40, 0, -6, -6])
    assert np.all(np.isnan(net.qg_max[[3, 4, 6, 8]]))


def test_two_bus_generator_limit_ends_the_curve_in_closed_form():
    p, x, qm = 1.0, 0.2, 0.5
    net = two_bus(p, 0.0, x)
    model = limited_model(net, vset=np.ones(2), qmin=np.array([-np.inf, np.nan]), qmax=np.array([qm, np.nan]))
    curve = continuation_limited(model, lam_start=0.1, step=0.1)
    lam_limit = np.sqrt(qm * (1 - x * qm) / x) / p
    assert curve.end == "limit"
    assert curve.lam_max == pytest.approx(lam_limit, abs=1e-9)
    event = curve.events[0]
    assert event["bus"] == 0 and event["kind"] == "upper limit reached"
    assert event["vm"][1] ** 2 == pytest.approx(1 - x * qm, abs=1e-9)
    # beyond the corner the curve runs back in the loading with the generator at its limit
    k = int(np.argmax(curve.lam))
    after = slice(k + 1, None)
    assert np.all(curve.lam[after] < lam_limit) and np.all(curve.status[after, 0] == 1)
    u = curve.vm[after, 1] ** 2
    np.testing.assert_allclose(u, x * curve.lam[after] ** 2 * p**2 / qm, atol=1e-9)
    np.testing.assert_allclose(curve.vm[after, 0] ** 2, u + x * qm, atol=1e-9)


def test_two_bus_with_a_limit_out_of_reach_ends_at_the_fold():
    p, x = 1.0, 0.2
    net = two_bus(p, 0.0, x)
    model = limited_model(net, vset=np.ones(2), qmin=np.array([-np.inf, np.nan]), qmax=np.array([5.0, np.nan]))
    curve = continuation_limited(model, lam_start=0.1, step=0.1)
    assert curve.end == "fold"
    assert curve.lam_max == pytest.approx(1 / (2 * x), abs=1e-8)
    assert len(curve.events) == 0


def test_margin_in_megawatts_only_for_the_default_loading():
    """The margin in MW is (Lambda - 1) times the base demand only for the default loading, in
    which every demand and generation is scaled from Lambda = 1; for a direction of one's own
    the base and the demand added per unit of Lambda are not known to the model."""
    from gridnet.limits import limit_sensitivity
    p, x = 1.0, 0.2
    net = two_bus(p, 0.0, x)
    free = {"vset": np.ones(2), "qmin": np.array([-np.inf, np.nan]), "qmax": np.array([np.inf, np.nan])}
    default = limit_sensitivity(m := limited_model(net, **free), continuation_limited(m, lam_start=0.5, step=0.1))
    assert default.margin_mw == pytest.approx((1 / (2 * x) - 1) * p * net.base_mva, abs=1e-6)
    own = limited_model(net, direction=(np.zeros(2), np.array([0.0, -p]), np.zeros(2), np.zeros(2)), **free)
    sens = limit_sensitivity(own, continuation_limited(own, lam_start=0.5, step=0.1))
    np.testing.assert_allclose(sens.active, default.active, atol=1e-9)
    assert np.isnan(sens.margin_mw) and np.all(np.isnan(sens.per_mw_active)) and np.all(np.isnan(sens.per_mw_reactive))


@pytest.mark.parametrize("qm, step", [(3.0, 0.1), (3.0, 0.3), (3.0, 1.0), (2.6, 0.1), (2.51, 0.1), (2.51, 0.6)])
def test_a_fold_and_a_limit_in_the_same_step_are_both_found(qm, step):
    """The generator holds |V_1| = 1 up to Q_max > 1/(2x), which it needs only past the nose:
    the fold at Lambda = 1/(2x) (where Q_1 = x Lambda^2 p^2 / u = 1/(2x) with u = 1/2) comes
    first, and the limit is reached on the low branch, u = 1 - x Q_max < 1/2, at the loading
    Lambda = sqrt(Q_max (1 - x Q_max) / x) / p below the fold (the closed form of the module
    docstring). A step that passes the fold and then crosses the limit must report both."""
    p, x = 1.0, 0.2
    net = two_bus(p, 0.0, x)
    model = limited_model(net, vset=np.ones(2), qmin=np.array([-np.inf, np.nan]), qmax=np.array([qm, np.nan]))
    curve = continuation_limited(model, lam_start=0.1, step=step)
    assert curve.turns[0]["kind"] == "fold" and curve.turns[0]["extremum"] == "max"
    assert curve.end == "fold" and curve.first == "fold"
    assert curve.lam_max == pytest.approx(1 / (2 * x), abs=1e-8)
    event = curve.events[0]
    assert event["kind"] == "upper limit reached" and not event["rising_before"]
    assert event["lam"] == pytest.approx(np.sqrt(qm * (1 - x * qm) / x) / p, abs=1e-8)
    assert event["vm"][1] ** 2 == pytest.approx(1 - x * qm, abs=1e-8)


@pytest.mark.data("matpower")
def test_without_limits_and_with_a_single_slack_it_is_the_continuation():
    net, vset = case14()
    qmin, qmax = no_limits(net)
    model = limited_model(net, vset=vset, qmin=qmin, qmax=qmax, share="single")
    curve = continuation_limited(model, lam_start=1.0, step=0.1)
    fold = fold_point(net, vset=vset, lam0=4.0)
    assert fold.converged
    assert curve.end == "fold" and len(curve.events) == 0
    assert curve.lam_max == pytest.approx(fold.lam, abs=1e-7)
    k = int(np.argmax(curve.lam))
    np.testing.assert_allclose(curve.vm[k], fold.vm, atol=1e-5)


@pytest.mark.data("matpower")
def test_limits_at_fixed_loading_against_pandapower():
    """Limits at the four voltage-holding generators, none at the slack, which pandapower
    never limits; a single slack."""
    net, vset = case14()
    qmin, qmax = net.qg_min.copy(), net.qg_max.copy()
    qmin[0], qmax[0] = -np.inf, np.inf
    model = limited_model(net, vset=vset, qmin=qmin, qmax=qmax, share="single")
    for lam in (1.0, 1.2, 1.5, 1.7):
        ours = solve_limited(model, lam)
        ref = pandapower_case14(lam, enforce_q_lims=True)
        assert ours.converged
        np.testing.assert_allclose(ours.vm, ref.res_bus.vm_pu.values, atol=1e-7)
        np.testing.assert_allclose(np.degrees(ours.va), ref.res_bus.va_degree.values, atol=1e-5)
        np.testing.assert_allclose(ours.qgen[[1, 2, 5, 7]] * net.base_mva, ref.res_gen.q_mvar.values, atol=1e-5)


@pytest.mark.data("matpower")
def test_shared_balance_against_pandapower():
    """pandapower's external grid has no scheduled output: it shares the whole of what the
    other generators leave uncovered. The same model here is the case with the schedule
    of bus 1 set to zero (with the schedule of 232.4 MW kept, the dispatch differs, 232.4
    and 40.0 MW against pandapower's 172.3 and 97.4 at the base loading, and the states
    differ by 1.7 degrees)."""
    net, vset = case14()
    net = replace(net, pg=np.where(np.arange(net.n_bus) == 0, 0.0, net.pg))
    qmin, qmax = no_limits(net)
    share = np.zeros(net.n_bus)
    share[[0, 1]] = [0.75, 0.25]
    model = limited_model(net, vset=vset, qmin=qmin, qmax=qmax, share=share)
    for lam in (1.0, 2.0):
        ours = solve_limited(model, lam)
        ref = pandapower_case14(lam, enforce_q_lims=False, shares=(0.75, np.array([0.25, 0.0, 0.0, 0.0])))
        assert ours.converged
        np.testing.assert_allclose(ours.vm, ref.res_bus.vm_pu.values, atol=1e-7)
        np.testing.assert_allclose(np.degrees(ours.va), ref.res_bus.va_degree.values, atol=1e-5)
        # the two balancing generators: scheduled output plus their share of the mismatch
        pg = lam * net.pg[[0, 1]] + ours.kappa * share[[0, 1]]
        np.testing.assert_allclose(pg * net.base_mva, [ref.res_ext_grid.p_mw.values[0], ref.res_gen.p_mw.values[0]], atol=1e-5)


@pytest.mark.data("matpower")
@pytest.mark.parametrize("case, share", [("case14", "single"), ("case14", "generation"), ("case118", "single"), ("case118", "generation"),
                                         ("case300", "single"), ("case300", "generation")])
def test_every_point_of_the_curve_is_a_consistent_solution(case, share):
    """Holding generators inside their limits, generators at the upper limit at or below
    their setpoint, at the lower limit at or above it (the complementarity of Avalos et
    al.), and the balance satisfied; on case14, case118 and case300, with a single slack and with the
    balance shared in proportion to the generation."""
    net = from_ppc(read_matpower_dict(CASES / f"{case}.m"))
    model = limited_model(net, vset=net.vg.copy(), share=share)
    curve = continuation_limited(model, lam_start=1.0, step=0.05)
    gen = model.gen
    tol = 1e-7
    for k in range(len(curve.lam)):
        st, vm, qg = curve.status[k], curve.vm[k], curve.qgen[k]
        hold = gen & (st == 0)
        assert np.all(qg[hold] <= model.qmax[hold] + tol) and np.all(qg[hold] >= model.qmin[hold] - tol)
        np.testing.assert_allclose(vm[hold], model.vset[hold], atol=1e-12)
        up, low = gen & (st == 1), gen & (st == -1)
        np.testing.assert_allclose(qg[up], model.qmax[up], atol=tol)
        np.testing.assert_allclose(qg[low], model.qmin[low], atol=tol)
        assert np.all(vm[up] <= model.vset[up] + tol) and np.all(vm[low] >= model.vset[low] - tol)
        assert curve.residual[k] < 1e-9
    if (case, share) == ("case14", "single"):
        assert curve.lam_max < 4.06      # the limits bring the loading limit down


@pytest.mark.data("matpower")
def test_loading_limit_with_limits_against_pandapower():
    """Limits at the four generators and none at the slack: beyond our limit pandapower
    finds no solution, just below it it finds ours."""
    net, vset = case14()
    qmin, qmax = net.qg_min.copy(), net.qg_max.copy()
    qmin[0], qmax[0] = -np.inf, np.inf
    model = limited_model(net, vset=vset, qmin=qmin, qmax=qmax, share="single")
    curve = continuation_limited(model, lam_start=1.0, step=0.05)
    ref = pandapower_case14(curve.lam_max - 1e-3, enforce_q_lims=True)
    ours = solve_limited(model, curve.lam_max - 1e-3)
    np.testing.assert_allclose(ours.vm, ref.res_bus.vm_pu.values, atol=1e-6)
    from pandapower.powerflow import LoadflowNotConverged
    with pytest.raises(LoadflowNotConverged):
        pandapower_case14(curve.lam_max + 1e-2, enforce_q_lims=True)


@pytest.mark.data("matpower")
def test_limits_taken_literally_give_a_curve_that_turns_three_times():
    """With the limits of the case at all five generators the curve has a corner, falls,
    and rises again beyond the corner before it turns for good. The structure is what is
    tested: the base state has bus 1 at its lower limit, above its setpoint, since the
    case has it absorb 16.5 Mvar against a lower limit of zero; the first turn is a
    maximum at a limit; the second is a minimum where bus 1 comes back to its setpoint;
    the third is the largest loading on the curve. The numbers are those of this
    implementation (no independent tool limits the balancing generator in this way), and
    the consistency of every point is tested above."""
    net, vset = case14()
    model = limited_model(net, vset=vset, share="single")
    base = solve_limited(model, 1.0)
    assert base.converged and base.status[0] == -1 and base.vm[0] > vset[0]
    assert base.qgen[0] == pytest.approx(net.qg_min[0], abs=1e-9)
    curve = continuation_limited(model, lam_start=1.0, step=0.05)
    assert [u["extremum"] for u in curve.turns] == ["max", "min", "max"]
    assert [u["kind"] for u in curve.turns] == ["limit", "limit", "limit"]
    assert curve.first == "limit" and curve.end == "limit"
    assert curve.lam_first == pytest.approx(curve.turns[0]["lam"]) and curve.lam_max == pytest.approx(curve.turns[2]["lam"])
    assert curve.turns[1]["lam"] < curve.lam_first < curve.lam_max < 1.778
    assert curve.turns[1]["bus"] == 0 and curve.turns[2]["bus"] == 0
    # a different step finds the same turns
    fine = continuation_limited(model, lam_start=1.0, step=0.01)
    np.testing.assert_allclose([u["lam"] for u in fine.turns], [u["lam"] for u in curve.turns], atol=1e-8)


# --- the six-bus system of Avalos, Canizares, Milano & Conejo 2009 --------------------------
PSAT = Path(__file__).resolve().parents[2] / "data" / "psat" / "d_006_mdl.m"


def _psat_block(text, name):
    body = text.split(f"{name}.con = [")[1].split("];")[0].replace("...", "")
    return np.array([[float(v) for v in row.split()] for row in body.split(";") if row.strip()])


def six_bus(drop=None):
    """The six-bus system of Milano, Canizares & Invernizzi 2003 from the file PSAT
    distributes (d_006_mdl.m), which they extract from Sheble 1999, Sec. 4.5.4, Tables 4-13,
    4-15 and 4-16 (pp. 149-151; the line r, x, B/2 and the bids agree entry by entry): lines
    with r, x, b in columns 8 to 10, the slack at bus 2, voltage-holding generators at
    buses 1 and 3, loads at buses 4 to 6, the supply bids
    P_S and the demand bids P_D as the direction of the loading. The file agrees with the
    data of Milano et al., Appendix, Tables V and VI, entry by entry (PSAT stores the full
    line charging, the tables B/2); the tables give the bids in active power only, so the
    reactive part of the loading at the base power factor is a reading of theirs, not the
    file's reactive bid (half of that at bus 6)."""
    text = PSAT.read_text()
    line, sw, pv, pq = (_psat_block(text, k) for k in ("Line", "SW", "PV", "PQ"))
    supply, demand = _psat_block(text, "Supply"), _psat_block(text, "Demand")
    keep = [k for k in range(len(line)) if (int(line[k, 0]), int(line[k, 1])) != drop]
    line = line[keep]
    n = 6
    bus_type = np.ones(n, dtype=int); pd = np.zeros(n); qd = np.zeros(n); pg = np.zeros(n)
    bus_type[int(sw[0, 0]) - 1] = 3
    for row in pv:
        bus_type[int(row[0]) - 1] = 2; pg[int(row[0]) - 1] = row[3]
    for row in pq:
        pd[int(row[0]) - 1] = row[3]; qd[int(row[0]) - 1] = row[4]
    ps, pdir = np.zeros(n), np.zeros(n)
    for row in supply:
        ps[int(row[0]) - 1] = row[2]
    for row in demand:
        pdir[int(row[0]) - 1] = row[2]
    net = Network(
        base_mva=100.0, bus_id=np.arange(1, n + 1), bus_type=bus_type, pd=pd, qd=qd, gs=np.zeros(n), bs=np.zeros(n),
        from_bus=line[:, 0].astype(int) - 1, to_bus=line[:, 1].astype(int) - 1, r=line[:, 7], x=line[:, 8], b=line[:, 9],
        tap=np.ones(len(line)), shift=np.zeros(len(line)), status=np.ones(len(line), dtype=int), rate_a=np.zeros(len(line)), pg=pg)
    return net, ps, pdir


@pytest.mark.data("psat")
@pytest.mark.parametrize("drop, limited, lam, kind, vm, qg", [
    # Avalos et al. 2009, Table I, the columns of their optimization model (OPF-DM)
    (None, True, 4.4966, "limit", [1.0500, 1.0025, 1.0029, 0.8458, 0.8546, 0.8687], [1.5, 1.5, 1.5]),
    ((2, 4), True, 1.9046, "fold", [0.9648, 1.0500, 1.0500, 0.6027, 0.8586, 0.9465], [1.5, 0.9577, 1.4712]),
    (None, False, 11.1141, "fold", [1.0500, 1.0500, 1.0500, 0.5360, 0.7129, 0.7679], [3.1588, 6.2724, 3.5828]),
])
def test_the_three_limits_of_the_six_bus_system_of_avalos_et_al(drop, limited, lam, kind, vm, qg):
    """Their eq. (13): P_G = P_Go + (lambda + K_G) P_S, P_L = P_Lo + lambda P_D, Q_L = Q_Lo
    + lambda K_L P_D, setpoints 1.05 and reactive limits +-1.5 at the three generators
    (Sec. VI). Two readings of their data were settled by the numbers of their Table I:
    the loads grow at the power factor of the base load (K_L P_D = P_D Q_Lo / P_Lo; the
    reactive bid of bus 6 in PSAT's file, 0.0667, is half of that and gives 5.14 and
    11.19 for the first and third limit), and the base generation P_Go, with the slack's
    output from the base power flow, is that of the intact network also when line 2-4 is
    out (with the output recomputed for the outage the second limit is 1.8988). With
    these the three limits agree with their optimization model to 2e-4, closer than their
    own continuation does (4.5049, 1.9081, 11.1330), and the first ends at a limit, the
    other two at a fold, as they report."""
    from gridnet.powerflow import newton_raphson
    intact, ps, pdir = six_bus()
    net, _, _ = six_bus(drop)
    vset = np.where(net.bus_type > 1, 1.05, 1.0)
    pg0 = net.pg.copy()
    pg0[1] = newton_raphson(intact, vset=vset).pg_ref
    qdir = np.divide(pdir * net.qd, net.pd, out=np.zeros(6), where=net.pd > 0)
    q = 1.5 if limited else np.inf
    gens = net.bus_type > 1
    model = limited_model(net, vset=vset, qmin=np.where(gens, -q, np.nan), qmax=np.where(gens, q, np.nan),
                          share=ps, direction=(pg0 - net.pd, ps - pdir, -net.qd, -qdir))
    curve = continuation_limited(model, lam_start=0.0, step=0.1, stop_lam=0.0)
    assert curve.end == kind and curve.first == kind
    assert curve.lam_max == pytest.approx(lam, abs=3e-4)
    k = max((u for u in curve.turns if u["extremum"] == "max"), key=lambda u: u["lam"])["point"]
    np.testing.assert_allclose(curve.vm[k], vm, atol=2e-4)
    np.testing.assert_allclose(curve.qgen[k][:3], qg, atol=3e-4)


# --- the sensitivity of the loading limit ---------------------------------------------------
def _with_injection(model, bus, dp=0.0, dq=0.0):
    """The model with an extra injection at a bus that does not scale with the loading."""
    from dataclasses import replace as rep
    p0, q0 = model.p0.copy(), model.q0.copy()
    p0[bus] += dp; q0[bus] += dq
    return rep(model, p0=p0, q0=q0)


@pytest.mark.data("matpower")
def test_sensitivity_at_the_fold_is_that_of_the_single_slack_model():
    from gridnet.continuation import margin_sensitivity
    from gridnet.limits import limit_sensitivity
    net, vset = case14()
    qmin, qmax = no_limits(net)
    model = limited_model(net, vset=vset, qmin=qmin, qmax=qmax, share="single")
    curve = continuation_limited(model, lam_start=1.0, step=0.1)
    ours = limit_sensitivity(model, curve)
    fold = fold_point(net, vset=vset, lam0=4.0)
    ref = margin_sensitivity(net, fold, vset=vset)
    pvpq, pq = net.bus_type != 3, net.bus_type == 1
    np.testing.assert_allclose(ours.active[pvpq], ref.active[pvpq], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(ours.reactive[pq], ref.reactive[pq], rtol=1e-5, atol=1e-7)
    assert ours.kind == "fold"
    # with a single slack an injection at the balancing bus changes nothing: it is taken back by kappa
    assert ours.active[0] == pytest.approx(0.0, abs=1e-10)


@pytest.mark.data("matpower")
@pytest.mark.parametrize("limits", [False, True])
def test_sensitivity_against_finite_differences_in_the_shared_model(limits):
    """At the fold (no limits) and at the corner where the curve first turns (limits of the
    case at all five generators), the change of that loading with an injection of one
    thousandth at a bus, against the formula."""
    from gridnet.limits import limit_sensitivity
    net, vset = case14()
    qmin, qmax = (net.qg_min, net.qg_max) if limits else no_limits(net)
    model = limited_model(net, vset=vset, qmin=qmin, qmax=qmax, share="generation")
    curve = continuation_limited(model, lam_start=1.0, step=0.05)
    sens = limit_sensitivity(model, curve, turn=0)
    assert sens.kind == ("limit" if limits else "fold")
    eps = 1e-3
    for bus in (0, 2, 8, 13):
        moved = continuation_limited(_with_injection(model, bus, dp=eps), lam_start=1.0, step=0.05)
        assert (moved.lam_first - curve.lam_first) / eps == pytest.approx(sens.active[bus], rel=2e-2, abs=1e-4)
    for bus in (8, 13):
        moved = continuation_limited(_with_injection(model, bus, dq=eps), lam_start=1.0, step=0.05)
        assert (moved.lam_first - curve.lam_first) / eps == pytest.approx(sens.reactive[bus], rel=2e-2, abs=1e-4)


@pytest.mark.data("matpower")
def test_sensitivity_with_an_isolated_bus():
    """An isolated bus (type 4) has no equations and no unknowns, so the vector y of the formula
    runs over the live buses only. case14 with an isolated bus appended has the same turn and the
    same sensitivities at its fourteen buses, and zero at the isolated one. Until 2026-11-07 the
    active sensitivities took the first n entries of y and the reactive ones the rest, which is
    right only when every bus is live."""
    from gridnet.limits import limit_sensitivity
    ppc = read_matpower_dict(CASES / "case14.m")
    net = from_ppc(ppc)
    model = limited_model(net, vset=net.vg.copy(), qmin=net.qg_min, qmax=net.qg_max, share="generation")
    sens = limit_sensitivity(model, continuation_limited(model, lam_start=1.0, step=0.05), turn=0)
    row = ppc["bus"][0].copy()
    row[0], row[1], row[2:6] = 99, 4, 0.0                 # a new bus number, MATPOWER's type NONE, no load and no shunt
    ppc["bus"] = np.vstack([ppc["bus"], row])
    net2 = from_ppc(ppc)
    vset = np.where(np.isnan(net2.vg), 1.0, net2.vg)      # the isolated bus keeps its start, which has to be a number
    model2 = limited_model(net2, vset=vset, qmin=net2.qg_min, qmax=net2.qg_max, share="generation")
    sens2 = limit_sensitivity(model2, continuation_limited(model2, lam_start=1.0, step=0.05), turn=0)
    assert net2.bus_type[-1] == 4 and sens2.kind == sens.kind == "limit"
    assert sens2.lam == pytest.approx(sens.lam, abs=1e-10)
    np.testing.assert_allclose(sens2.active[:14], sens.active, atol=1e-10)
    np.testing.assert_allclose(sens2.reactive[:14], sens.reactive, atol=1e-10)
    assert sens2.active[14] == 0.0 and sens2.reactive[14] == 0.0


def test_sensitivity_at_the_two_bus_corner_in_closed_form():
    """The corner of the two-bus system is at the load c = Lambda p at which the generator
    reaches its limit, whatever part of that load is scaled. With an injection g at bus 2
    the load is Lambda p - g = c, so d Lambda / d g = 1 / p."""
    from gridnet.limits import limit_sensitivity
    p, x, qm = 0.8, 0.2, 0.5
    net = two_bus(p, 0.0, x)
    model = limited_model(net, vset=np.ones(2), qmin=np.array([-np.inf, np.nan]), qmax=np.array([qm, np.nan]))
    curve = continuation_limited(model, lam_start=0.1, step=0.1)
    sens = limit_sensitivity(model, curve)
    assert sens.kind == "limit"
    assert sens.active[1] == pytest.approx(1 / p, rel=1e-8)


# --- the fold by the direct method ----------------------------------------------------------
@pytest.mark.data("matpower")
@pytest.mark.parametrize("share", ["single", "generation"])
def test_the_fold_by_the_direct_method_in_the_shared_model(share):
    """The point of collapse method of Canizares & Alvarado 1993, eq. (3), on the equations
    of this module: the fold solves F = 0 together with F_x^T w = 0 and a normalization of
    w. Started from the points of the curve on either side of the fold (the fold itself is
    already polished by this method), Newton's method converges in a few steps to a point
    where the Jacobian is singular to rounding."""
    from gridnet.limits import fold_direct
    net, vset = case14()
    qmin, qmax = no_limits(net)
    model = limited_model(net, vset=vset, qmin=qmin, qmax=qmax, share=share)
    curve = continuation_limited(model, lam_start=1.0, step=0.1)
    k = curve.turns[0]["point"]
    for j in (k - 2, k - 1, k + 1):
        near = fold_direct(model, curve.status[j], curve.vm[j], curve.va[j], curve.kappa[j], curve.lam[j])
        assert near.converged and 1 <= near.iterations <= 5
        assert near.lam == pytest.approx(curve.lam_max, abs=1e-9)
    fold = fold_direct(model, curve.status[k], curve.vm[k], curve.va[k], curve.kappa[k], curve.lam[k])
    assert fold.converged and fold.iterations == 0       # the curve's fold is the method's
    assert fold.sigma_min < 1e-10
    assert fold.lam == pytest.approx(curve.lam_max, abs=1e-9)
    if share == "single":
        ref = fold_point(net, vset=vset, lam0=4.0)
        assert fold.lam == pytest.approx(ref.lam, abs=1e-9)
        np.testing.assert_allclose(fold.vm, ref.vm, atol=1e-8)
        assert abs(fold.w[0]) < 1e-12           # the balancing bus: its component of the null vector vanishes


@pytest.mark.data("matpower")
def test_the_fold_of_the_curve_is_the_fold_of_the_direct_method():
    """continuation_limited polishes every fold it locates by the direct method, so the
    state at the fold is exact to rounding and not to its square root."""
    net, vset = case14()
    qmin, qmax = no_limits(net)
    model = limited_model(net, vset=vset, qmin=qmin, qmax=qmax, share="generation")
    curve = continuation_limited(model, lam_start=1.0, step=0.1)
    from gridnet.limits import sigma_min_along
    k = curve.turns[0]["point"]
    assert sigma_min_along(model, curve)[k] < 1e-10


@pytest.mark.data("ACTIVSg2000")
def test_the_texas_operating_point_with_reactive_limits_is_the_stored_solution():
    """ACTIVSg2000 (Birchfield et al. 2017) stores its solved power flow in the bus table of its
    MATPOWER file, with many generators at a reactive limit. With the limits enforced and the
    reference bus balancing alone, the flow reproduces that solution (magnitudes within 1e-3, angles
    within 0.1 degree); without the limits it misses by 0.035 in magnitude."""
    from gridnet.network import read_matpower_case
    from gridnet.powerflow import newton_raphson

    path = Path(__file__).resolve().parents[2] / "data" / "ACTIVSg2000" / "case_ACTIVSg2000.m"
    net = read_matpower_case(path)
    bus = np.asarray(read_matpower_dict(path)["bus"], dtype=float)
    ref = int(np.flatnonzero(net.bus_type == 3)[0])
    va_case = np.radians(bus[:, 8] - bus[ref, 8])
    st = solve_limited(limited_model(net, share="single"))
    assert st.converged and int((st.status != 0).sum()) > 100
    assert np.abs(st.vm - bus[:, 7]).max() < 1e-3
    assert np.degrees(np.abs(st.va - st.va[ref] - va_case)).max() < 0.1
    assert np.abs(newton_raphson(net, tol=1e-10).vm - bus[:, 7]).max() > 0.03


@pytest.mark.data("matpower")
def test_reactive_limits_on_case118_against_pandapower():
    """case118 with its reactive limits (none at the reference bus, which pandapower never limits), a
    single slack, at the base loading and at 1.3 times it, against pandapower's runpp(enforce_q_lims) on
    the same data (our parsed case through pandapower's from_ppc; its bundled case118 differs from
    MATPOWER's near buses 68, 81 and 86): 6 and 11 generators at a limit, states within 1e-10. Two
    variants: the generator of bus 1, at its upper limit at 1.3, split into two units with 70 and 30
    percent of its power and limits (built in pandapower with create_gen; its converter would make the
    second row a static generator of fixed output): ours equals the unsplit case exactly, since the
    limits of a bus add, and pandapower holds each unit at its own limit, 10.5 + 4.5 Mvar; and a
    generator with Qmin = Qmax."""
    pp = pytest.importorskip("pandapower")
    from pandapower.converter.pypower.from_ppc import from_ppc as pp_from_ppc

    d = read_matpower_dict(CASES / "case118.m")
    ppc = {k: (np.array(v, dtype=float) if k != "baseMVA" else v) for k, v in d.items() if v is not None}

    def ours(ppc_v, lam, limits=True):
        net = from_ppc({k: (v.copy() if hasattr(v, "copy") else v) for k, v in ppc_v.items()})
        ref = int(np.flatnonzero(net.bus_type == 3)[0])
        qmin, qmax = (net.qg_min.copy(), net.qg_max.copy()) if limits else no_limits(net)
        qmin[ref], qmax[ref] = -np.inf, np.inf
        return net, ref, solve_limited(limited_model(net, vset=net.vg.copy(), qmin=qmin, qmax=qmax, share="single"), lam)

    def theirs(ppc_v, lam, limits=True, split=None):
        r = pp_from_ppc({k: (v.copy() if hasattr(v, "copy") else v) for k, v in ppc_v.items()}, f_hz=60, validate_conversion=False)
        r.load[["p_mw", "q_mvar"]] *= lam
        r.gen["p_mw"] *= lam
        if split is not None:
            g = r.gen.index[r.gen.bus == split][0]
            row = r.gen.loc[g].copy()
            r.gen.loc[g, ["p_mw", "min_q_mvar", "max_q_mvar"]] = row[["p_mw", "min_q_mvar", "max_q_mvar"]].values * 0.7
            pp.create_gen(r, bus=split, p_mw=row.p_mw * 0.3, vm_pu=row.vm_pu, min_q_mvar=row.min_q_mvar * 0.3,
                          max_q_mvar=row.max_q_mvar * 0.3)
        pp.runpp(r, enforce_q_lims=limits, max_iteration=50, tolerance_mva=1e-9, numba=False, init="flat")
        return r

    def agree(net, ref, o, r):
        assert o.converged and np.array_equal(r.res_bus.index.values, net.bus_id)
        np.testing.assert_allclose(o.vm, r.res_bus.vm_pu.values, atol=1e-10)
        va = r.res_bus.va_degree.values
        np.testing.assert_allclose(np.degrees(o.va - o.va[ref]), va - va[ref], atol=1e-8)

    for lam, n_limited in ((1.0, 6), (1.3, 11)):
        for limits in (False, True):
            net, ref, o = ours(ppc, lam, limits)
            agree(net, ref, o, theirs(ppc, lam, limits))
            assert int(np.sum(o.status != 0)) == (n_limited if limits else 0)
    net, ref, base = ours(ppc, 1.3)
    assert base.status[0] == 1                                            # bus 1 at its upper limit
    split = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in ppc.items()}
    row = split["gen"][split["gen"][:, 0] == 1][0].copy()
    second = row.copy()
    for col in (1, 2, 3, 4, 8, 9):                                        # PG, QG, QMAX, QMIN, PMAX, PMIN
        second[col] = row[col] * 0.3
        split["gen"][split["gen"][:, 0] == 1, col] = row[col] * 0.7
    split["gen"] = np.vstack([split["gen"], second])
    split["gencost"] = np.vstack([split["gencost"], split["gencost"][:1]])
    _, _, o_split = ours(split, 1.3)
    np.testing.assert_array_equal(o_split.vm, base.vm)
    r = theirs(ppc, 1.3, split=1)
    agree(net, ref, o_split, r)
    np.testing.assert_allclose(r.res_gen.q_mvar[r.gen.bus == 1].values, [10.5, 4.5], atol=1e-6)
    fixed = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in ppc.items()}
    k = int(np.flatnonzero(fixed["gen"][:, 0] == 10)[0])                    # bus 10, within its limits at 1.3
    assert base.status[9] == 0
    fixed["gen"][k, 3] = fixed["gen"][k, 4] = base.qgen[9] * net.base_mva + 5.0
    net_f, ref_f, o_fixed = ours(fixed, 1.3)
    assert o_fixed.status[9] != 0
    agree(net_f, ref_f, o_fixed, theirs(fixed, 1.3))


def _pypower_limited(case, lam=1.0):
    """PYPOWER's runpf with ENFORCE_Q_LIMS, corrected (tests/pypower_fixes.py), on the case file with the
    reference generator unlimited as in our model, and our solve_limited on the same data."""
    ppoption = pytest.importorskip("pypower.api").ppoption
    from pypower_fixes import runpf_fixed

    d = read_matpower_dict(CASES / f"{case}.m")
    ppc = {k: (np.array(v, dtype=float) if k != "baseMVA" else v) for k, v in d.items() if v is not None}
    net = from_ppc(d)
    ref = int(np.flatnonzero(net.bus_type == 3)[0])
    at_ref = ppc["gen"][:, 0] == net.bus_id[ref]
    ppc["gen"][at_ref, 3], ppc["gen"][at_ref, 4] = 1e9, -1e9
    ppc["bus"][:, 2:4] *= lam
    ppc["gen"][~at_ref, 1] *= lam
    res, ok = runpf_fixed()(ppc, ppoption(VERBOSE=0, OUT_ALL=0, ENFORCE_Q_LIMS=1, PF_TOL=1e-10, PF_MAX_IT=30))
    qmin, qmax = net.qg_min.copy(), net.qg_max.copy()
    qmin[ref], qmax[ref] = -np.inf, np.inf
    ours = solve_limited(limited_model(net, vset=net.vg.copy(), qmin=qmin, qmax=qmax, share="single"), lam)
    return net, ref, res, ok, ours


@pytest.mark.data("matpower")
@pytest.mark.parametrize("case, lam, n_limited", [("case118", 1.0, 6), ("case118", 1.3, 11), ("case300", 1.0, 10)])
def test_reactive_limits_against_pypower_runpf(case, lam, n_limited):
    """MATPOWER's algorithm through PYPOWER's runpf with ENFORCE_Q_LIMS, its limit branch corrected (four
    defects of the port, the infinite-limit proxy of MATPOWER's later pfsoln and its restart from the
    current solution; tests/pypower_fixes.py), against `solve_limited`: the same states within 1e-10."""
    _net, ref, res, ok, ours = _pypower_limited(case, lam)
    assert ok and ours.converged and int(np.sum(ours.status != 0)) == n_limited
    np.testing.assert_allclose(ours.vm, res["bus"][:, 7], atol=1e-10)
    va = res["bus"][:, 8]
    np.testing.assert_allclose(np.degrees(ours.va - ours.va[ref]), va - va[ref], atol=1e-8)


@pytest.mark.data("matpower")
def test_on_the_polish_grid_matpowers_limit_algorithm_stops_at_an_inconsistent_state():
    """On case2383wp the corrected PYPOWER converges (uncorrected it raises IndexError, and with only the
    port's defects fixed the six generators with infinite limits get NaN outputs and the second solve
    diverges). Its states differ from ours (266 generators at a limit against 248): MATPOWER converts
    every violating generator to a fixed output at once and never back, and 33 of them end at a limit with
    the voltage on the wrong side of their setpoint (at the lower limit below it, at the upper above it),
    where the generator would return to voltage control. In our solution every generator holds its
    setpoint within its limits or sits at a limit with the voltage on the matching side."""
    net, ref, res, ok, ours = _pypower_limited("case2383wp")
    assert ok and ours.converged
    row = {int(b): i for i, b in enumerate(net.bus_id)}
    vm = res["bus"][:, 7]
    wrong = 0
    for g in res["gen"]:
        b = row[int(g[0])]
        if b == ref or g[3] == g[4]:
            continue
        wrong += (abs(g[2] - g[3]) < 1e-6 and vm[b] > net.vg[b] + 1e-6) + (abs(g[2] - g[4]) < 1e-6 and vm[b] < net.vg[b] - 1e-6)
    assert wrong == 33
    gen = (net.bus_type == 2) & (np.arange(net.n_bus) != ref)
    s, v, vs = ours.status, ours.vm, net.vg
    assert np.all(np.abs(v[gen & (s == 0)] - vs[gen & (s == 0)]) < 1e-8)
    assert np.all(v[gen & (s == 1)] <= vs[gen & (s == 1)] + 1e-8) and np.all(v[gen & (s == -1)] >= vs[gen & (s == -1)] - 1e-8)


# --- MATPOWER 8.1 under Octave as a second reference (tests/matpower_octave.py) ---

@pytest.mark.data("matpower", "matpower_code")
def test_reactive_limits_against_matpower_and_the_patched_pypower():
    """MATPOWER 8.1's runpf with pf.enforce_q_lims under Octave: on case118 (at 1.0 and 1.3) and case300
    the same states as `solve_limited` within 1e-10; and on these and on case2383wp and PEGASE the same
    states as PYPOWER's runpf with the corrections of tests/pypower_fixes.py, within 1e-10, so that the
    corrected port is MATPOWER's algorithm (the Polish grid included, where that algorithm stops at the
    inconsistent state of the test above). Compared are the magnitudes, the angles (within 1e-9 degrees,
    6e-11 measured), the reactive outputs (within 1e-6 Mvar, 2e-7 measured) and the set of generators at a
    limit; on the Polish grid MATPOWER's own output has the 266 generators at a limit (124 of
    them with equal limits), against our 248 buses, and the 33 with the voltage on the wrong side."""
    from matpower_octave import run

    cases = [("case118", 1.0), ("case118", 1.3), ("case300", 1.0), ("case2383wp", 1.0), ("case9241pegase", 1.0)]
    mp = run([("pf", case, lam) for case, lam in cases])
    for (case, lam), m in zip(cases, mp):
        net, ref, res, ok, ours = _pypower_limited(case, lam)
        assert m.success and ok
        np.testing.assert_allclose(res["bus"][:, 7], m.vm, atol=1e-10, err_msg=f"PYPOWER, {case} {lam}")
        va = res["bus"][:, 8]
        np.testing.assert_allclose(va - va[ref], m.va - m.va[ref], atol=1e-9, err_msg=f"PYPOWER angles, {case} {lam}")
        g = res["gen"]
        np.testing.assert_allclose(g[:, 2], m.gen[:, 1], atol=1e-6, err_msg=f"PYPOWER QG, {case} {lam}")
        keep = (g[:, 7] > 0) & (g[:, 0] != net.bus_id[ref])
        at_limit = lambda q, qmin, qmax, keep=keep: keep & ((np.abs(q - qmax) < 1e-6) | (np.abs(q - qmin) < 1e-6))
        limited = at_limit(m.gen[:, 1], m.gen[:, 2], m.gen[:, 3])
        assert np.array_equal(at_limit(g[:, 2], g[:, 4], g[:, 3]), limited), (case, lam)
        if case == "case2383wp":
            assert int(limited.sum()) == 266 and int((limited & (m.gen[:, 2] == m.gen[:, 3])).sum()) == 124
            assert int(np.sum(ours.status != 0)) == 248
            row = {int(bb): i for i, bb in enumerate(net.bus_id)}
            wrong = sum((abs(q - qmax) < 1e-6 and m.vm[row[int(bb)]] > net.vg[row[int(bb)]] + 1e-6)
                        + (abs(q - qmin) < 1e-6 and m.vm[row[int(bb)]] < net.vg[row[int(bb)]] - 1e-6)
                        for bb, q, qmin, qmax in m.gen[limited & (m.gen[:, 2] != m.gen[:, 3]), :4])
            assert wrong == 33
        if case in ("case118", "case300"):
            np.testing.assert_allclose(ours.vm, m.vm, atol=1e-10, err_msg=f"ours, {case} {lam}")
            np.testing.assert_allclose(np.degrees(ours.va - ours.va[ref]), m.va - m.va[ref], atol=1e-8)


@pytest.mark.data("matpower", "matpower_code")
def test_continuation_with_reactive_limits_against_matpower():
    """MATPOWER 8.1's runcpf (to the nose, from the case to twice its loads and non-reference generation,
    a single slack) against `continuation_limited`, without and with the reactive limits of the case:
    case14, case30 and case300 agree within 2e-6 in the largest loading, and case118 without limits.
    case118 with limits differs, MATPOWER 2.055978 against our 2.080933: six generators start at their
    lower limit, and MATPOWER never returns a generator to voltage control, so at its nose five of them
    (buses 19, 32, 34, 92, 105) still absorb at the lower limit with their voltage 0.03 to 0.13 below
    the setpoint, where a voltage regulator would have released them; our curve returns exactly these
    five to their setpoints between 1.03 and 1.14."""
    from matpower_octave import run

    cases = [("case14", 0), ("case14", 1), ("case30", 0), ("case30", 1), ("case118", 0), ("case300", 0), ("case300", 1), ("case118", 1)]
    mp = run([("cpf", case, q) for case, q in cases])
    for (case, q), m in zip(cases, mp):
        net = from_ppc(read_matpower_dict(CASES / f"{case}.m"))
        ref = int(np.flatnonzero(net.bus_type == 3)[0])
        qmin, qmax = (net.qg_min.copy(), net.qg_max.copy()) if q else no_limits(net)
        qmin[ref], qmax[ref] = -np.inf, np.inf
        curve = continuation_limited(limited_model(net, vset=net.vg.copy(), qmin=qmin, qmax=qmax, share="single"),
                                     lam_start=1.0, step=0.02, stop_lam=1e9)
        assert m.success
        if (case, q) != ("case118", 1):
            assert curve.lam_max == pytest.approx(m.lam, abs=2e-6), (case, q, curve.lam_max, m.lam)
            continue
        assert m.lam == pytest.approx(2.055978, abs=1e-6) and curve.lam_max == pytest.approx(2.080933, abs=1e-6)
        assert curve.end == "limit"
        bus, qg, qmin_g, _, vm, vg = m.gen.T
        stuck = (np.abs(qg - qmin_g) < 1e-6) & (vm < vg - 1e-6)
        assert sorted(bus[stuck].astype(int)) == [19, 32, 34, 92, 105]
        returned = sorted(int(net.bus_id[e["bus"]]) for e in curve.events if e["kind"] == "setpoint regained from the lower limit")
        assert returned == [19, 32, 34, 92, 105]


@pytest.mark.data("matpower")
def test_newton_history_converges_quadratically_from_the_flat_start():
    """`newton_history` (the convergence figure): the largest mismatch after 0, 1, 2, ... Newton steps
    from the flat start with every generator at its setpoint. On case118 it falls below 1e-10 within six steps,
    quadratically at the end (each mismatch below ten times the square of the one before once it is below 1e-2),
    and `solve_limited` converges on the same model (`newton_history` returns the mismatches, not the point)."""
    from gridnet.limits import newton_history

    net = from_ppc(read_matpower_dict(CASES / "case118.m"))
    n = net.n_bus
    model = limited_model(net, qmin=np.full(n, -np.inf), qmax=np.full(n, np.inf), share="generation")
    h = newton_history(model, 1.0, max_iter=8)
    assert h[0] > 0.1 and min(h[:7]) < 1e-10
    for a, b in itertools.pairwise(h):
        if 1e-12 < a < 1e-2:
            assert b < 10 * a * a, (a, b)
    assert solve_limited(model, 1.0).converged


def test_an_isolated_bus_of_type_4_is_left_out_of_the_unknowns():
    """A bus of type 4 (isolated, MATPOWER's NONE) has no branch in service and no equations; `newton_raphson`
    and `gridnet.continuation` leave it out of the unknowns, and so does `limits`, whose Jacobian was singular
    with it taken as a load bus. A chain of three buses plus an isolated fourth: the limited solve without
    limits is the plain power flow."""
    from gridnet.powerflow import newton_raphson

    n = 4
    net = Network(base_mva=100.0, bus_id=np.arange(1, n + 1), bus_type=np.array([3, 2, 1, 4]), pd=np.array([0.0, 0.2, 0.9, 0.0]),
                  qd=np.array([0.0, 0.05, 0.3, 0.0]), gs=np.zeros(n), bs=np.zeros(n), vg=np.array([1.03, 1.02, np.nan, np.nan]),
                  pg=np.array([0.0, 0.6, 0.0, 0.0]), qg_min=np.full(n, np.nan), qg_max=np.full(n, np.nan),
                  from_bus=np.array([0, 1]), to_bus=np.array([1, 2]), r=np.array([0.01, 0.02]), x=np.array([0.1, 0.2]),
                  b=np.zeros(2), tap=np.ones(2), shift=np.zeros(2), rate_a=np.zeros(2), status=np.ones(2, dtype=int))
    ref = newton_raphson(net, tol=1e-12)
    ours = solve_limited(limited_model(net, share="single"), 1.0)
    np.testing.assert_allclose(ours.vm[:3], ref.vm[:3], atol=1e-10)
    np.testing.assert_allclose(ours.va[:3], ref.va[:3], atol=1e-10)


def test_an_unlocated_fold_at_an_event_point_is_judged_with_the_equations_before_the_event(monkeypatch):
    """A fold that the step passed before an event, and that was not located, is recorded at the nearer of the
    two ends; at the event point the curve already holds the new status. The fold belongs to the equations
    before the change, so `limit_sensitivity` builds its system with the old status, as it does for a turn at
    a limit. Checked on case14's curve by relabeling the point of its first event as such a fold."""
    import dataclasses

    import gridnet.limits as lim

    net, vset = case14()
    model = limited_model(net, vset=vset, share="single")
    curve = continuation_limited(model, lam_start=1.0, step=0.05)
    ev = curve.events[0]
    fold = {"lam": ev["lam"], "kind": "fold", "extremum": "max", "point": ev["point"], "refined": False}
    fake = dataclasses.replace(curve, turns=[fold])
    seen = []
    real = lim._System
    monkeypatch.setattr(lim, "_System", lambda m, status: (seen.append(np.asarray(status).copy()), real(m, status))[1])
    with pytest.warns(UserWarning, match="not located"):   # noqa: PT031  the try stays inside: the warning is checked also when the call raises
        try:
            lim.limit_sensitivity(model, fake, 0)
        except (np.linalg.LinAlgError, ValueError):
            pass                                                    # a relabeled point need not be a fold; the status is what is checked
    old = curve.status[ev["point"]].copy()
    old[ev["bus"]] = lim._OLD_STATUS[ev["kind"]]
    np.testing.assert_array_equal(seen[0], old)


@pytest.mark.data("matpower")
def test_shared_balance_loading_limit_with_limits_against_pandapower():
    """The shared balance of the test above (bus 1 without schedule, shares 0.75 and 0.25 at buses 1 and 2) with
    the reactive limits of the four generators and none at bus 1, followed to its loading limit: just below it
    pandapower's power flow with the distributed slack and enforced reactive limits finds our state, beyond it
    none. MATPOWER has no shared balance, so pandapower is the outside reference for the shared curve."""
    net, vset = case14()
    net = replace(net, pg=np.where(np.arange(net.n_bus) == 0, 0.0, net.pg))
    qmin, qmax = net.qg_min.copy(), net.qg_max.copy()
    qmin[0], qmax[0] = -np.inf, np.inf
    share = np.zeros(net.n_bus)
    share[[0, 1]] = [0.75, 0.25]
    model = limited_model(net, vset=vset, qmin=qmin, qmax=qmax, share=share)
    curve = continuation_limited(model, lam_start=1.0, step=0.05)
    shares = (0.75, np.array([0.25, 0.0, 0.0, 0.0]))
    ref = pandapower_case14(curve.lam_max - 1e-3, enforce_q_lims=True, shares=shares)
    ours = solve_limited(model, curve.lam_max - 1e-3)
    np.testing.assert_allclose(ours.vm, ref.res_bus.vm_pu.values, atol=1e-6)
    np.testing.assert_allclose(np.degrees(ours.va), ref.res_bus.va_degree.values, atol=1e-4)
    from pandapower.powerflow import LoadflowNotConverged
    with pytest.raises(LoadflowNotConverged):
        pandapower_case14(curve.lam_max + 1e-2, enforce_q_lims=True, shares=shares)


@pytest.mark.data("matpower")
def test_a_fold_that_is_not_located_at_first_is_located_after_halving_the_step():
    """case57 with the balance shared by generation, no reactive limits, step 0.05: the step from 1.88685 to
    1.71780 crosses the fold, the location fails, and the largest loading was the nearer curve point, 1.886848,
    without a word (audit of 2026-11-29, L4). The continuation now comes closer and tries again, as it does for an
    event that is not located, and finds the fold that the step 0.1 finds at once, 1.887187."""
    from gridnet.network import read_matpower_case

    net = read_matpower_case(CASES / "case57.m")
    values = []
    for step in (0.05, 0.1):
        model = limited_model(net, share="generation", qmin=np.full(net.n_bus, -np.inf), qmax=np.full(net.n_bus, np.inf))
        curve = continuation_limited(model, lam_start=1.0, step=step)
        assert [u["kind"] for u in curve.turns] == ["fold"] and curve.turns[0]["refined"]
        values.append(curve.lam_max)
    assert values[0] == pytest.approx(1.887187, abs=2e-6) and values[1] == pytest.approx(values[0], abs=1e-7)


def test_a_fold_that_cannot_be_located_warns_and_records_the_equations_it_was_searched_in(monkeypatch):
    """With the location of folds made to fail, the continuation halves its step down to `step_min`, then records
    the turn at the nearer curve point with `refined` False, warns, and stores the status of the equations in
    which it searched. `limit_sensitivity` uses that status. Before, it inferred the status from the event list:
    a fold recorded at an event point was given the status before the event, which is wrong when the event
    starts the step and the fold lies after it (audit of 2026-11-29, L3)."""
    import dataclasses

    import gridnet.limits as lim

    net, vset = case14()
    model = limited_model(net, vset=vset, share="single")
    monkeypatch.setattr(lim, "_refine_fold", lambda sysm, za, zb, tol, sense=1.0: (za, False))
    free = limited_model(net, vset=vset, share="single", qmin=np.full(net.n_bus, -np.inf), qmax=np.full(net.n_bus, np.inf))
    with pytest.warns(UserWarning, match="not located"):
        curve = continuation_limited(free, lam_start=1.0, step=0.05)       # without limits the curve ends in a fold
    folds = [u for u in curve.turns if u["kind"] == "fold"]
    assert folds and all(not u["refined"] and len(u["status"]) == net.n_bus for u in folds)
    monkeypatch.undo()
    # a fold recorded at an event point that starts its step: the equations are those after the event
    plain = continuation_limited(model, lam_start=1.0, step=0.05)
    ev = plain.events[0]
    after = plain.status[ev["point"]].copy()
    fold = {"lam": ev["lam"], "kind": "fold", "extremum": "max", "point": ev["point"], "refined": False, "status": after}
    fake = dataclasses.replace(plain, turns=[fold])
    seen = []
    real = lim._System
    monkeypatch.setattr(lim, "_System", lambda m, status: (seen.append(np.asarray(status).copy()), real(m, status))[1])
    with pytest.warns(UserWarning, match="not located"):   # noqa: PT031  the try stays inside: the warning is checked also when the call raises
        try:
            lim.limit_sensitivity(model, fake, 0)
        except (np.linalg.LinAlgError, ValueError):
            pass                                                    # a relabeled point need not be a fold; the status is what is checked
    np.testing.assert_array_equal(seen[0], after)
    assert after[ev["bus"]] != lim._OLD_STATUS[ev["kind"]]


@pytest.mark.data("matpower")
def test_the_flat_start_does_not_depend_on_the_angle_of_the_reference():
    """As for `newton_raphson`: the flat start of `newton_history` and of `solve_limited` gives every
    bus the angle of the reference, so the mismatches per step and the number of steps are those of
    the model with the reference at zero, and the angles are shifted by the reference angle."""
    from gridnet.limits import newton_history

    net = from_ppc(read_matpower_dict(CASES / "case118.m"))
    n = net.n_bus
    free = dict(qmin=np.full(n, -np.inf), qmax=np.full(n, np.inf), share="generation")
    zero, turned = limited_model(net, **free), limited_model(net, theta_ref=2.0, **free)
    h0, h1 = newton_history(zero, 1.0, max_iter=6), newton_history(turned, 1.0, max_iter=6)
    for a, b in zip(h0, h1):
        if a > 1e-8:
            assert b == pytest.approx(a, rel=1e-6)
    s0, s1 = solve_limited(zero, 1.0), solve_limited(turned, 1.0)
    assert s0.converged and s1.converged and s1.iterations == s0.iterations
    assert np.allclose(s1.va - 2.0, s0.va, atol=1e-9)
