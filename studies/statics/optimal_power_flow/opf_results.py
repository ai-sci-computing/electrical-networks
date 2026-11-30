"""Computations on the optimal power flow, in three items.

1. dc_vs_ac_case14: the DC optimal power flow (MATPOWER manual Sec. 6.2) against the AC one
   (Sec. 6.1, scipy's trust-region solver `ac_opf_scipy` from a flat start, since PYPOWER's
   `runopf` fails on a case without branch ratings) on the fourteen-bus system, uncongested and
   with a rating of 120 MW on the branch from bus 1 to bus 2, which carries the most: the
   dispatch per generator, the objective, the nodal prices and the congestion price.
2. local_optima: Bukhsh et al. 2013's cases with several documented optima: the published
   values, where PYPOWER lands (it takes no start), the distinct optima of the trust-region
   solver from random starts, and the certification of the published solutions as strict
   local minima by Newton's method on the KKT system (Nocedal & Wright 1999, Thm. 12.6).
3. relaxations: the SDP (Bai et al. 2008; Lavaei & Low 2012) and SOCP (Jabr 2006) relaxations
   on the same cases, bound, rank and gap to the best known optimum.
Results to results/*.csv and results/summary.json.
Run:  python studies/statics/optimal_power_flow/opf_results.py
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pypower.idx_gen import PMAX, PMIN

from gridnet.network import read_matpower_dict
from gridnet.opf import (
    ac_opf,
    ac_opf_multistart,
    ac_opf_scipy,
    dc_opf,
    kkt_point,
    read_bukhsh_solutions,
    relaxation,
)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
BUKHSH = ROOT / "data" / "bukhsh_local_optima"
summary = {}


def published_solutions(csv):
    """The local solutions printed in the archive's data file `csv` (gridnet.opf.read_bukhsh_solutions)."""
    return read_bukhsh_solutions(BUKHSH / "data" / csv)


# 0. two buses: a cheap generator (20 $/MWh) at bus 1, a dear one (40 $/MWh)
#    and a load of 200 MW at bus 2, a line of 120 MW between them. The nodal prices are the two marginal
#    costs, the congestion price their difference, and one megawatt more of rating saves it per hour.
def two_bus(cheap=20.0, dear=40.0, load=200.0, rating=120.0, x=0.1):
    return {
        "baseMVA": 100.0,
        "bus": np.array([[1, 3, 0, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9],
                         [2, 2, load, 0, 0, 0, 1, 1, 0, 100, 1, 1.1, 0.9]], dtype=float),
        "gen": np.array([[1, 0, 0, 300, -300, 1, 100, 1, 300, 0] + [0] * 11,
                         [2, 0, 0, 300, -300, 1, 100, 1, 300, 0] + [0] * 11], dtype=float),
        "branch": np.array([[1, 2, 0.0, x, 0.0, rating, rating, rating, 0, 0, 1, -360, 360]], dtype=float),
        "gencost": np.array([[2, 0, 0, 2, cheap, 0], [2, 0, 0, 2, dear, 0]], dtype=float),
    }


tb, tb1 = dc_opf(two_bus()), dc_opf(two_bus(rating=121.0))
assert tb.success and tb1.success
np.testing.assert_allclose(tb.pg, [120.0, 80.0], atol=1e-6)
np.testing.assert_allclose(tb.lmp, [20.0, 40.0], atol=1e-6)
np.testing.assert_allclose(tb.objective, 120 * 20 + 80 * 40, atol=1e-6)      # 5,600 $/h
np.testing.assert_allclose(tb.mu_flow, [20.0], atol=1e-6)                      # 40 - 20
np.testing.assert_allclose(tb.objective - tb1.objective, 20.0, atol=1e-6)      # one MW of rating saves 20 $/h
summary["two_bus"] = {"pg": tb.pg.tolist(), "lmp": tb.lmp.tolist(), "objective": float(tb.objective),
                          "congestion_price": float(tb.mu_flow[0]), "saving_per_mw_of_rating": float(tb.objective - tb1.objective)}
print("two_bus", summary["two_bus"])

# 1. DC against AC on the fourteen-bus system
ppc = read_matpower_dict(ROOT / "data" / "matpower" / "case14.m")
rows = []
for variant, rating in [("uncongested", 0.0), ("congested", 120.0)]:
    p = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in ppc.items()}
    p["branch"][0, 5:8] = rating                                 # RATE_A, RATE_B, RATE_C of branch 1-2
    dc = dc_opf(p)
    n = len(p["bus"])
    ac = ac_opf_scipy(p, {"vm": np.ones(n), "va_deg": np.zeros(n)})   # the trust-region solver from a flat start
    assert dc.success and ac.success, (variant, ac.optimality, ac.max_violation)
    k14 = kkt_point(p, {"vm": ac.vm, "va_deg": ac.va_deg, "pg": ac.pg, "qg": ac.qg})     # the point certified as a strict local minimum
    assert k14.is_strict_minimum, (variant, k14.residual, k14.min_multiplier, k14.min_curvature)
    gen_bus = p["gen"][:, 0].astype(int)
    for g, (bus, pd_, pa) in enumerate(zip(gen_bus, dc.pg, ac.pg)):
        rows.append({"variant": variant, "generator": g + 1, "bus": int(bus), "pg_dc": float(pd_), "pg_ac": float(pa)})
    pd.DataFrame({"bus": p["bus"][:, 0].astype(int), "lmp": dc.lmp}).to_csv(OUT / f"lmp_case14_{variant}.csv", index=False)
    summary[f"case14_{variant}"] = {
        "objective_dc": float(dc.objective), "objective_ac": float(ac.objective), "lam_ref": float(dc.lam),
        "lmp_min": float(dc.lmp.min()), "lmp_max": float(dc.lmp.max()), "congestion_price": float(dc.mu_flow.max()),
        "congested_branch": int(np.argmax(dc.mu_flow)) if dc.mu_flow.max() > 1e-6 else None,
        "flow_12_dc": float(dc.flow[0]), "load_total": float(p["bus"][:, 2].sum()),
        "pg_total_dc": float(dc.pg.sum()), "pg_total_ac": float(ac.pg.sum()), "losses_ac": float(ac.pg.sum() - p["bus"][:, 2].sum()),
        "vm_min_ac": float(ac.vm.min()), "vm_max_ac": float(ac.vm.max()),
        "certified": {"objective": float(k14.objective), "strict": bool(k14.is_strict_minimum), "residual": float(k14.residual),
                       "min_curvature": float(k14.min_curvature), "min_multiplier": float(k14.min_multiplier)},
        # the AC-DC gap in $/h, the losses valued at the unweighted mean of the 14 DC bus prices (the "average
        # linear price"; weighted by the loads the congested case gives 329.1 in place of 324.6), and the
        # generator at bus 3, which the full model runs and the linear problem leaves off
        "gap_ac_dc": float(ac.objective - dc.objective),
        "losses_at_dc_prices": float((ac.pg.sum() - p["bus"][:, 2].sum()) * dc.lmp.mean()),
        "lmp_diff_12": float(dc.lmp[1] - dc.lmp[0]), "pg3_dc": float(dc.pg[2]), "pg3_ac": float(ac.pg[2]),
    }
    # the full model's flow on the branch from bus 1 to bus 2 (active power at the from end) and the
    # marginal cost of every generator at its output, which is the full model's price at its bus where
    # the generator is strictly between its bounds
    from pypower.ext2int import ext2int
    from pypower.makeYbus import makeYbus
    c = ext2int(p)
    _, Yf, _ = makeYbus(c["baseMVA"], c["bus"], c["branch"])
    on = c["order"]["bus"]["status"]["on"]                             # external row of each internal bus
    V = (ac.vm * np.exp(1j * np.radians(ac.va_deg)))[on]               # internal order, as Yf and c["branch"]
    gc = p["gencost"]
    summary[f"case14_{variant}"]["flow_12_ac"] = float((V[c["branch"][:, 0].astype(int)] * np.conj(Yf @ V) * c["baseMVA"])[0].real)
    summary[f"case14_{variant}"]["marginal_costs_ac"] = (2 * gc[:, 4] * ac.pg + gc[:, 5]).tolist()
    summary[f"case14_{variant}"]["marginal_costs_dc"] = (2 * gc[:, 4] * dc.pg + gc[:, 5]).tolist()
    # the full model's prices, the multipliers of the active power balance at the certified point (MATPOWER's LAM_P),
    # and the claim that the price at the bus of a running generator is its marginal cost
    summary[f"case14_{variant}"]["lmp_ac"] = k14.lam_p.tolist()
    mc_ac = 2 * gc[:, 4] * ac.pg + gc[:, 5]
    running = (ac.pg > p["gen"][:, PMIN] + 1e-3) & (ac.pg < p["gen"][:, PMAX] - 1e-3)
    row = {int(b): i for i, b in enumerate(p["bus"][:, 0])}
    gbus = np.array([row[int(b)] for b in p["gen"][:, 0]])           # external bus row of each generator, as lam_p and ac.pg
    assert running.any() and np.allclose(k14.lam_p[gbus[running]], mc_ac[running], atol=1e-4), (variant, k14.lam_p[gbus], mc_ac)
    print(variant, summary[f"case14_{variant}"])
pd.DataFrame(rows).to_csv(OUT / "dispatch_case14.csv", index=False)
# the price difference across the full branch is the fraction (HA)_ee of its congestion price
from pypower.ext2int import ext2int
from pypower.makeBdc import makeBdc

c = ext2int(ppc)
Bbus, Bf, _, _ = makeBdc(c["baseMVA"], c["bus"], c["branch"])
Bbus, Bf = np.asarray(Bbus.todense()), np.asarray(Bf.todense())
unit = np.zeros(len(c["bus"])); unit[0], unit[1] = 1.0, -1.0
theta = np.zeros(len(c["bus"])); theta[1:] = np.linalg.solve(Bbus[1:, 1:], unit[1:])
s = summary["case14_congested"]
s["HA_ee_12"] = float((Bf @ theta)[0])
np.testing.assert_allclose(s["lmp_diff_12"], s["HA_ee_12"] * s["congestion_price"], rtol=1e-6)
print("(HA)_ee of branch 1-2", s["HA_ee_12"], "price difference", s["lmp_diff_12"])
# the reading of the gap: without the rating the full model already keeps the branch 1-2 near 130 MW
# (the linear problem at 149), so the rating costs it little; the gap with the rating is the losses alone
u, cg = summary["case14_uncongested"], summary["case14_congested"]
assert 125 < u["flow_12_ac"] < 135 and u["flow_12_dc"] > 145, (u["flow_12_ac"], u["flow_12_dc"])
assert cg["objective_ac"] - u["objective_ac"] < 15 and cg["objective_dc"] - u["objective_dc"] > 100
assert cg["gap_ac_dc"] - cg["losses_at_dc_prices"] < 15                       # the rest of the gap, 9 $/h
print("flow 1-2 of the full model", u["flow_12_ac"], "marginal costs without rating", np.round(u["marginal_costs_ac"], 2))

# 2. local optima
SOLUTION_FILES = {  # case file -> Bukhsh's file of published local solutions (data/bukhsh_local_optima/data)
    "WB2": "WB2data_2solns.csv", "WB3": "WB3data_2solns.csv", "WB5": "WB5data_2solns.csv",
    "case9mod": "case9data_4solns.csv", "LMBM3": "LMBM3.csv", "case22loop": "case22loopdata_2solns.csv",
    "case30loop": "case30loopdata_2solns.csv", "case39mod1": "case39data_2solns_quadratic.csv",
    "case39mod2": "case39data_16solns_linear.csv",
}


def published_values(csv):
    return [float(line.split("=")[1]) for line in (BUKHSH / "data" / csv).read_text().splitlines() if line.startswith("Objective Value")]


CASES = [(name, published_values(csv), csv) for name, csv in SOLUTION_FILES.items()]
rows = []
for name, published, csv in CASES:
    p = read_matpower_dict(BUKHSH / "testcases" / f"{name}.m")
    t0 = time.time()
    try:
        pips = ac_opf(p)
        pips_obj = float(pips.objective) if pips.success else float("nan")
    except Exception:   # noqa: BLE001  a failure of the interior-point solve, of any kind, is the result recorded here
        pips_obj = float("nan")
    ms = ac_opf_multistart(p, n_starts=20, seed=0)
    def certify(start, active_tol=1e-6, p=p):
        k = kkt_point(p, start, active_tol=active_tol)
        return {"objective": float(k.objective), "strict": bool(k.is_strict_minimum), "residual": float(k.residual),
                    "min_curvature": float(k.min_curvature), "min_multiplier": float(k.min_multiplier)}
    # every published solution and every distinct point of the random starts is certified (since
    # 2026-10-28; until then only the published solutions of the cases with at most four of them were)
    certified = [certify({"vm": sol["bus"][:, 1], "va_deg": sol["bus"][:, 2], "pg": sol["gen"][:, 1], "qg": sol["gen"][:, 2]})
                 for sol in published_solutions(csv)]
    ms_certified = []
    for o in ms.distinct:
        r = next(r for r, ob in zip(ms.results, ms.objectives) if ob is not None and abs(ob - o) <= 1e-4 * max(1.0, abs(o)))
        # the trust-region solver ends up to 1e-5 from an active bound, where 1e-6 misreads the active set (the
        # polished point then leaves the feasible set, 944.17 below WB5's optimum 946.58); 1e-5 reads it right
        ms_certified.append(certify({"vm": r.vm, "va_deg": r.va_deg, "pg": r.pg, "qg": r.qg}, active_tol=1e-5))
    rows.append({"case": name, "buses": len(p["bus"]), "published": published, "pypower": pips_obj,
                     "multistart_starts": len(ms.objectives), "multistart_converged": sum(o is not None for o in ms.objectives),
                     "multistart_distinct": [round(float(o), 2) for o in ms.distinct], "certified": certified, "multistart_certified": ms_certified,
                     "seconds": round(time.time() - t0, 1)})
    print(name, rows[-1])
(OUT / "local_optima.json").write_text(json.dumps(rows, indent=1))
summary["local_optima"] = rows
# the interior-point point of case9mod (4267.07, none of the four published optima): a KKT point with a
# direction of negative curvature, so no local minimum, from which the trust-region solver descends to
# the fourth published optimum (Bukhsh et al. 2013)
p = read_matpower_dict(BUKHSH / "testcases" / "case9mod.m")
pips = ac_opf(p)
start = {"vm": pips.vm, "va_deg": pips.va_deg, "pg": pips.pg, "qg": pips.qg}
k = kkt_point(p, start)
sc = ac_opf_scipy(p, start)
assert k.residual < 1e-8 and k.licq and k.multipliers_ok and k.min_curvature < 0 and not k.is_strict_minimum, \
    (k.residual, k.licq, k.multipliers_ok, k.min_curvature)                 # a first-order point with negative curvature: a saddle
assert abs(sc.objective - 4265.15) < 0.01, sc.objective
summary["case9mod_interior_point"] = {"objective": float(pips.objective), "kkt_residual": float(k.residual),
                                          "min_curvature": float(k.min_curvature), "descent_objective": float(sc.objective)}
print("case9mod interior point", summary["case9mod_interior_point"])
# case9mod with the lower reactive limits reset to case9's -300 Mvar (Bukhsh et al. raised them to -5 Mvar):
# its optimum is the value the semidefinite relaxation of case9mod returns below, so that relaxation does not
# feel the raised limits
p = read_matpower_dict(BUKHSH / "testcases" / "case9mod.m")
p["gen"][:, 4] = -300.0                                                    # QMIN, PYPOWER's column 4
released = ac_opf(p)
assert released.success, "case9mod with case9's lower reactive limits: the interior-point method failed"
summary["case9mod_qmin_released"] = {"qmin_mvar": -300.0, "objective": float(released.objective)}
print("case9mod with the lower reactive limits at -300 Mvar", summary["case9mod_qmin_released"])
# WB5's two solutions for the figure
sols = published_solutions("WB5data_2solns.csv")
p = read_matpower_dict(BUKHSH / "testcases" / "WB5.m")
wb5 = {"bus": p["bus"][:, :3].tolist(), "branch": p["branch"][:, :4].tolist(), "gen_bus": p["gen"][:, 0].tolist(),
           "solutions": [{"vm": s["bus"][:, 1].tolist(), "va_deg": s["bus"][:, 2].tolist(), "pg": s["gen"][:, 1].tolist(), "qg": s["gen"][:, 2].tolist()} for s in sols]}
(OUT / "wb5.json").write_text(json.dumps(wb5, indent=1))

# 3. relaxations
# the best known optimum: the cost of the published point polished by kkt_point, with the case's
# whole cost function (case39mod1's published values omit its constant terms, ten times 0.2 $/h),
# and the published value where no point was polished (no constant terms on those cases)
polished = {r["case"]: min(c["objective"] for c in r["certified"]) for r in summary["local_optima"] if r["certified"]}
rows = []
for name, published, _ in CASES:
    p = read_matpower_dict(BUKHSH / "testcases" / f"{name}.m")
    best = polished.get(name, min(published))
    r = {"case": name, "best_known": best}
    for kind in ("sdp", "socp"):
        t0 = time.time()
        try:
            rel = relaxation(p, kind=kind)
            r[f"{kind}_objective"] = float(rel.objective); r[f"{kind}_rank"] = int(rel.rank); r[f"{kind}_status"] = rel.status
            # an 'optimal_inaccurate' run stopped short of the solver's tolerances: its objective is not certified as a bound
            r[f"{kind}_accurate"] = rel.status == "optimal"
            r[f"{kind}_mismatch_mva"] = float(rel.mismatch); r[f"{kind}_bound_violation"] = float(rel.bound_violation)
            ev = np.sort(np.asarray(rel.eigenvalues))[::-1]
            r[f"{kind}_eig_ratio"] = float(ev[1] / ev[0])        # second eigenvalue over the first
            r[f"{kind}_gap_percent"] = float(100 * (best - rel.objective) / best)
            if rel.status != "optimal":
                # re-solved with SCS at eps 1e-8 (gridnet.opf.relaxation's settings), so that the rank and the
                # objective of a case Clarabel flagged as inaccurate rest on a solve within tolerance
                chk = relaxation(p, kind=kind, solver="SCS")
                evc = np.sort(np.asarray(chk.eigenvalues))[::-1]
                r[f"{kind}_scs_objective"] = float(chk.objective); r[f"{kind}_scs_rank"] = int(chk.rank)
                r[f"{kind}_scs_status"] = chk.status; r[f"{kind}_scs_eig_ratio"] = float(evc[1] / evc[0])
        except Exception as err:   # noqa: BLE001  a relaxation that fails is recorded with its message, and the table goes on
            r[f"{kind}_status"] = f"failed: {err}"[:80]
        r[f"{kind}_seconds"] = round(time.time() - t0, 1)
    rows.append(r)
    print(r)
pd.DataFrame(rows).to_csv(OUT / "relaxations.csv", index=False)
summary["relaxations"] = rows
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print("wrote", OUT)
