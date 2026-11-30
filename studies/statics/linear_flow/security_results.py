"""Computations on the linear flow and contingencies.

1. The N-1 screen on two large rated MATPOWER cases: the Polish grid (case2383wp, every
   branch rated) and PEGASE (case9241pegase, 6,295 of 16,049 branches rated; Josz et al.
   2016), from the DC flows of the case's schedule with the imbalance shared by the generators
   (`shared_injections`; manual Sec. 3.7, 4.5): worst
   post-outage loading per outage, outages with an overload, islanding outages.
2. The continental European grid (archive 0.7, the component of continental_laplacian.py in
   studies/aggregation/european_grid): self-sensitivities h_e = b_e R_e
   of all 8,340 branches, the bridges, and where the flow of each of the four branches of
   the Pyrenees cut goes when it trips (its column of outage factors, eq. 4.39), which needs
   no operating point.
3. Linear against alternating-current flows on the 14-, 118- and 300-bus systems: the
   from-end active flows of Newton's solution (gridnet.limits.solve_limited) against the DC flows with the same
   injections, the errors per branch (Stott, Jardim & Alsac 2009 for the general picture).
Results to results/*.csv and results/summary.json.
Run:  python studies/statics/linear_flow/security_results.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gridnet.admittance import bus_admittance
from gridnet.graph import laplacian
from gridnet.limits import limited_model, solve_limited
from gridnet.network import from_ppc, read_matpower_dict
from gridnet.pypsa_io import read_osm_archive
from gridnet.security import (
    contingency_screen,
    cut_transfer_limits,
    dc_power_flow,
    lodf_column,
    self_sensitivities,
)
from gridnet.spectral import fiedler, sweep_cut

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
ARCHIVE = ROOT / "data" / "raw" / "pypsa-eur-osm-0.7"
summary = {}


def load(case):
    """The case and the angle of its reference bus in radians (the voltage setpoints are
    `limited_model`'s default, VG of the in-service generators and one elsewhere)."""
    ppc = read_matpower_dict(ROOT / "data" / "matpower" / f"{case}.m")
    net = from_ppc(ppc)
    ref = int(np.flatnonzero(net.bus_type == 3)[0])
    return net, float(np.deg2rad(ppc["bus"][ref, 8]))


def shared_injections(net, share):
    """Net injections of the linear flow with the balance shared (Avalos et al. 2009,
    eq. (13)): what the schedule leaves uncovered, the demand less the scheduled generation,
    is supplied by the generators in proportion to `share`, so the injections add up to zero
    and no single bus absorbs the imbalance. The linear model has no losses, so this is its
    whole balancing power. The demand includes the shunt conductance of every bus at nominal
    voltage, gs (the term G_sh of the MATPOWER manual, eqs. 3.32 and 6.29)."""
    demand = net.pd + net.gs
    return net.pg + (demand.sum() - net.pg.sum()) * share - demand


# 1. the screen on the rated cases
for case in ["case2383wp", "case9241pegase"]:
    net, _ = load(case)
    share = limited_model(net, share="generation").share
    p = shared_injections(net, share)
    assert abs(p.sum()) < 1e-9
    _, f0 = dc_power_flow(net, p)
    rated = net.rate_a > 0
    base_loading = np.abs(f0[rated]) / net.rate_a[rated]
    t0 = time.time()
    scr = contingency_screen(net, f0, net.rate_a)
    dt = time.time() - t0
    ok = ~np.isnan(scr.worst_loading)
    pd.DataFrame({"branch": np.arange(net.n_branch), "h": scr.h, "island": scr.island, "worst_loading": scr.worst_loading,
                      "worst_branch": scr.worst_branch, "overloads": scr.overloads, "new_overloads": scr.new_overloads, "worst_loading_within": scr.worst_loading_within, "base_loading": np.where(rated, np.abs(f0) / np.where(rated, net.rate_a, 1), np.nan),
                      "f0": f0, "rating": net.rate_a}).to_csv(OUT / f"screen_{case}.csv", index=False)
    summary[case] = {
        "buses": net.n_bus, "branches": net.n_branch, "rated": int(rated.sum()), "seconds": round(dt, 1),
        "base_max_loading": float(base_loading.max()), "base_above_90": int((base_loading > 0.9).sum()), "base_above_100": int((base_loading > 1).sum()),
        "islanding_outages": int(scr.island.sum()), "screened": int(ok.sum()),
        "outages_with_overload": int((scr.overloads > 0).sum()), "outages_with_new_overload": int((scr.new_overloads > 0).sum()), "max_new_overloads": int(scr.new_overloads.max()), "worst_outage": int(np.nanargmax(scr.worst_loading)),
        "worst_loading": float(np.nanmax(scr.worst_loading)), "median_worst_loading": float(np.nanmedian(scr.worst_loading)),
        "outages_above_90": int(np.nansum(scr.worst_loading > 0.9)), "foster_sum": float(scr.h[net.status > 0].sum()),
        "median_h": float(np.median(scr.h[net.status > 0])), "h_above_0_99": int((scr.h > 0.99).sum()),
    }
    print(case, summary[case])

# 2. the continental grid
net, info = read_osm_archive(ARCHIVE, component=0, trafo_x=0.1)
t0 = time.time()
h = self_sensitivities(net, sparse=True)
dt = time.time() - t0
is_bridge = np.abs(1 - h) < 1e-9
buses = info["buses"]
L = laplacian(net.n_bus, net.edges, 1 / net.x)
_, v = fiedler(L, normalized=True)
S, _ = sweep_cut(L, v, objective="conductance")
cut = [l for l, (i, j) in enumerate(net.edges) if S[i] != S[j]]
assert cut == [48, 3066, 3071, 3074], cut                # the Pyrenees cut: two interconnectors, two Basque branches
lodf_rows = []
lodf_cut = {}                                   # the outage factors of each cut branch on the other three, for 2c
for k in cut:
    l = lodf_column(net, k, sparse=True)        # outage factors of branch k, eq. (4.39)
    for e in np.argsort(-np.abs(l))[:12]:
        if e == k:
            continue
        i, j = int(net.from_bus[e]), int(net.to_bus[e])
        lodf_rows.append({"outage": k, "branch": int(e), "factor": float(l[e]), "is_transformer": bool(info["is_transformer"][e]),
                              "country_from": buses.country[i], "country_to": buses.country[j],
                              "voltage": float(info["line_voltage"][e]) if e < info["n_lines"] else np.nan,
                              "other_cut_branch": bool(e in cut)})
    other = [e for e in cut if e != k]
    # the four branches are a cut, so all of k's flow crosses the other three: the row sums to one
    assert abs(np.sum(l[other]) - 1.0) < 1e-12, (k, np.sum(l[other]))
    lodf_cut[k] = l[cut]
    # outside the cut: a branch in series with k (a bus of degree two between them) carries all of k's flow,
    # factor +-1, so the largest factor there says nothing; it is reported over the other branches
    rest = np.abs(np.delete(l, cut))
    in_series = np.abs(rest - 1.0) < 1e-9
    summary.setdefault("pyrenees", []).append({
        "outage": k, "from_country": buses.country[int(net.from_bus[k])], "to_country": buses.country[int(net.to_bus[k])],
        "voltage": float(info["line_voltage"][k]) if k < info["n_lines"] else np.nan,
        "h": float(h[k]), "share_to_other_cut_branches": float(np.sum(l[other])),
        "factors_to_the_other_cut_branches": {int(e): float(l[e]) for e in other},
        "branches_in_series": int(in_series.sum()), "largest_factor_elsewhere_not_in_series": float(np.max(rest[~in_series])),
    })
pd.DataFrame(lodf_rows).to_csv(OUT / "pyrenees_lodf.csv", index=False)
pd.DataFrame({"branch": np.arange(net.n_branch), "h": h, "is_bridge": is_bridge, "is_transformer": info["is_transformer"],
                  "country_from": buses.country.values[net.from_bus], "country_to": buses.country.values[net.to_bus],
                  "rating": net.rate_a}).to_csv(OUT / "continental_sensitivities.csv", index=False)
summary["continental"] = {
    "buses": net.n_bus, "branches": net.n_branch, "seconds": round(dt, 1), "foster_sum": float(h.sum()),
    "bridges": int(is_bridge.sum()), "bridges_lines": int((is_bridge & ~info["is_transformer"]).sum()),
    "bridges_transformers": int((is_bridge & info["is_transformer"]).sum()),
    "bridges_lines_with_two_or_more_circuits": int((is_bridge[:info["n_lines"]] & (info["line_circuits"] >= 2)).sum()),
    "median_h": float(np.median(h)), "h_quartiles": [float(q) for q in np.percentile(h, [25, 50, 75])],
    "h_above_0_9": int((h > 0.9).sum()), "h_below_0_1": int((h < 0.1).sum()),
    "cut_branches": [int(k) for k in cut],
    "bridges_by_country": {c: int(n) for c, n in pd.Series(buses.country.values[net.from_bus][is_bridge]).value_counts().head(8).items()},
}
print("continental", {k: v for k, v in summary["continental"].items() if k != "bridges_by_country"})

# 2b. what the bridges of the continental grid cut off: the number of buses on the smaller side of every bridge. The graph
#     is a multigraph (parallel branches are no bridges), so the bridges are those found above by their fraction of one.
import networkx as nx

G = nx.MultiGraph(); G.add_nodes_from(range(net.n_bus))
G.add_edges_from((int(i), int(j), k) for k, (i, j) in enumerate(net.edges))
small = []
for k in np.flatnonzero(is_bridge):
    i, j = (int(v) for v in net.edges[k])
    G.remove_edge(i, j, key=int(k))
    side = len(nx.node_connected_component(G, i))
    G.add_edge(i, j, key=int(k))
    assert side < net.n_bus                                       # the branch was a bridge
    small.append(min(side, net.n_bus - side))
small = np.array(small)
summary["continental"]["bridge_parts"] = {"one_bus": int((small == 1).sum()), "two_to_five": int(((small >= 2) & (small <= 5)).sum()),
                                              "six_to_twenty": int(((small > 5) & (small <= 20)).sum()), "more": int((small > 20).sum()), "largest": int(small.max())}
print("parts cut off by the bridges:", summary["continental"]["bridge_parts"])

# 2c. the exchange across the Pyrenees cut that its ratings admit (the N-1 criterion for the cut alone). The data
#     have no injections, so the transfer is a pattern: one unit put in evenly at the buses of the peninsula (the sweep
#     cut's side S) and taken out evenly at the buses of the rest, or taken out at the French buses alone. The ratings are
#     the archive's s_nom, which comes from the line type (sqrt(3) i_nom V, 502.7 MVA at 225 kV and 1,787.5 MVA at 400 kV).
#     Only the four cut branches are checked here (cut_transfer_limits); pyrenees_whole_grid.py checks every branch of the grid and finds the same limits.
side = np.asarray(S, dtype=bool)
if buses.country[int(np.flatnonzero(side)[0])] not in ("ES", "PT"):
    side = ~side                                                  # S is the Iberian side
fr = (buses.country.values == "FR") & ~side
patterns = {"even over the rest": np.where(side, 1.0 / side.sum(), -1.0 / (~side).sum()),
            "France alone": np.where(side, 1.0 / side.sum(), 0.0) - np.where(fr, 1.0 / fr.sum(), 0.0)}
summary["pyrenees_limits"] = {}
for name, pattern in patterns.items():
    assert abs(pattern.sum()) < 1e-12
    lim = cut_transfer_limits(net, cut, pattern, sparse=True)
    summary["pyrenees_limits"][name] = {
        "cut": [int(k) for k in cut], "ratings_mva": [float(r * 100) for r in net.rate_a[cut]], "shares": [float(s) for s in lim.shares],
        "limit_intact_mw": float(lim.limit_intact * 100), "limiting_branch_intact": int(lim.limiting_branch_intact),
        "limit_single_loss_mw": float(lim.limit_single_loss * 100), "worst_outage": int(lim.worst_outage),
        "limiting_branch_single_loss": int(lim.limiting_branch_single_loss), "shares_after_worst_outage": [float(s) for s in lim.shares_after_worst_outage]}
    # the same limits from the shares and the outage factors of 2 directly: intact, the transfer at which the first branch
    # reaches its rating; after the loss of k, branch e carries share_e + LODF_ek share_k of the transfer
    rate = net.rate_a[cut]
    assert np.isclose(lim.limit_intact, np.min(rate / np.abs(lim.shares)), rtol=1e-12)
    after = []
    for a, k in enumerate(cut):
        sh = lim.shares + lodf_cut[k] * lim.shares[a]
        keep = np.arange(len(cut)) != a
        after.append(np.min(rate[keep] / np.abs(sh[keep])))
    assert np.isclose(lim.limit_single_loss, min(after), rtol=1e-9) and cut[int(np.argmin(after))] == lim.worst_outage
    print("Pyrenees cut, transfer", name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary["pyrenees_limits"][name].items() if k != "cut"})

# 1b. the loadings of the two rated cases in the full model at their base operating point (single slack bus, the power flow
#     of the case as distributed, equal to PYPOWER's to 1e-10), each in the quantity that its ratings limit: the apparent power
#     for the Polish case, the current for PEGASE (remark 1 of its case file; MATPOWER manual, footnote 32: a current limit
#     is given as the apparent power at 1 p.u. voltage). The more loaded end of every rated branch counts.
from gridnet.powerflow import newton_raphson

for case, limited in [("case2383wp", "apparent power"), ("case9241pegase", "current")]:
    net, tref = load(case)
    sol = newton_raphson(net, tol=1e-9, max_iter=40)
    assert sol.converged
    V = sol.vm * np.exp(1j * sol.va)
    Y, Yf, Yt = bus_admittance(net, return_branch_matrices=True, sparse=True)
    If, It = Yf @ V, Yt @ V
    Sf, St = V[net.from_bus] * np.conj(If), V[net.to_bus] * np.conj(It)
    rated = net.rate_a > 0
    by_power = np.maximum(np.abs(Sf), np.abs(St))[rated] / net.rate_a[rated]
    by_current = np.maximum(np.abs(If), np.abs(It))[rated] / net.rate_a[rated]
    loading = by_power if limited == "apparent power" else by_current
    summary[case].update(ac_limited_quantity=limited, ac_base_above_100=int((loading > 1).sum()), ac_base_max_loading=float(loading.max()),
                         ac_base_above_100_by_apparent_power=int((by_power > 1).sum()), negative_reactances=int((net.x < 0).sum()))
    # which branches: are the ones above their rating in the linear flow among those above it in the full model?
    rated_idx = np.flatnonzero(rated)
    over_ac = set(rated_idx[loading > 1].tolist())
    scr_csv = pd.read_csv(OUT / f"screen_{case}.csv")
    over_dc = set(scr_csv.branch[scr_csv.base_loading > 1].tolist())
    summary[case].update(ac_base_above_limit_branches=sorted(over_ac), dc_base_above_rating_branches=sorted(over_dc),
                         dc_over_rating_all_among_ac=over_dc <= over_ac)
    print(case, "linear flow above the rating:", sorted(over_dc), "; all of them above the limit in the full model:", over_dc <= over_ac,
          "; full model only:", sorted(over_ac - over_dc))
    print(case, "full model,", limited, ": above the limit", summary[case]["ac_base_above_100"], "largest", round(summary[case]["ac_base_max_loading"], 3))

# 3. linear against AC flows, with the balance shared by the generators (the numbers quoted in the write-up) and, for the
#    sentence on the slack bus, with the single slack bus of the case: the loss then leaves one bus and lands as
#    an error on the branch out of it
rows = []
for case, share in [(c, sh) for sh in ("generation", "single") for c in ("case14", "case118", "case300")]:
    net, tref = load(case)
    n = net.n_bus
    model = limited_model(net, qmin=np.full(n, -np.inf), qmax=np.full(n, np.inf), share=share, theta_ref=tref)
    sol = solve_limited(model, 1.0, tol=1e-12)        # the base operating point, balance shared by the generators
    assert sol.converged
    Y, Yf, Yt = bus_admittance(net, return_branch_matrices=True)
    V = sol.vm * np.exp(1j * sol.va)
    f_ac = (V[net.from_bus] * np.conj(Yf @ V)).real          # from-end active flow (manual eq. 3.15)
    t_ac = (V[net.to_bus] * np.conj(Yt @ V)).real
    p = shared_injections(net, model.share)                  # the same schedule and shares, without losses
    _, f_dc = dc_power_flow(net, p, theta_ref=tref)
    err = f_dc - f_ac
    scale = np.abs(f_ac).max()
    worst = int(np.abs(err).argmax())
    rows.append({"case": case, "balance": share, "buses": net.n_bus, "branches": net.n_branch, "losses": float((f_ac + t_ac).sum()),
                     "balancing_ac": float(sol.kappa), "worst_branch": f"{net.bus_id[net.from_bus[worst]]}-{net.bus_id[net.to_bus[worst]]}",
                     "max_abs_flow": float(scale), "rms_error": float(np.sqrt(np.mean(err**2))), "max_error": float(np.abs(err).max()),
                     "rms_error_rel": float(np.sqrt(np.mean(err**2)) / scale), "max_error_rel": float(np.abs(err).max() / scale),
                     "median_rel_error_large": float(np.median(np.abs(err[np.abs(f_ac) > 0.1 * scale]) / np.abs(f_ac[np.abs(f_ac) > 0.1 * scale]))),
                     "max_angle_diff_deg": float(np.rad2deg(np.abs(sol.va[net.from_bus] - sol.va[net.to_bus])).max()),
                     "vm_min": float(sol.vm.min()), "vm_max": float(sol.vm.max())})
    pd.DataFrame({"branch": np.arange(net.n_branch), "f_ac": f_ac, "f_dc": f_dc}).to_csv(OUT / f"dc_vs_ac_{case}{'' if share == 'generation' else '_single'}.csv", index=False)
dcac = pd.DataFrame(rows); dcac.to_csv(OUT / "dc_vs_ac.csv", index=False)
print(dcac.to_string())
summary["dc_vs_ac"] = rows

# 3b. the same comparison along the loading of the fourteen-bus system (every demand and generation scaled by one loading factor, Ajjarapu & Christy 1992, whose limit is 4.09
#     without reactive limits). The linear flows scale with the loading, the full model's do not.
net, tref = load("case14")
model = limited_model(net, qmin=np.full(net.n_bus, -np.inf), qmax=np.full(net.n_bus, np.inf), share="generation", theta_ref=tref)
Y, Yf, Yt = bus_admittance(net, return_branch_matrices=True)
_, f_dc1 = dc_power_flow(net, shared_injections(net, model.share), theta_ref=tref)
rows = []
vm0 = va0 = None
for lam in (1.0, 2.0, 3.0, 4.0):
    sol = solve_limited(model, lam, vm0=vm0, va0=va0, tol=1e-12)
    assert sol.converged
    vm0, va0 = sol.vm, sol.va
    V = sol.vm * np.exp(1j * sol.va)
    f_ac = (V[net.from_bus] * np.conj(Yf @ V)).real
    err = lam * f_dc1 - f_ac
    rows.append({"loading": lam, "max_abs_flow": float(np.abs(f_ac).max()), "max_error_rel": float(np.abs(err).max() / np.abs(f_ac).max()),
                     "rms_error_rel": float(np.sqrt(np.mean(err**2)) / np.abs(f_ac).max()),
                     "max_angle_diff_deg": float(np.rad2deg(np.abs(sol.va[net.from_bus] - sol.va[net.to_bus])).max()), "vm_min": float(sol.vm.min())})
print(pd.DataFrame(rows).to_string())
summary["dc_vs_ac_loading_case14"] = rows
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print("wrote", OUT)
