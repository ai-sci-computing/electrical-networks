"""The loading limits and base states in the model with a shared active balance, without and
with the reactive limits of the generators (gridnet.limits).

Shares in proportion to the scheduled generation (Avalos et al. 2009, eq. (13), with the
supply in proportion to the schedule); the single slack of the case is printed beside it,
since it is the model of MATPOWER, PYPOWER and pandapower, against which the tests compare.
For each network: what the schedule leaves uncovered at the base loading, the change of the
base state against the single slack, the loading limit without limits (a fold) and with the
limits of the case at every generator (first turn and largest loading, with their kinds and
the sequence of generators reaching a limit).

Run:  python studies/statics/voltage_limit/shared_results.py [case ...]   (log in results/shared_results.log)
"""

import sys
import time
from pathlib import Path

import numpy as np

from gridnet.limits import continuation_limited, limited_model, solve_limited
from gridnet.network import from_ppc, read_matpower_dict
from gridnet.powerflow import setpoints

HERE = Path(__file__).parent
LOG = []
CASES = HERE.parents[2] / "data" / "matpower"
cases = sys.argv[1:] or ["case14", "case118", "case300", "case2383wp", "case9241pegase"]


def say(line=""):
    """Print a line and keep it for the log."""
    print(line, flush=True)
    LOG.append(line)


def report(case):
    net = from_ppc(read_matpower_dict(CASES / f"{case}.m"))
    n = net.n_bus
    vset = setpoints(net)                      # the case's VG, 1.0 where a bus has none
    free = (np.full(n, -np.inf), np.full(n, np.inf))
    gen = (net.bus_type == 2) | (net.bus_type == 3)
    limited = int(np.sum(gen & np.isfinite(np.where(np.isnan(net.qg_max), np.inf, net.qg_max))))
    say(f"\n{case}: {n} buses, {int(gen.sum())} generator buses ({limited} with an upper limit), "
        f"demand {net.pd.sum() * net.base_mva:,.0f} MW, scheduled generation {net.pg.sum() * net.base_mva:,.0f} MW")
    free_base = {}
    single = solve_limited(limited_model(net, vset=vset, qmin=free[0], qmax=free[1], share="single"), 1.0)
    for share in ("single", "generation"):
        model = limited_model(net, vset=vset, qmin=free[0], qmax=free[1], share=share)
        base = free_base[share] = solve_limited(model, 1.0)
        t = time.time()
        curve = continuation_limited(model, lam_start=1.0, step=0.1, stop_lam=1e9)
        say(f"  no limits, {share:10s}: uncovered {base.kappa * net.base_mva:9.2f} MW, base state against the single slack "
            f"max dV {np.abs(base.vm - single.vm).max():.2e}, max dtheta {np.degrees(np.abs(base.va - single.va)).max():7.3f} deg; "
            f"limit {curve.lam_max:.6f} ({curve.end}); {time.time() - t:.1f} s")
    for share in ("single", "generation"):
        model = limited_model(net, vset=vset, share=share)
        base = solve_limited(model, 1.0)
        if not base.converged:
            say(f"  limits,    {share:10s}: no power flow solution with the limits enforced at the base loading")
            continue
        at_limit = int(np.sum(base.status != 0))
        t = time.time()
        try:
            curve = continuation_limited(model, lam_start=1.0, step=0.02, stop_lam=1e9)
        except Exception as err:   # noqa: BLE001  a continuation that fails is reported with its error, and the table goes on
            say(f"  limits,    {share:10s}: continuation failed, {type(err).__name__}: {err}")
            continue
        rising = [e for e in curve.events if e["point"] <= curve.turns[0]["point"]] if curve.turns else curve.events
        say(f"  limits,    {share:10s}: at the base loading {at_limit} generators at a limit, max dV against no limits "
            f"(same balance) {np.abs(base.vm - free_base[share].vm).max():.4f}; first turn {curve.lam_first:.6f} ({curve.first}), largest loading on the traced part (stopped after the first turn) "
            f"{curve.lam_max:.6f} ({curve.end}); {len(rising)} changes of status before the first turn, {len(curve.turns)} turns; "
            f"stopped: {curve.stopped}; {time.time() - t:.1f} s")
        if n <= 120:
            for e in rising:
                say(f"      Lambda {e['lam']:.4f}: bus {net.bus_id[e['bus']]} {e['kind']}")


for case in cases:
    report(case)
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "shared_results.log").write_text("\n".join(LOG) + "\n")
