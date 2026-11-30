"""Write the inputs of the Julia solvers for the IEEE 14-bus system (MATPOWER case14).

data/ieee14_lossless.json, read by julia/solve_lossless.jl and the other lossless scripts: the
lossless active-power model P_i = sum_j b_ij sin(theta_i - theta_j) with b = 1/x per branch
(per unit, taps and line charging dropped, `Network.lossless`) and P = pg - pd + c * P_bal per
unit: the lossless model has no losses, so the balancing power P_bal is minus the excess of the
schedule over the demand, shared by the generators with the shares c of the full model, in
proportion to the scheduled generation (`gridnet.limits.limited_model(share="generation")`);
the injections then sum to zero. Edges as internal bus pairs.

data/ieee14_ac.json, read by julia/solve_ac.jl: the full power flow in rectangular form with
the case's bus types, Y = G + jB from `gridnet.admittance.bus_admittance` (MATPOWER's branch
model, shunts included), the specified injections p_spec = pg - pd and q_spec = -qd per unit,
the voltage setpoints vset at the voltage-controlled buses, and the operating point
e_op + j f_op from Newton's method with the reference bus as the single slack
(`gridnet.powerflow.newton_raphson`), the start of the monodromy run.

Run:  python studies/statics/solution_set/export_inputs.py
"""

import json
from pathlib import Path

import numpy as np

from gridnet.admittance import bus_admittance
from gridnet.limits import limited_model
from gridnet.network import read_matpower_case
from gridnet.powerflow import newton_raphson, setpoints

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

net = read_matpower_case(ROOT / "data" / "matpower" / "case14.m")
ref = int(np.flatnonzero(net.bus_type == 3)[0])

# lossless model
lossless = net.lossless()
share = limited_model(net, share="generation").share
p = lossless.pg - lossless.pd
p = p - share * p.sum()                  # P_bal = -(sum of the schedule), taken by the shares
(OUT / "ieee14_lossless.json").write_text(json.dumps({
    "n": int(lossless.n_bus), "ref": ref,
    "edges": [[int(i), int(j)] for i, j in lossless.edges],
    "b": (1.0 / lossless.x).tolist(), "P": p.tolist(), "bus_id": lossless.bus_id.tolist(),
    "note": "IEEE 14 (MATPOWER case14) lossless: b = 1/x per unit, P = pg - pd per unit, the excess of the schedule taken off by the generators in proportion to their scheduled generation",
}))

# full model
vset = setpoints(net)                      # the case's VG, 1.0 where a bus has none
sol = newton_raphson(net, vset=vset, tol=1e-12)
assert sol.converged
V = sol.vm * np.exp(1j * sol.va)
Y = bus_admittance(net)
(OUT / "ieee14_ac.json").write_text(json.dumps({
    "n": int(net.n_bus), "bus_type": net.bus_type.tolist(),
    "G": Y.real.tolist(), "B": Y.imag.tolist(),
    "p_spec": (net.pg - net.pd).tolist(), "q_spec": (-net.qd).tolist(), "vset": vset.tolist(),
    "e_op": V.real.tolist(), "f_op": V.imag.tolist(),
}))
print(f"wrote {OUT / 'ieee14_lossless.json'} and {OUT / 'ieee14_ac.json'}")
