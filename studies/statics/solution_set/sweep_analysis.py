"""Loading sweep, Python side: classify the real equilibria of the lossless IEEE 14 model for every
injection scale lambda written by julia/sweep_loading.jl (P = lambda * P_base), and draw how the
number of equilibria, the number of stable ones, and their winding cells change with lambda.

Classification per equilibrium as in analyze_solutions.py (gridnet.equilibria.classify: Morse index
of the energy Hessian, Doerfler & Bullo 2014, eq. 21; winding numbers, Manik et al. 2017, Def. 6).
Delabays et al. 2016, Sec. IV, show on a single loop that the number of stable solutions decreases
monotonically as the coupling weakens, i.e. as lambda grows here; Mehta et al. 2015, Fig. 5, show
the analogous sweep over the coupling for a 10-cycle.
Writes results/sweep_classified.csv, results/sweep_barriers.csv (the barrier from the operating point to
the lowest saddle at every lambda) and figures/ieee14_loading_sweep.png.
Run:  python studies/statics/solution_set/sweep_analysis.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gridnet.cycles import fundamental_cycle_basis
from gridnet.equilibria import classify

HERE = Path(__file__).parent
(HERE / "figures").mkdir(exist_ok=True)
with open(HERE / "data" / "ieee14_lossless.json") as f:
    d = json.load(f)
n, edges, b, Pbase = d["n"], [tuple(e) for e in d["edges"]], np.array(d["b"]), np.array(d["P"])
C = fundamental_cycle_basis(n, edges)
summary = pd.read_csv(HERE / "results" / "sweep" / "summary.csv")

rows = []
for lam in summary["lambda"]:
    f = HERE / "results" / "sweep" / f"lambda_{lam}.csv"
    if f.stat().st_size == 0:                     # no real equilibrium at this loading
        continue
    sols = pd.read_csv(f)
    theta = sols[[f"theta_{i}" for i in range(n)]].values
    for th in theta:
        rec = classify(th, n, edges, b, lam * Pbase, basis=C)
        rows.append({"lambda": lam, "index": rec["index"], "degenerate": rec["degenerate"], "stable": rec["stable"],
                     "winding": " ".join(map(str, rec["winding"])), "nonzero_winding": bool(np.any(rec["winding"] != 0)),
                     "max_abs_eta_deg": np.degrees(rec["max_abs_eta"]), "energy": rec["energy"], "residual": rec["residual"]})
df = pd.DataFrame(rows)
df.to_csv(HERE / "results" / "sweep_classified.csv", index=False)
assert df.residual.max() < 1e-10

# energy barriers above the stable equilibrium (Morse-Novikov: U is multivalued, so every saddle is
# taken on the branch of its representative nearest to the stable point): the lowest index-1 saddle,
# and the pole slip of the leaf bus 8 (P = 0, one edge), whose barrier is exactly 2 b_{7,8} at any
# loading because flipping a zero-injection leaf by pi changes only the cosine of its one edge.
from gridnet.equilibria import energy

# the leaf: the one bus of degree one, which carries no injection (bus 8 of case14, the synchronous condenser)
deg = np.bincount(np.array(edges).ravel(), minlength=n)
leaves = [int(v) for v in np.flatnonzero(deg == 1) if Pbase[v] == 0]
assert len(leaves) == 1, leaves
leaf = leaves[0]
leaf_edge = next(l for l, e in enumerate(edges) if leaf in e)
barriers = []
for lam in summary["lambda"]:
    f = HERE / "results" / "sweep" / f"lambda_{lam}.csv"
    if f.stat().st_size == 0:
        continue
    sols = pd.read_csv(f)
    theta = sols[[f"theta_{i}" for i in range(n)]].values
    c = df[df["lambda"] == lam].reset_index(drop=True)
    stable_idx = c.index[c.stable]
    if len(stable_idx) != 1:
        continue
    s_th = theta[stable_idx[0]]; U0 = energy(s_th, n, edges, b, lam * Pbase)
    best = None
    for k in c.index[c["index"] == 1]:
        t = s_th + np.angle(np.exp(1j * (theta[k] - s_th)))
        gap = energy(t, n, edges, b, lam * Pbase) - U0
        if best is None or gap < best[0]:
            best = (gap, int(np.argmax(np.abs(t - s_th))) + 1, np.degrees(np.max(np.abs(t - s_th))))
    flip = s_th.copy(); flip[leaf] += np.pi
    barriers.append({"lambda": lam, "barrier": best[0], "saddle_bus": best[1], "saddle_distance_deg": best[2],
                     "leaf_flip_barrier": energy(flip, n, edges, b, lam * Pbase) - U0})
bar = pd.DataFrame(barriers).set_index("lambda")
bar.to_csv(HERE / "results" / "sweep_barriers.csv")
print("lowest index-1 barrier above the stable equilibrium (bus of largest angle change, distance):")
print(bar.round(3).to_string())
print(f"leaf flip barrier 2 b_78 = {2 * b[leaf_edge]:.3f}")

per = df.groupby("lambda").agg(real=("index", "size"), stable=("stable", "sum"),
                               stable_nonzero=("stable", lambda s: int((s & df.loc[s.index, "nonzero_winding"]).sum())),
                               sectors=("winding", "nunique"), degenerate=("degenerate", "sum"))
print(per.to_string())
st = df[df.stable]
print("\nstable equilibria by lambda and sector:")
print(st.groupby(["lambda", "winding"]).size().unstack(fill_value=0).to_string())
lam_last = per.index[per.real > 0].max()
print(f"\nlast lambda with a real equilibrium: {lam_last}; last with a stable one: {per.index[per.stable > 0].max()}")
base = per.loc[1.0] if 1.0 in per.index else None
print("base case (lambda = 1):", None if base is None else base.to_dict())

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
ax = axes[0]
ax.semilogy(per.index, per.real, "o-", color="tab:blue", label="real equilibria")
ax.semilogy(per.index, per.stable.clip(lower=0.5), "s-", color="tab:green", label="stable")
ax.semilogy(per.index, per.sectors, "^-", color="tab:gray", label="winding sectors")
ax.axvline(1, color="0.7", lw=0.8); ax.text(1.05, per.real.max() * 0.6, "base case", fontsize=8, color="0.4")
ax.set_xlabel("injection scale $\\lambda$"); ax.set_ylabel("count"); ax.legend(frameon=False, fontsize=8)
ax.set_title("equilibria of the lossless IEEE 14 model versus loading")
ax = axes[1]
ax.plot(bar.index, bar.barrier, "o-", color="tab:red", label="lowest index-1 saddle")
ax.plot(bar.index, bar.leaf_flip_barrier, "--", color="0.5", label="pole slip of leaf bus 8: $2b_{7,8}$")
for lam, r in bar.iterrows():
    if lam in (1.0, 4.0, 7.0, 8.0):
        ax.annotate(f"bus {int(r.saddle_bus)}", (lam, r.barrier), textcoords="offset points", xytext=(4, 6), fontsize=7)
ax.axvline(1, color="0.7", lw=0.8)
ax.set_xlabel("injection scale $\\lambda$"); ax.set_ylabel("energy barrier $U_{saddle} - U_{stable}$")
ax.set_ylim(bottom=0); ax.legend(frameon=False, fontsize=8)
ax.set_title("escape barrier of the stable equilibrium")
ax = axes[2]
for w in sorted(st.winding.unique()):
    sel = st[st.winding == w].sort_values("lambda")
    ax.plot(sel["lambda"], sel.max_abs_eta_deg, ".-", color="tab:blue" if w == "0 0 0 0 0 0 0" else "tab:red", lw=0.8, label=f"sector {w}")
ax.legend(frameon=False, fontsize=8)
ax.axhline(90, color="0.7", lw=0.8)
ax.set_xlabel("injection scale $\\lambda$"); ax.set_ylabel("largest edge difference $|\\eta|$ (deg)")
ax.set_title("stable equilibrium: largest angle difference")
fig.tight_layout()
fig.savefig(HERE / "figures" / "ieee14_loading_sweep.png", dpi=150, bbox_inches="tight")
print("wrote", HERE / "figures" / "ieee14_loading_sweep.png")
