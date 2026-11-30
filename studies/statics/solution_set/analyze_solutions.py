"""The Python side of the study: classify the equilibria of the lossless IEEE 14 model.

Input: the real solutions written by julia/solve_lossless.jl (angles in radians per bus,
reference bus at 0, plus the solver's singular flag). For each equilibrium theta,
`gridnet.equilibria.classify` records
  * the residual of P_i - sum_j b_ij sin(theta_i - theta_j) (must vanish);
  * the winding numbers over the fundamental cycle basis (gridnet.cycles; Manik et al. 2017,
    Def. 6; Delabays et al. 2016, Sec. III);
  * the Morse index of the energy Hessian, the operating-point Laplacian
    L~ = A diag(b cos eta) A^T (Doerfler & Bullo 2014, eq. (21); Mehta et al. 2015, eq. (2)),
    on the complement of the constants, and a degeneracy flag; index 0 and nondegenerate
    means locally stable for the swing dynamics (Manik et al. 2017, Corollary 1);
  * the energy U itself, multivalued on the torus whenever P != 0 (Morse-Novikov setting).
Checks that the power-flow solution from a flat start (scipy's fsolve, Powell's hybrid method) is among the equilibria and writes
results/ieee14_lossless_classified.csv and figures/ieee14_equilibria.png.
Run:  python studies/statics/solution_set/analyze_solutions.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import fsolve

from gridnet.cycles import fundamental_cycle_basis
from gridnet.equilibria import classify, lossless_mismatch
from gridnet.graph import incidence_matrix

HERE = Path(__file__).parent
with open(HERE / "data" / "ieee14_lossless.json") as f:
    d = json.load(f)
n, edges, b, P = d["n"], [tuple(e) for e in d["edges"]], np.array(d["b"]), np.array(d["P"])
ref = d["ref"]
A = incidence_matrix(n, edges)
C = fundamental_cycle_basis(n, edges)
sols = pd.read_csv(HERE / "results" / "ieee14_lossless_solutions.csv")
theta = sols[[f"theta_{i}" for i in range(n)]].values

rows = []
for k, th in enumerate(theta):
    rec = classify(th, n, edges, b, P, basis=C)
    rows.append({"solution": k, "singular_endpoint": bool(sols.singular[k]), "residual": rec["residual"],
                 "index": rec["index"], "degenerate": rec["degenerate"], "stable": rec["stable"],
                 "winding": " ".join(map(str, rec["winding"])), "nonzero_winding": bool(np.any(rec["winding"] != 0)),
                 "max_abs_eta_deg": np.degrees(rec["max_abs_eta"]), "energy": rec["energy"]})
df = pd.DataFrame(rows)
df.to_csv(HERE / "results" / "ieee14_lossless_classified.csv", index=False)

# the ordinary power flow solution (fsolve, Powell's hybrid method, from a flat start) must be among them
free = np.array([i for i in range(n) if i != ref])


def mismatch(th_free):
    th = np.zeros(n); th[free] = th_free
    return lossless_mismatch(th, n, edges, b, P)[free]


th_newton = np.zeros(n); th_newton[free] = fsolve(mismatch, np.zeros(n - 1), xtol=1e-12)
dist = np.min([np.max(np.abs(np.angle(np.exp(1j * (th - th_newton))))) for th in theta])
print(f"flat-start solution (fsolve): max |eta| {np.degrees(np.max(np.abs(np.angle(np.exp(1j * (A.T @ th_newton)))))):.1f} deg, "
      f"distance to nearest homotopy solution {dist:.2e} rad")
assert dist < 1e-6, "the flat-start solution is missing from the homotopy solution set"

print(f"real equilibria: {len(df)}; max residual {df.residual.max():.2e}; singular endpoints {int(df.singular_endpoint.sum())}; "
      f"degenerate Hessians {int(df.degenerate.sum())}")
print("by Morse index:", df["index"].value_counts().sort_index().to_dict())
print(f"stable: {int(df.stable.sum())}; with nonzero winding: {int(df.nonzero_winding.sum())}; "
      f"stable and nonzero winding: {int((df.stable & df.nonzero_winding).sum())}")
print("winding vectors of stable equilibria:", df[df.stable].winding.tolist())
print("distinct winding vectors:", df.winding.nunique())
norm = df[df.max_abs_eta_deg < 90]
print(f"equilibria with all |eta| < 90 deg: {len(norm)} (stable: {int(norm.stable.sum())}); "
      f"min energy {df.energy.min():.4f} at index {int(df.loc[df.energy.idxmin(), 'index'])}")
print("stable equilibria (index, max|eta| deg, energy, winding):")
print(df[df.stable][["index", "max_abs_eta_deg", "energy", "winding"]].sort_values("energy").to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
ax = axes[0]
vc = df["index"].value_counts().sort_index()
ax.bar(vc.index, vc.values, color="tab:blue")
ax.set_xlabel("Morse index of the energy Hessian $\\tilde L$"); ax.set_ylabel("equilibria")
ax.set_title(f"IEEE 14 lossless: {len(df)} real equilibria")
ax = axes[1]
for nz, col, lab in [(False, "tab:blue", "winding 0"), (True, "tab:red", "winding ≠ 0")]:
    sel = df[df.nonzero_winding == nz]
    ax.scatter(sel["index"] + 0.15 * (1 if nz else -1), sel.energy, s=6, color=col, alpha=0.4, label=lab)
st = df[df.stable]
ax.scatter(st["index"], st.energy, s=60, facecolors="none", edgecolors="black", label="stable")
ax.set_xlabel("Morse index"); ax.set_ylabel("energy $U$"); ax.legend(frameon=False, fontsize=8)
ax.set_title("energy landscape by index and sector")
ax = axes[2]
wv = df.groupby("winding").size().sort_values(ascending=False).head(15)
ax.barh(range(len(wv)), wv.values, color="tab:gray")
ax.set_yticks(range(len(wv))); ax.set_yticklabels(wv.index, fontsize=7); ax.invert_yaxis()
ax.set_xlabel("equilibria"); ax.set_title("most populated winding vectors (7 fundamental cycles)")
fig.tight_layout()
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "ieee14_equilibria.png", dpi=150, bbox_inches="tight")
print("wrote", HERE / "figures" / "ieee14_equilibria.png")
