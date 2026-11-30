"""Figures of the solutions of the power flow and of the loading limit, from analyze_solutions.py and sweep_analysis.py.

1. solution_landscape.png: potential of every equilibrium of the lossless IEEE 14 model at the
   base case against its Morse index, the zero winding cell in blue, the stable point circled
   (results/ieee14_lossless_classified.csv, from analyze_solutions.py).
2. solution_two_bus_circle.png: the two roots of b_12 (V_2^2 - 1) = -2 j Lambda P_2 V_2,
   bus 2 drawing the load Lambda P_2 through the susceptance b_12, in the complex plane as
   Lambda P_2 / b_12 grows (Chen, Davis & Mehta 2018, eq. 3, for two buses; the injection at bus 2 is
   -Lambda P_2, so the roots sit in the lower half of the circle), leaving the unit circle at
   Lambda P_2 = b_12. solution_ring.png: the twisted states of the ring of six
   (Delabays et al. 2016, Sec. IV), stable while every step is below 90 degrees.
3. solution_sectors.png: left, equilibria per Morse index; right, the fifteen most populated
   winding cells (Manik et al. 2017, Def. 6, over the fundamental cycle basis of gridnet.cycles).
4. solution_loading.png: left, real equilibria, winding cells and stable equilibria against the loading
   factor (results/sweep_classified.csv, from sweep_analysis.py); right, the escape barrier from the operating
   point to the lowest index-1 saddle with the bus of its largest angle change and the leaf's
   pole-slip height (results/sweep_barriers.csv).
Run:  python studies/statics/solution_set/post_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
DPI = 200
BLUE, ORANGE, GREEN, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

cls = pd.read_csv(HERE / "results" / "ieee14_lossless_classified.csv")
assert len(cls) == 15300                   # the real equilibria of the base case (solve_lossless.jl)

# 1. landscape
fig, ax = plt.subplots(figsize=(4.8, 3.4))
zero = ~cls.nonzero_winding
rng = np.random.default_rng(0)
jitter = rng.uniform(-0.28, 0.28, len(cls))
ax.scatter(cls["index"][~zero] + jitter[~zero], cls.energy[~zero], s=4, color=ORANGE, alpha=0.35, lw=0, label="winding number nonzero")
ax.scatter(cls["index"][zero] + jitter[zero], cls.energy[zero], s=9, color=BLUE, lw=0, label="winding number zero", zorder=3)
st = cls.stable
ax.scatter(cls["index"][st], cls.energy[st], s=70, facecolor="none", edgecolor="black", lw=1.2, zorder=4, label="operating point")
ax.set_xlabel("Morse index of the equilibrium")
ax.set_ylabel("potential $U$")
ax.set_xticks(range(0, 14, 2))
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "solution_landscape.png", dpi=DPI)
plt.close(fig)

# 2. two buses (the roots on the circle) and the ring (twisted states), two figures
fig, ax = plt.subplots(figsize=(3.2, 3.4))
th = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(th), np.sin(th), color="0.8", lw=0.8)
ax.axhline(0, color="0.9", lw=0.6); ax.axvline(0, color="0.9", lw=0.6)
cols = [BLUE, GREEN, YELLOW, "black", ORANGE]
for r, col in zip([0.0, 0.5, 0.9, 1.0, 1.5], cols):
    roots = np.roots([1, 2j * r, -1])             # V^2 + 2j (Lambda P_2 / b_12) V - 1 = 0
    ax.plot(roots.real, roots.imag, "o", color=col, ms=6, label=f"$\\Lambda P_2/b_{{12}} = {r}$")
ax.set_aspect("equal"); ax.set_xlim(-1.5, 1.5); ax.set_ylim(-2.8, 0.4)
ax.set_xlabel("Re $V_2$"); ax.set_ylabel("Im $V_2$")
ax.legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "solution_two_bus_circle.png", dpi=DPI)
plt.close(fig)

fig, bx = plt.subplots(figsize=(5.4, 2.6))
n = 6
pos = np.array([[np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)] for i in range(n)])
for k, w in enumerate(range(4)):
    off = np.array([k * 3.4, 0.0])
    stable = abs(w) < n / 4
    col = BLUE if stable else ORANGE
    for i in range(n):
        j = (i + 1) % n
        bx.plot([pos[i, 0] + off[0], pos[j, 0] + off[0]], [pos[i, 1] + off[1], pos[j, 1] + off[1]], color="0.8", lw=1)
    for i in range(n):
        ang = 2 * np.pi * w * i / n
        bx.plot(pos[i, 0] + off[0], pos[i, 1] + off[1], "o", color="black", ms=3)
        bx.annotate("", xy=(pos[i, 0] + off[0] + 0.45 * np.cos(ang), pos[i, 1] + off[1] + 0.45 * np.sin(ang)),
                    xytext=(pos[i, 0] + off[0], pos[i, 1] + off[1]), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.2})
    bx.text(off[0], 1.55, f"$\\varpi = {w}$\nsteps of {60 * w}°", ha="center", va="bottom", fontsize=7.5, color=col)
bx.set_aspect("equal"); bx.axis("off")
bx.set_xlim(-1.6, 3 * 3.4 + 1.6); bx.set_ylim(-1.6, 2.6)
fig.tight_layout()
fig.savefig(OUT / "solution_ring.png", dpi=DPI)
plt.close(fig)

# 3. index histogram and sectors
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.2]})
counts = cls["index"].value_counts().sort_index()
ax.bar(counts.index, counts.values, color=BLUE, width=0.8)
ax.set_xlabel("Morse index"); ax.set_ylabel("equilibria")
ax.set_xticks(range(0, 14, 2))
sectors = cls.winding.value_counts().head(15)
labels = [" ".join(f"{int(v):d}" for v in s.split()) for s in sectors.index]
bx.barh(range(len(sectors))[::-1], sectors.values, color="0.6")
bx.set_yticks(range(len(sectors))[::-1]); bx.set_yticklabels(labels, fontsize=7, family="monospace")
bx.set_xlabel("equilibria in the winding cell")
fig.tight_layout()
fig.savefig(OUT / "solution_sectors.png", dpi=DPI)
plt.close(fig)

# 4. loading
sw = pd.read_csv(HERE / "results" / "sweep_classified.csv")
bar = pd.read_csv(HERE / "results" / "sweep_barriers.csv")
g = sw.groupby("lambda")
lam = np.array(sorted(g.groups))
n_real = g.size().loc[lam].values
n_stable = g.stable.sum().loc[lam].values
n_sect = g.winding.nunique().loc[lam].values
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax.semilogy(lam, n_real, "o-", color=BLUE, ms=3, lw=1.2, label="real equilibria")
ax.semilogy(lam, n_sect, "^-", color="0.5", ms=3, lw=1.2, label="winding cells")
ax.semilogy(lam, n_stable, "s-", color=GREEN, ms=3, lw=1.2, label="stable equilibria")
ax.set_xlabel("loading factor $\\Lambda$"); ax.set_ylabel("count")
ax.legend(frameon=False, fontsize=7.5)
b8 = bar.saddle_bus == 8
other = sorted(set(bar.saddle_bus[~b8].astype(int)))
assert len(other) == 1, other                             # the label names the one other bus where the lowest saddle sits
bx.plot(bar["lambda"], bar.leaf_flip_barrier, ls="--", color="0.6", lw=1, label="pole slip of the leaf bus 8, $2b_{7,8}$")
bx.plot(bar["lambda"][b8], bar.barrier[b8], "o", color=ORANGE, ms=3.5, label="lowest saddle, at bus 8")
bx.plot(bar["lambda"][~b8], bar.barrier[~b8], "o", color=BLUE, ms=3.5, label=f"lowest saddle, at bus {other[0]}")
bx.set_xlabel("loading factor $\\Lambda$"); bx.set_ylabel("barrier $U_{\\mathrm{saddle}} - U_{\\mathrm{op}}$")
bx.set_ylim(bottom=0)
bx.legend(frameon=False, fontsize=7.5, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "solution_loading.png", dpi=DPI)
plt.close(fig)
print("counts at 0, 1, 8.1:", dict(zip(lam[[0, list(lam).index(1.0), -1]], n_real[[0, list(lam).index(1.0), -1]])), "wrote", OUT)
