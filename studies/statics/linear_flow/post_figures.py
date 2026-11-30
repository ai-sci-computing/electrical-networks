"""Figures of the linear flow and contingencies, from security_results.py and gridnet.

1. triangle_transfer.png: a unit transfer on a triangle with the susceptances, the angles
   and the flows, and the detour replaced by one branch, so that the unit splits over two
   parallel branches in proportion to their susceptances (transfer distribution factors,
   MATPOWER manual Sec. 4.5). branch_fractions.png: the fraction b_e R_e of a transfer across
   a branch that the branch carries itself, for every branch of the fourteen-bus system, the
   bridge at one and the sum n - 1 (Foster's theorem, Lyons & Peres 2016, Exercise 2.65).
   projection_split.png: one unit on a branch of a small graph with equal susceptances, split
   by the projection HA into the flows of the transfer between its ends and a circulation.
2. outage_column.png: the fourteen-bus system after the outage of branch 2-3, every branch
   with the share of the lost flow that it takes over, in percent (outage distribution
   factor, eq. 4.39), as its width, with an arrow for the direction in which the share runs.
3. screen.png: the worst post-outage loading of every single outage on the Polish grid and
   on PEGASE, sorted, against the base-case loading.
4. continental_sensitivities.png: the continental grid with every branch colored by its
   self-sensitivity and the 1,194 bridges in orange; the Pyrenees cut marked.
5. dc_vs_ac.png: the linear flow against the alternating-current flow on every branch of
   the 14-, 118- and 300-bus systems.
Run:  python studies/statics/linear_flow/post_figures.py   (after security_results.py)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from gridnet.network import Network, read_matpower_case
from gridnet.pypsa_io import read_osm_archive
from gridnet.security import branch_sensitivities, dc_power_flow, lodf, lodf_column

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
RES = HERE / "results"
DPI = 200
BLUE, ORANGE, GREEN, YELLOW, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
XY14 = np.array([  # the hand layout of the fourteen-bus system, as in continuation_figure.py, with bus 7 moved to the
    # right so that the branch from bus 4 to bus 9 does not lie under the branches over bus 7
    [0.0, 0.0], [2.2, 0.0], [5.2, 0.0], [4.6, 2.1], [2.2, 2.1], [2.2, 4.2], [5.5, 3.3],
    [6.9, 3.3], [4.6, 4.6], [3.9, 5.4], [3.0, 5.0], [0.9, 5.4], [1.9, 6.1], [3.6, 6.7],
])

# 1a. the triangle: a unit transfer from bus 1 to bus 2
b12, b13, b23 = 2.0, 1.0, 3.0
tri = Network(base_mva=100.0, bus_id=np.array([1, 2, 3]), bus_type=np.array([3, 1, 1]),
              pd=np.zeros(3), qd=np.zeros(3), gs=np.zeros(3), bs=np.zeros(3),
              from_bus=np.array([0, 0, 1]), to_bus=np.array([1, 2, 2]), r=np.zeros(3),
              x=1 / np.array([b12, b13, b23]), b=np.zeros(3), tap=np.ones(3), shift=np.zeros(3),
              status=np.ones(3, dtype=int), rate_a=np.zeros(3))
th_tri, f_tri = dc_power_flow(tri, np.array([1.0, -1.0, 0.0]))
th_tri = th_tri - th_tri[1]                                  # angles against bus 2
series = b13 * b23 / (b13 + b23)                             # the detour as one branch
direct = b12 / (b12 + series)
assert abs(f_tri[0] - direct) < 1e-12 and abs(f_tri[1] - (1 - direct)) < 1e-12
assert abs(b13 * (th_tri[0] - th_tri[2]) - f_tri[1]) < 1e-12 and abs(b23 * (th_tri[2] - th_tri[1]) + f_tri[2]) < 1e-12
INK, MUTED = "0.15", "0.45"
fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.4))


def bus(axis, xy, number, angle, where):
    """A bus with its number and, beside it, its angle against bus 2."""
    axis.plot(*xy, "o", color=INK, ms=13, zorder=4)
    axis.text(*xy, str(number), color="white", ha="center", va="center", fontsize=8.5, zorder=5)
    dx, dy, ha, va = where
    axis.text(xy[0] + dx, xy[1] + dy, f"angle {angle:.2f}" if abs(angle) > 1e-12 else "angle 0", color=MUTED, ha=ha, va=va, fontsize=8)


def unit(axis, xy, entering):
    """The arrow of the unit that enters at bus 1 or leaves at bus 2."""
    x0, x1 = (xy[0] - 0.95, xy[0] - 0.28) if entering else (xy[0] + 0.28, xy[0] + 0.95)
    axis.annotate("", xy=(x1, xy[1]), xytext=(x0, xy[1]), arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 1.8})
    axis.text(0.5 * (x0 + x1), xy[1] + 0.16, "1 in" if entering else "1 out", ha="center", va="bottom", fontsize=8.5, color=INK)


def branch(axis, start, end, susceptance, flow, side, curve=0.0):
    """A branch with the flow as its width and as an arrow at its middle, and its two numbers on one side."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    d = end - start; nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    s = np.linspace(0, 1, 41)[:, None]
    path = start + s * d + curve * 4 * s * (1 - s) * nrm
    axis.plot(*path.T, color="0.7", lw=1.5 + 7 * flow, solid_capstyle="round", zorder=1)
    axis.annotate("", xy=path[23], xytext=path[18], arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 1.6}, zorder=3)
    at = path[20] + side * 0.2 * nrm
    out = side * nrm
    axis.text(*at, f"susceptance {susceptance}\nflow {flow:.2f}", ha="left" if out[0] > 0.3 else ("right" if out[0] < -0.3 else "center"),
              va="bottom" if out[1] > 0.3 else ("top" if out[1] < -0.3 else "center"), fontsize=8.5, color=INK, linespacing=1.35)


P1, P2, P3 = np.array([0.0, 0.0]), np.array([3.0, 0.0]), np.array([1.5, 1.9])
branch(ax, P1, P2, f"{b12:.0f}", f_tri[0], side=-1)
branch(ax, P1, P3, f"{b13:.0f}", f_tri[1], side=1)
branch(ax, P3, P2, f"{b23:.0f}", -f_tri[2], side=1)
bus(ax, P1, 1, th_tri[0], (-0.05, -0.3, "right", "top")); bus(ax, P2, 2, th_tri[1], (0.05, -0.3, "left", "top"))
bus(ax, P3, 3, th_tri[2], (0.0, 0.3, "center", "bottom"))
unit(ax, P1, True); unit(ax, P2, False)
ax.set_title("The triangle", fontsize=10, loc="left", color=INK)
branch(bx, P1, P2, f"{b12:.0f}", direct, side=-1)
branch(bx, P1, P2, "3/4", 1 - direct, side=1, curve=1.1)
bus(bx, P1, 1, th_tri[0], (-0.05, -0.3, "right", "top")); bus(bx, P2, 2, th_tri[1], (0.05, -0.3, "left", "top"))
unit(bx, P1, True); unit(bx, P2, False)
bx.set_title("The detour over bus 3 as one branch", fontsize=10, loc="left", color=INK)
for axis in (ax, bx):
    axis.set_xlim(-1.15, 4.15); axis.set_ylim(-0.95, 2.55); axis.set_aspect("equal"); axis.axis("off")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT / "triangle_transfer.png", dpi=DPI)
plt.close(fig)

# 1b. the fraction of a transfer across a branch that the branch carries itself, fourteen buses
net14 = read_matpower_case(ROOT / "data" / "matpower" / "case14.m")
h14 = np.diag(branch_sensitivities(net14))
labels = [f"{i + 1}-{j + 1}" for i, j in net14.edges]
fig, bx = plt.subplots(figsize=(7.2, 3.0))
bx.bar(range(net14.n_branch), h14, color=[ORANGE if abs(1 - v) < 1e-9 else BLUE for v in h14], width=0.72)
bx.set_xticks(range(net14.n_branch)); bx.set_xticklabels(labels, rotation=90, fontsize=7)
bx.set_xlabel("branch, by its two buses", fontsize=9); bx.set_ylabel("fraction $b_e R_e$", fontsize=9)
bx.axhline(h14.mean(), color="0.35", lw=0.9)
bx.text(0.6, h14.mean() + 0.015, f"average {h14.sum():.0f}/{net14.n_branch} = {h14.mean():.2f}", ha="left", va="bottom", fontsize=8, color=INK)
k = int(np.argmax(h14))
bx.text(k, 1.02, "bridge", ha="center", va="bottom", fontsize=8, color=INK)
bx.set_ylim(0, 1.12); bx.set_xlim(-0.7, net14.n_branch - 0.3)
bx.spines[["top", "right"]].set_visible(False); bx.grid(axis="y", color="0.92", lw=0.6); bx.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "branch_fractions.png", dpi=DPI)
plt.close(fig)

# 1c. a unit on one branch of a graph, split by the projection HA into the flows of the transfer and a circulation
XYS = np.array([[0.0, 1.0], [1.1, 2.0], [1.0, 0.0], [2.3, 1.1], [3.4, 2.1], [3.3, 0.1], [4.5, 1.1]])
ES = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (1, 4), (3, 4), (2, 5), (3, 5), (4, 5), (4, 6), (5, 6)]
E0 = ES.index((2, 5))                                        # the branch e, on the rim of the graph, from its bus i to its bus j
As = np.zeros((len(XYS), len(ES)))
for k, (i, j) in enumerate(ES):
    As[i, k], As[j, k] = 1.0, -1.0
HAs = As.T @ np.linalg.pinv(As @ As.T) @ As                  # all susceptances one
unit_s = np.zeros(len(ES)); unit_s[E0] = 1.0
parts = [unit_s, HAs @ unit_s, unit_s - HAs @ unit_s]
assert np.abs(As @ parts[2]).max() < 1e-12 and abs(parts[1][E0] - HAs[E0, E0]) < 1e-12
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3))
titles = ["One unit on the branch", "The flows of the transfer from $i$ to $j$", "A circulation"]
on_e = ["1", "$(HA)_{ee}$", "$1 - (HA)_{ee}$"]
for axis, flows, title, label in zip(axes, parts, titles, on_e):
    for k, (i, j) in enumerate(ES):
        f = flows[k]
        axis.plot(*XYS[[i, j]].T, color="0.72" if abs(f) > 1e-9 else "0.88", lw=1.2 + 8 * abs(f), solid_capstyle="round", zorder=1)
        if abs(f) > 0.02:
            a, c = (XYS[i], XYS[j]) if f > 0 else (XYS[j], XYS[i])
            mid, d = 0.5 * (a + c), (c - a) / np.linalg.norm(c - a)
            axis.annotate("", xy=mid + 0.17 * d, xytext=mid - 0.17 * d, arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 1.5}, zorder=3)
    axis.plot(*XYS.T, "o", color=INK, ms=6, zorder=4)
    xi, xj = XYS[ES[E0][0]], XYS[ES[E0][1]]
    axis.text(xi[0] - 0.24, xi[1] - 0.22, "$i$", ha="center", va="center", fontsize=10, color=INK)
    axis.text(xj[0] + 0.24, xj[1] - 0.22, "$j$", ha="center", va="center", fontsize=10, color=INK)
    mid = 0.5 * (xi + xj)
    axis.text(mid[0], mid[1] - 0.34, label, ha="center", va="center", fontsize=9.5, color=INK)
    if title != "A circulation":                             # the unit enters at bus i and leaves at bus j
        axis.annotate("", xy=xi + [0.0, -0.16], xytext=xi + [0.0, -0.85], arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 1.7})
        axis.annotate("", xy=xj + [0.0, -0.85], xytext=xj + [0.0, -0.16], arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 1.7})
        axis.text(xi[0] - 0.14, xi[1] - 0.72, "1 in", ha="right", va="center", fontsize=8.5, color=INK)
        axis.text(xj[0] + 0.14, xj[1] - 0.72, "1 out", ha="left", va="center", fontsize=8.5, color=INK)
    axis.set_title(title, fontsize=10, loc="left", color=INK)
    axis.set_xlim(-0.4, 4.9); axis.set_ylim(-1.05, 2.45); axis.set_aspect("equal"); axis.axis("off")
fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=3.0)
for sign, left, right in (("=", axes[0], axes[1]), ("+", axes[1], axes[2])):
    x = 0.5 * (left.get_position().x1 + right.get_position().x0)
    fig.text(x, 0.52, sign, ha="center", va="center", fontsize=18, color=INK)
fig.savefig(OUT / "projection_split.png", dpi=DPI)
plt.close(fig)

# 2. the outage column on the map: where the flow of the lost branch goes
L14 = lodf(net14)
k = labels.index("2-3")
col = L14[:, k].copy(); col[k] = np.nan
fig, ax = plt.subplots(figsize=(6.4, 6.2))
for e, (i, j) in enumerate(net14.edges):
    if e == k:
        ax.plot(XY14[[i, j], 0], XY14[[i, j], 1], color=ORANGE, lw=2.4, ls=(0, (2, 1.2)), zorder=1)
        ax.text(*(0.5 * (XY14[i] + XY14[j]) + [0, -0.22]), "lost", ha="center", va="top", fontsize=8.5, color=INK)
        continue
    share = abs(col[e])
    ax.plot(XY14[[i, j], 0], XY14[[i, j], 1], color="0.72" if share > 5e-4 else "0.88", lw=1.2 + 9 * share, solid_capstyle="round", zorder=1)
    if share <= 5e-4:
        continue
    start, end = (XY14[i], XY14[j]) if col[e] > 0 else (XY14[j], XY14[i])      # the direction in which the share runs
    mid, d = 0.5 * (start + end), (end - start) / np.linalg.norm(end - start)
    ax.annotate("", xy=mid + 0.2 * d, xytext=mid - 0.2 * d, arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 1.5}, zorder=3)
    nrm = np.array([-d[1], d[0]]); nrm = nrm if nrm[1] > 0 or (abs(nrm[1]) < 1e-9 and nrm[0] < 0) else -nrm
    text = f"{100 * share:.0f}" if share >= 0.095 else f"{100 * share:.1f}"
    ax.text(*(mid + (0.2 + 0.25 * share) * nrm), text, ha="center", va="center", fontsize=8 if share >= 0.095 else 7, color=INK if share >= 0.095 else MUTED)
ax.scatter(XY14[:, 0], XY14[:, 1], s=150, color="white", edgecolors=INK, linewidths=0.9, zorder=4)
for i, (x, y) in enumerate(XY14):
    ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=7.5, zorder=5, color=INK)
ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-0.6, 7.5); ax.set_ylim(-0.7, 7.3)
fig.tight_layout()
fig.savefig(OUT / "outage_column.png", dpi=DPI)
plt.close(fig)

# 3. the screens: for every screened outage the largest loading after it, the outages sorted by that value
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
for ax, case, name in zip(axes, ["case2383wp", "case9241pegase"], ["Polish grid", "PEGASE"]):
    d = pd.read_csv(RES / f"screen_{case}.csv")
    w = np.sort(d.worst_loading.dropna().values)[::-1]                # among all rated branches
    v = np.sort(d.worst_loading_within.dropna().values)[::-1]         # among the branches within their rating before the outage
    within_before = d.base_loading[d.base_loading <= 1.0].max()
    if d.base_loading.max() > 1.0:                                     # a case that is overloaded before any outage
        ax.semilogx(np.arange(1, len(w) + 1), w, color="0.65", lw=1.1, label="among all rated branches")
    ax.semilogx(np.arange(1, len(v) + 1), v, color=BLUE, lw=1.8, label="among the branches within\ntheir rating before the outage")
    ax.axhline(within_before, color=ORANGE, lw=1.1, ls="--", label=f"largest loading of such a branch\nbefore any outage, {within_before:.3f}")
    ax.axhline(1, color="0.35", lw=0.8)
    ax.text(len(v), 1.008, "rating", ha="right", va="bottom", fontsize=8, color=INK)
    ax.set_xlabel(f"the {len(v):,} screened outages, sorted by this loading", fontsize=9)
    ax.set_ylabel("largest loading after the outage", fontsize=9)
    ax.set_title(name, fontsize=10, loc="left", color=INK)
    ax.set_ylim(0.9, 1.8)
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="0.92", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "screen.png", dpi=DPI)
plt.close(fig)

# 4. the continental grid
net, info = read_osm_archive(ROOT / "data" / "raw" / "pypsa-eur-osm-0.7", component=0, trafo_x=0.1)
sens = pd.read_csv(RES / "continental_sensitivities.csv")
h = sens.h.values; bridge = sens.is_bridge.values
buses = info["buses"]
xy = np.column_stack([buses.x.values, buses.y.values * 1.25])
segs = [(xy[i], xy[j]) for i, j in net.edges]
fig, ax = plt.subplots(figsize=(7.2, 5.2))
order = np.argsort(h)
lc = LineCollection([segs[e] for e in order if not bridge[e]], colors=plt.get_cmap("viridis")(Normalize(0, 1)(h[order][~bridge[order]])), linewidths=0.5, zorder=1)
ax.add_collection(lc)
ax.add_collection(LineCollection([segs[e] for e in np.flatnonzero(bridge)], colors=ORANGE, linewidths=0.9, zorder=2))
cut = json.loads((RES / "summary.json").read_text())["continental"]["cut_branches"]
ax.add_collection(LineCollection([segs[e] for e in cut], colors="black", linewidths=2.2, zorder=3))
ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim(xy[:, 0].min() - 1, xy[:, 0].max() + 1); ax.set_ylim(xy[:, 1].min() - 1, xy[:, 1].max() + 1)
sm = plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap="viridis"); cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.01)
cb.set_label("fraction carried, $b_e R_e$", fontsize=8); cb.ax.tick_params(labelsize=7)
ax.plot([], [], color=ORANGE, lw=1.5, label=f"bridges, {int(bridge.sum()):,}")
ax.plot([], [], color="black", lw=2.2, label="the Pyrenees cut")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "continental_sensitivities.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)
# the factors among the four cut branches
print("outage factors among the cut branches (row: outage, columns: the others), and the share elsewhere")
for k in cut:
    l = lodf_column(net, k, sparse=True)
    others = [e for e in cut if e != k]
    print(k, info["line_voltage"][k] if k < info["n_lines"] else "trafo", {e: round(float(l[e]), 3) for e in others}, "sum", round(float(l[others].sum()), 6))

# 5. linear against AC flows
fig, ax = plt.subplots(figsize=(4.8, 3.4))
for case, col, name in zip(["case300", "case118", "case14"], [GREEN, ORANGE, BLUE], ["300 buses", "118 buses", "14 buses"]):
    d = pd.read_csv(RES / f"dc_vs_ac_{case}.csv")
    ax.loglog(np.abs(d.f_ac), np.abs(d.f_dc - d.f_ac), "o", color=col, ms=3.5, alpha=0.75, label=name, mec="none")
x = np.logspace(-3, 1.2, 50)
for frac, lab in [(0.01, "1 %"), (0.1, "10 %")]:
    ax.plot(x, frac * x, color="0.6", lw=0.8, ls=":")
    ax.text(x[-1], frac * x[-1], lab, fontsize=7, color="0.4", va="bottom", ha="right")
ax.set_xlabel("alternating-current flow (per unit)"); ax.set_ylabel("error of the linear flow (per unit)")
ax.set_xlim(1e-3, 20); ax.set_ylim(1e-6, 10)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "dc_vs_ac.png", dpi=DPI)
plt.close(fig)
print("wrote", OUT)
