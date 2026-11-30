"""Figure: the Newton polytopes of the lossless equations on the triangle, their
Minkowski sum and the adjacency polytope of Chen, Davis & Mehta 2018 (Definition 3).

Triangle of buses 1, 2, 3 with bus 1 the slack (V_1 = 1), variables V_2, V_3, exponent vectors in
Z^2. Equation at bus 2: monomials V_2/V_3, V_3/V_2, V_2, 1/V_2 and the constant, exponents
+-(1, -1), +-(1, 0), 0; at bus 3: +-(-1, 1), +-(0, 1), 0. The mixed volume in Bernstein's
normalization is area(P_2 + P_3) - area(P_2) - area(P_3) (the coefficient of zeta_1 zeta_2 in
area(zeta_1 P_2 + zeta_2 P_3)); the adjacency polytope is the hexagon conv of all six +-(e_i - e_j),
and 2! times its area is the adjacency polytope bound. All three numbers are checked here: the
mixed volume 6 is the number of complex solutions on the triangle (Baillieul & Byrnes's binom(4, 2)).
Run:  python studies/statics/solution_set/polytope_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
DPI = 200
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"

P2 = np.array([[1, -1], [-1, 1], [1, 0], [-1, 0], [0, 0]], float)     # equation at bus 2
P3 = np.array([[-1, 1], [1, -1], [0, 1], [0, -1], [0, 0]], float)     # equation at bus 3
AP = np.array([[1, -1], [-1, 1], [1, 0], [-1, 0], [0, 1], [0, -1]], float)
S = np.array([p + q for p in P2 for q in P3])                          # Minkowski sum


def hull(pts):
    h = ConvexHull(pts)
    return pts[h.vertices], h.volume


(v2, a2), (v3, a3), (vs, as_), (va, aa) = hull(P2), hull(P3), hull(S), hull(AP)
mixed = round(as_ - a2 - a3)
assert (a2, a3, round(as_), mixed, round(2 * aa)) == (2.0, 2.0, 10, 6, 6), (a2, a3, as_, mixed, aa)

fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0))
# (a) the triangle
ax = axes[0]
pos = {1: (0.0, 0.0), 2: (1.6, 0.0), 3: (0.8, 1.3)}
for i, j in [(1, 2), (2, 3), (1, 3)]:
    ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color="0.6", lw=2, zorder=1)
for k, (x, y) in pos.items():
    ax.plot(x, y, "o", color=BLUE if k != 1 else "black", ms=16, zorder=2)
    ax.text(x, y, str(k), color="white", ha="center", va="center", fontsize=9, zorder=3)
ax.text(0.0, -0.32, "reference, $V_1 = 1$", ha="center", fontsize=8)
ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-0.6, 2.2); ax.set_ylim(-0.5, 1.7)


def lattice(ax, r):
    for x in range(-r, r + 1):
        for y in range(-r, r + 1):
            ax.plot(x, y, ".", color="0.8", ms=3, zorder=0)
    ax.set_aspect("equal"); ax.set_xlim(-r - 0.4, r + 0.4); ax.set_ylim(-r - 0.4, r + 0.4)
    ax.set_xticks(range(-r, r + 1)); ax.set_yticks(range(-r, r + 1)); ax.tick_params(labelsize=7)


def poly(ax, verts, color, alpha, label, lw=1.4, ls="-"):
    ax.fill(verts[:, 0], verts[:, 1], color=color, alpha=alpha, lw=0)
    v = np.vstack([verts, verts[:1]])
    ax.plot(v[:, 0], v[:, 1], color=color, lw=lw, ls=ls, label=label)


# (b) the two Newton polytopes
ax = axes[1]; lattice(ax, 1)
poly(ax, v2, BLUE, 0.25, "equation at bus 2, area 2")
poly(ax, v3, ORANGE, 0.25, "equation at bus 3, area 2")
ax.plot(P2[:, 0], P2[:, 1], "o", color=BLUE, ms=4); ax.plot(P3[:, 0], P3[:, 1], "o", color=ORANGE, ms=4, mfc="white")
ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.16))
ax.set_xlabel("exponent of $V_2$", fontsize=8); ax.set_ylabel("exponent of $V_3$", fontsize=8)
# (c) the Minkowski sum and the adjacency polytope
ax = axes[2]; lattice(ax, 2)
poly(ax, vs, GREEN, 0.2, "Minkowski sum, area 10")
poly(ax, va, "black", 0.0, "adjacency polytope, area 3", lw=1.2, ls="--")
ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.16))
ax.set_xlabel("exponent of $V_2$", fontsize=8); ax.set_ylabel("exponent of $V_3$", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "solution_polytopes.png", dpi=DPI)
print("areas", a2, a3, as_, "mixed volume", mixed, "AP bound", round(2 * aa), "wrote", OUT / "solution_polytopes.png")
