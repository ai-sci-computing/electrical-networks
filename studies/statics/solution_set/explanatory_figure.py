"""Explanatory figure: what the complex solutions of the lossless flow are.

Left: two buses, P = b sin(eta). In z = exp(j eta) the equation is the quadratic
b (z^2 - 1) = 2j P z (Chen, Davis & Mehta 2018, eq. (3) for N = 2). Its two roots lie on the unit
circle while |P| < b (two real equilibria: eta = asin(P/b) stable, pi - asin(P/b) index 1),
meet at z = j when P = b (saddle-node), and move onto the imaginary axis for P > b: still
two complex solutions, no real equilibrium. Counting complex solutions is what stays
constant; counting real ones is what changes.
Right: twisted states of the 6-ring with equal coupling and zero injection, theta_i =
2 pi q i / 6, drawn as unit vectors around the ring (Delabays et al. 2016, Sec. IV). q = 0
and q = 1 (differences 60 deg) are stable, q = 2 (differences 120 deg) is not, and q = 3
is the fully frustrated state. The winding number is the number of turns the arrows make
along the loop.
Writes figures/two_bus_and_ring.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gridnet.equilibria import morse_index

HERE = Path(__file__).parent
fig = plt.figure(figsize=(13, 4.2))
gs = fig.add_gridspec(1, 5, width_ratios=[1.35, 1, 1, 1, 1])

# --- left: two-bus roots in the z-plane as P grows -------------------------------------
ax = fig.add_subplot(gs[0])
ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.6", lw=1))
ax.axhline(0, color="0.85", lw=0.8); ax.axvline(0, color="0.85", lw=0.8)
b = 1.0
for P, col in [(0.0, "tab:blue"), (0.5, "tab:green"), (0.9, "tab:orange"), (1.0, "black"), (1.5, "tab:red")]:
    roots = np.roots([b, -2j * P, -b])                     # b z^2 - 2j P z - b = 0
    ax.scatter(roots.real, roots.imag, s=45, color=col, zorder=3, label=f"$P/b$ = {P}")
ax.set_aspect("equal"); ax.set_xlim(-1.4, 1.4); ax.set_ylim(-0.4, 3.0)
ax.set_xlabel("Re $z$"); ax.set_ylabel("Im $z$")
ax.set_title("two buses: roots of $b(z^2-1) = 2jPz$", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.text(0, -0.3, "on the circle: real equilibria\noff the circle: complex, no equilibrium", ha="center", fontsize=8)

# --- right: twisted states of the 6-ring --------------------------------------------------
n = 6
edges = [(i, (i + 1) % n) for i in range(n)]
pos = np.array([[np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)] for i in range(n)])
for k, q in enumerate([0, 1, 2, 3]):
    ax = fig.add_subplot(gs[k + 1])
    th = 2 * np.pi * q * np.arange(n) / n
    index, degenerate = morse_index(th, n, edges, np.ones(n))
    for i, j in edges:
        ax.plot(*zip(pos[i], pos[j]), color="0.75", lw=1.5, zorder=1)
    for i in range(n):
        ax.annotate("", xy=pos[i] + 0.38 * np.array([np.cos(th[i]), np.sin(th[i])]), xytext=pos[i],
                    arrowprops={"arrowstyle": "-|>", "color": "tab:red" if index else "tab:blue", "lw": 1.8})
        ax.scatter(*pos[i], s=30, color="k", zorder=3)
    ax.set_aspect("equal"); ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.axis("off")
    status = "degenerate" if degenerate else ("stable" if index == 0 else f"index {index}")
    ax.set_title(f"$q$ = {q}: differences {60 * q}°, {status}", fontsize=9)
fig.suptitle("Complex solutions on the unit circle are real equilibria; winding numbers count turns along a loop", fontsize=10)
fig.tight_layout()
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "two_bus_and_ring.png", dpi=150, bbox_inches="tight")
print("wrote", HERE / "figures" / "two_bus_and_ring.png")
