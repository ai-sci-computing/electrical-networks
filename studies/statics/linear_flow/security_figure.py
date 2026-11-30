"""Explanatory figure for PTDF, effective resistance, and LODF.

(a) Triangle: a unit transfer from bus 1 to bus 2 splits over the direct edge and the
    two-edge detour in proportion to their conductances (PTDF, MATPOWER manual 8.0,
    Sec. 4.5); numbers are the flows for couplings b = 2, 1, 3.
(b) IEEE 14: self-sensitivity h_kk = b_k R_k per branch (eq. 4.38 diagonal; effective
    resistance R_k from Dorfler & Bullo 2013, eq. 1.3). The bridge 7-8 has h = 1 and
    the values sum to n - 1 = 13 (Foster's theorem).
(c) IEEE 14: flow redistribution after the outage of branch 2-3 (LODF, eq. 4.39):
    edge color = change of flow as a fraction of the lost flow, width = |change|.
Run:  python studies/statics/linear_flow/security_figure.py   (needs data/matpower/case14.m)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from gridnet.admittance import dc_model
from gridnet.graph import effective_resistance, laplacian
from gridnet.network import Network, read_matpower_case
from gridnet.security import branch_sensitivities, lodf, ptdf

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent / "figures" / "ptdf_lodf.png"
OUT.parent.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw={"width_ratios": [0.8, 1.1, 1.2]})

# (a) triangle -----------------------------------------------------------------------
b01, b02, b12 = 2.0, 1.0, 3.0
tri = Network(
    base_mva=100.0, bus_id=np.array([1, 2, 3]), bus_type=np.array([3, 1, 1]),
    pd=np.zeros(3), qd=np.zeros(3), gs=np.zeros(3), bs=np.zeros(3),
    from_bus=np.array([0, 0, 1]), to_bus=np.array([1, 2, 2]),
    r=np.zeros(3), x=1 / np.array([b01, b02, b12]), b=np.zeros(3),
    tap=np.ones(3), shift=np.zeros(3), status=np.ones(3, dtype=int), rate_a=np.zeros(3),
)
H = ptdf(tri, slack=1)
flows = H[:, 0]
P = {0: (0, 0), 1: (2, 0), 2: (1, 1.5)}
ax = axes[0]
for l, (i, j) in enumerate(tri.edges):
    x0, y0 = P[i]; x1, y1 = P[j]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "-|>", "lw": 1 + 6 * abs(flows[l]), "color": "tab:blue"})
    ax.text((x0 + x1) / 2 + (0.12 if l == 2 else 0), (y0 + y1) / 2 - (0.18 if l == 0 else -0.05),
            f"b={tri.status[l] / tri.x[l]:.0f}\nflow {flows[l]:+.3f}", ha="center", fontsize=9)
for i, (x, y) in P.items():
    ax.scatter([x], [y], s=400, c="white", edgecolors="black", zorder=3)
    ax.text(x, y, str(i + 1), ha="center", va="center", zorder=4)
ax.annotate("+1", xy=P[0], xytext=(-0.5, 0), fontsize=11, ha="center", va="center", arrowprops={"arrowstyle": "->"})
ax.annotate("-1", xy=P[1], xytext=(2.5, 0), fontsize=11, ha="center", va="center", arrowprops={"arrowstyle": "->"})
ax.set_xlim(-0.8, 2.8); ax.set_ylim(-0.6, 1.9); ax.set_aspect("equal"); ax.set_axis_off()
ax.set_title("(a) PTDF on a triangle: unit transfer 1→2\nsplits by conductance of the two paths")

# (b) self-sensitivities on IEEE 14 -------------------------------------------------
net = read_matpower_case(ROOT / "data" / "matpower" / "case14.m")
_, Bf, _, _ = dc_model(net)
b = net.status / (net.x * net.tap)
h = np.diag(branch_sensitivities(net))
R = effective_resistance(laplacian(net.n_bus, net.edges, b))
labels = [f"{net.bus_id[i]}-{net.bus_id[j]}" for i, j in net.edges]
ax = axes[1]
colors = ["tab:red" if abs(1 - v) < 1e-9 else "tab:blue" for v in h]
ax.bar(range(net.n_branch), h, color=colors)
ax.set_xticks(range(net.n_branch)); ax.set_xticklabels(labels, rotation=90, fontsize=7)
ax.set_ylabel(r"$h_{kk} = b_k R_k$")
ax.set_title(f"(b) IEEE 14 branch self-sensitivity; sum = {h.sum():.3f} = n−1\nred: bridge (h=1, outage islands bus 8)")
ax.axhline(1, color="0.6", lw=0.8, ls="--")

# (c) outage redistribution on IEEE 14 ----------------------------------------------
L = lodf(net)
k = labels.index("2-3")
col = L[:, k].copy(); col[k] = 0.0
G = nx.Graph(); G.add_nodes_from(range(net.n_bus)); G.add_edges_from(net.edges)
pos = nx.kamada_kawai_layout(G)
ax = axes[2]
vmax = np.nanmax(np.abs(col))
ec = nx.draw_networkx_edges(G, pos, edgelist=net.edges, edge_color=col, edge_cmap=plt.cm.coolwarm,
                            edge_vmin=-vmax, edge_vmax=vmax, width=1 + 6 * np.abs(col) / vmax, ax=ax)
nx.draw_networkx_edges(G, pos, edgelist=[net.edges[k]], width=3, edge_color="black", style="dotted", ax=ax)
nx.draw_networkx_nodes(G, pos, node_size=230, node_color="white", edgecolors="black", ax=ax)
nx.draw_networkx_labels(G, pos, labels={i: str(net.bus_id[i]) for i in range(net.n_bus)}, font_size=7, ax=ax)
fig.colorbar(ec, ax=ax, fraction=0.046, pad=0.02, label="LODF: Δflow / lost flow")
ax.set_title("(c) IEEE 14: outage of branch 2-3 (dotted)\nLODF column: where its flow goes")
ax.set_axis_off()
fig.tight_layout()
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"wrote {OUT}")
