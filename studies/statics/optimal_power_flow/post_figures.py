"""Figures of the optimal power flow, from opf_results.py and loop_flow.py.

1. prices_case14.png: the fourteen-bus system with every bus colored by its nodal price from
   the DC optimal power flow (MATPOWER manual Sec. 6.2, the multipliers of the balance
   constraints), uncongested and with a rating of 120 MW on the branch from bus 1 to bus 2.
2. wb5_optima.png: the two optima of Bukhsh et al. 2013's five-bus case WB5, the voltage
   magnitudes per bus and the active generation per generator.
3. relaxation_gaps.png: the gap of the SDP and SOCP relaxations to the best known optimum on
   the cases of Bukhsh et al., with the rank of the relaxed matrix.
4. dispatch_case14.png: the dispatch and the cost of the linear and the nonlinear problem on the
   fourteen-bus system, without and with the rating; the nonlinear cost stacked as the linear
   cost, the losses valued at the linear prices, and the rest (the shifted dispatch).
5. linear_case14.png: the linear problem alone, the nodal price at every bus and the output of
   every generator, without and with the rating.
Run:  python studies/statics/optimal_power_flow/post_figures.py   (after opf_results.py)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gridnet.network import read_matpower_case

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
RES = HERE / "results"
DPI = 200
BLUE, ORANGE, GREEN, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
XY14 = np.array([
    [0.0, 0.0], [2.2, 0.0], [5.2, 0.0], [4.6, 2.1], [2.2, 2.1], [2.2, 4.2], [4.6, 3.3],
    [6.2, 3.3], [4.6, 4.6], [3.9, 5.4], [3.0, 5.0], [0.9, 5.4], [1.9, 6.1], [3.6, 6.7],
])

# 1. prices
net14 = read_matpower_case(ROOT / "data" / "matpower" / "case14.m")
summary = json.loads((RES / "summary.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9))
lmps = {v: pd.read_csv(RES / f"lmp_case14_{v}.csv").lmp.values for v in ("uncongested", "congested")}
vmin = min(l.min() for l in lmps.values()); vmax = max(l.max() for l in lmps.values())
for ax, variant in zip(axes, ("uncongested", "congested")):
    lmp = lmps[variant]
    for e, (i, j) in enumerate(net14.edges):
        ax.plot(XY14[[i, j], 0], XY14[[i, j], 1], color="black" if (variant == "congested" and e == 0) else "0.7",
                lw=2.4 if (variant == "congested" and e == 0) else 1.0, ls=(0, (2, 1.2)) if (variant == "congested" and e == 0) else "-")
    gen = net14.bus_type != 1
    sc = ax.scatter(XY14[:, 0], XY14[:, 1], c=lmp, cmap="viridis", vmin=vmin, vmax=vmax, s=[190 if g else 120 for g in gen],
                    edgecolors="black", linewidths=[1.6 if g else 0.6 for g in gen], zorder=3)
    for i, (x, y) in enumerate(XY14):
        ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=7, color="white" if lmp[i] < vmin + 0.6 * (vmax - vmin) else "black", zorder=4)
    s = summary[f"case14_{variant}"]
    ax.text(3.1, -1.1, f"cost {s['objective_dc']:,.0f} dollars per hour" + (f"\ncongestion price {s['congestion_price']:.1f} dollars per megawatt-hour" if variant == "congested" else "\nno congestion"),
            fontsize=7.5, va="top", ha="center")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-0.6, 6.9); ax.set_ylim(-2.4, 7.3)
cb = fig.colorbar(sc, ax=axes, shrink=0.75, pad=0.02)
cb.set_label("nodal price (dollars per megawatt-hour)", fontsize=8); cb.ax.tick_params(labelsize=7)
fig.savefig(OUT / "prices_case14.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

# 2. WB5
wb5 = json.loads((RES / "wb5.json").read_text())
sols = wb5["solutions"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8))
n = len(wb5["bus"]); x = np.arange(n)
for k, (sol, col, lab) in enumerate(zip(sols, [BLUE, ORANGE], ["global optimum", "local optimum"])):
    ax.bar(x + (k - 0.5) * 0.36, sol["vm"], width=0.36, color=col, label=lab)
ax.set_xticks(x); ax.set_xticklabels([str(int(b[0])) for b in wb5["bus"]]); ax.set_xlabel("bus"); ax.set_ylabel("voltage magnitude (per unit)")
ax.set_ylim(0.85, 1.12); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
ng = len(wb5["gen_bus"]); xg = np.arange(ng)
for k, (sol, col) in enumerate(zip(sols, [BLUE, ORANGE])):
    bx.bar(xg + (k - 0.5) * 0.36, sol["pg"], width=0.36, color=col)
bx.set_xticks(xg); bx.set_xticklabels([f"bus {int(b)}" for b in wb5["gen_bus"]]); bx.set_ylabel("active generation (MW)")
fig.tight_layout()
fig.savefig(OUT / "wb5_optima.png", dpi=DPI)
plt.close(fig)

# 3. relaxation gaps
rel = pd.read_csv(RES / "relaxations.csv")
fig, ax = plt.subplots(figsize=(6.0, 3.0))
y = np.arange(len(rel))
for k, (kind, col, lab) in enumerate(zip(["sdp", "socp"], [BLUE, ORANGE], ["semidefinite", "second-order cone"])):
    g = np.clip(rel[f"{kind}_gap_percent"].values, 1e-3, None)
    ax.barh(y + (k - 0.5) * 0.38, g, height=0.38, color=col, label=lab)
    for yi, (gap, rank) in enumerate(zip(rel[f"{kind}_gap_percent"].values, rel[f"{kind}_rank"].values)):
        if kind == "sdp":
            ax.text(max(gap, 1e-3) * 1.15, yi + (k - 0.5) * 0.38, f"rank {int(rank)}", va="center", fontsize=6.5, color="0.3")
ax.set_xscale("log"); ax.set_xlim(1e-3, 100)
ax.set_yticks(y); ax.set_yticklabels(rel["case"].values, fontsize=8)
ax.set_xlabel("gap to the best known optimum (percent)")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")   # the top rows are exact and have no bars
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(OUT / "relaxation_gaps.png", dpi=DPI)
plt.close(fig)

# 4. dispatch and cost on the fourteen-bus system, linear against full model
disp = pd.read_csv(RES / "dispatch_case14.csv")
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.5, 1]})
buses = disp[disp.variant == "uncongested"].bus.values
x = np.arange(len(buses)); w = 0.2
for k, (variant, model, col, hatch, lab) in enumerate([
        ("uncongested", "pg_dc", BLUE, None, "linear, no rating"), ("congested", "pg_dc", BLUE, "///", "linear, 120 MW rating"),
        ("uncongested", "pg_ac", ORANGE, None, "full, no rating"), ("congested", "pg_ac", ORANGE, "///", "full, 120 MW rating")]):
    v = disp[disp.variant == variant][model].values
    ax.bar(x + (k - 1.5) * w, v, width=w, color=col, hatch=hatch, edgecolor="white" if hatch else col, label=lab)
ax.set_xticks(x); ax.set_xticklabels([f"bus {b}" for b in buses]); ax.set_ylabel("output (MW)")
ax.legend(frameon=False, fontsize=7)
for k, variant in enumerate(["uncongested", "congested"]):
    s = summary[f"case14_{variant}"]
    lin, full, loss = s["objective_dc"], s["objective_ac"], s["losses_at_dc_prices"]
    bx.bar(k - 0.2, lin, width=0.36, color=BLUE)
    bx.bar(k + 0.2, lin, width=0.36, color=ORANGE)
    bx.bar(k + 0.2, loss, bottom=lin, width=0.36, color=ORANGE, alpha=0.55)
    bx.bar(k + 0.2, full - lin - loss, bottom=lin + loss, width=0.36, color=ORANGE, alpha=0.3)
    bx.text(k - 0.2, lin + 15, f"{lin:,.0f}", ha="center", fontsize=7)
    bx.text(k + 0.2, full + 15, f"{full:,.0f}", ha="center", fontsize=7)
    bx.text(k + 0.2, lin + loss / 2, f"{loss:,.0f}", ha="center", va="center", fontsize=6.5)
    if full - lin - loss > 40:  # the segment is too thin for a label otherwise (9 dollars with the rating)
        bx.text(k + 0.2, lin + loss + (full - lin - loss) / 2, f"{full - lin - loss:,.0f}", ha="center", va="center", fontsize=6.5)
bx.set_xticks([0, 1]); bx.set_xticklabels(["no rating", "120 MW rating"]); bx.set_ylabel("cost (dollars per hour)")
bx.set_ylim(7000, 8300)
bx.text(1.42, 7900, "losses at the\nlinear prices", fontsize=6.5, va="center")
bx.text(1.42, 8090, "shifted\ndispatch", fontsize=6.5, va="center")
fig.tight_layout()
fig.savefig(OUT / "dispatch_case14.png", dpi=DPI)
plt.close(fig)

# 5. the linear problem on the fourteen-bus system: prices per bus and dispatch, without and with the rating
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.6, 2.9), gridspec_kw={"width_ratios": [1.6, 1]})
xb = np.arange(14)
for k, (variant, hatch, lab) in enumerate([("uncongested", None, "no rating"), ("congested", "///", "120 MW rating")]):
    ax.bar(xb + (k - 0.5) * 0.4, lmps[variant], width=0.4, color=BLUE, hatch=hatch, edgecolor="white" if hatch else BLUE, label=lab)
ax.set_xticks(xb); ax.set_xticklabels([str(b + 1) for b in xb]); ax.set_xlabel("bus")
ax.set_ylabel("nodal price\n(dollars per megawatt-hour)"); ax.set_ylim(34, 42.5)
ax.legend(frameon=False, fontsize=7, loc="upper right")
for k, (variant, hatch, lab) in enumerate([("uncongested", None, "no rating"), ("congested", "///", "120 MW rating")]):
    v = disp[disp.variant == variant]["pg_dc"].values
    bx.bar(x + (k - 0.5) * 0.4, v, width=0.4, color=BLUE, hatch=hatch, edgecolor="white" if hatch else BLUE)
    s = summary[f"case14_{variant}"]
    bx.text(0.98, 0.95 - 0.08 * k, f"{lab}, {s['objective_dc']:,.0f} dollars per hour", transform=bx.transAxes, ha="right", va="top", fontsize=7)
bx.set_xticks(x); bx.set_xticklabels([f"bus {b}" for b in buses]); bx.set_ylabel("output (MW)")
fig.tight_layout()
fig.savefig(OUT / "linear_case14.png", dpi=DPI)
plt.close(fig)
print("wrote", OUT)
