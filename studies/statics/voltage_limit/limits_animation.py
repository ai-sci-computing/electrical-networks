"""Animation: the fourteen-bus system under growing loading with the reactive
limits of its generators enforced.

The curve is that of gridnet.limits.continuation_limited (shared active balance with shares in
proportion to the scheduled generation, the limits of the case at all five generators), traced
with a small step, from the base loading through every change of status to the last turn of
the loading and a little beyond. Left, the network with the magnitude at every bus as its
color and the generator buses as squares, framed by their status. Right, the magnitudes at the
generator buses against the loading as far as the curve has come, and the reactive output of
every generator between its limits.

Sources: Avalos, Canizares, Milano & Conejo 2009 for the status of a generator (holding its
setpoint inside its limits, or at a limit with the voltage on the admissible side) and for the
two kinds of turn; Dobson & Lu 1992 for the turn at a limit; the layout of the network is the
hand layout of continuation_figure.py after the standard one-line diagram.

Run:  python studies/statics/voltage_limit/limits_animation.py   (writes figures/ieee14_limits.gif and .mp4)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection

from gridnet.limits import continuation_limited, limited_model
from gridnet.network import from_ppc, read_matpower_dict

HERE = Path(__file__).parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
STATUS_COLOR = {0: "black", 1: ORANGE, -1: BLUE}
STATUS_TEXT = {0: "holds its setpoint", 1: "at its upper limit", -1: "at its lower limit"}

net = from_ppc(read_matpower_dict(HERE.parents[2] / "data" / "matpower" / "case14.m"))
model = limited_model(net, share="generation")
curve = continuation_limited(model, lam_start=1.0, step=0.004, step_max=0.004, stop_lam=1.22)
gen = np.flatnonzero(model.gen)
events = {}                                   # point -> the events located there (several may share one)
for e in curve.events:
    events.setdefault(e["point"], []).append(e)
assert curve.turns, f"the curve ended without a turn: {curve.stopped}"
last = curve.turns[-1]["point"]
print("turns:", [(round(u["lam"], 5), u["kind"], u["extremum"]) for u in curve.turns], "points", len(curve.lam))

# frames: the points of the curve, thinned to an even pace along it, every event kept and held
path = np.r_[0, np.cumsum(np.hypot(np.diff(curve.lam) / 0.3, np.linalg.norm(np.diff(curve.vm[:, gen], axis=0), axis=1) / 0.2))]
wanted = np.linspace(0, path[-1], 150)
frames = sorted(set(np.searchsorted(path, wanted).clip(0, len(path) - 1).tolist()) | set(events))
frames = [k for k in frames for _ in range(8 if k in events else 1)]
frames += [frames[-1]] * 12

XY = np.array([
    [0.0, 0.0], [2.2, 0.0], [5.2, 0.0], [4.6, 2.1], [2.2, 2.1], [2.2, 4.2], [4.6, 3.3],
    [6.2, 3.3], [4.6, 4.6], [3.9, 5.4], [3.0, 5.0], [0.9, 5.4], [1.9, 6.1], [3.6, 6.7],
])
fig = plt.figure(figsize=(9.0, 4.7))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[1.35, 1.0], hspace=0.42, wspace=0.18,
                      left=0.03, right=0.97, top=0.9, bottom=0.11)
ax = fig.add_subplot(gs[:, 0]); bx = fig.add_subplot(gs[0, 1]); cx = fig.add_subplot(gs[1, 1])

# --- the network
ax.add_collection(LineCollection([(XY[i], XY[j]) for i, j in zip(net.from_bus, net.to_bus)], colors="0.6", linewidths=1.2, zorder=1))
vmin, vmax = 0.94, 1.10
load_bus = np.flatnonzero(~model.gen)
nodes = ax.scatter(XY[load_bus, 0], XY[load_bus, 1], c=curve.vm[0, load_bus], cmap="viridis", vmin=vmin, vmax=vmax, s=150,
                   edgecolors="0.3", linewidths=0.6, zorder=3)
gens = ax.scatter(XY[gen, 0], XY[gen, 1], c=curve.vm[0, gen], cmap="viridis", vmin=vmin, vmax=vmax, s=260, marker="s",
                  edgecolors="black", linewidths=2.2, zorder=3)
for i in range(net.n_bus):
    ax.text(XY[i, 0] + 0.36, XY[i, 1] + 0.3, str(i + 1), fontsize=8, color="0.2", zorder=4)
for st, y in ((0, 8.3), (1, 7.9), (-1, 7.5)):
    ax.scatter([-0.45], [y], s=70, marker="s", facecolors="white", edgecolors=STATUS_COLOR[st], linewidths=2)
    ax.text(-0.15, y, "generator " + STATUS_TEXT[st], fontsize=7.5, va="center")
ax.set_xlim(-0.9, 7.0); ax.set_ylim(-0.8, 8.6); ax.set_aspect("equal"); ax.axis("off")
cb = fig.colorbar(nodes, ax=ax, orientation="horizontal", fraction=0.04, pad=0.0, shrink=0.6)
cb.set_label("voltage magnitude (per unit)", fontsize=8); cb.ax.tick_params(labelsize=7)
title = fig.suptitle("", fontsize=11, x=0.03, ha="left")
note = fig.text(0.97, 0.955, "", fontsize=8.5, ha="right", color="0.25")

# --- the magnitudes at the generator buses against the loading
cols = [GREEN, YELLOW, "#8e5bd0", "#d6336c", "0.35"]          # the five buses; blue and orange are kept for the status
lines = [bx.plot([], [], color=c, lw=1.5, label=f"bus {net.bus_id[b]}")[0] for b, c in zip(gen, cols)]
dots = [bx.plot([], [], "o", color=c, ms=4.5)[0] for c in cols]
for u in curve.turns:
    bx.axvline(u["lam"], color="0.8", lw=0.8, ls=":")
bx.set_xlim(1.1, curve.lam.max() + 0.01); bx.set_ylim(0.97, 1.10)
bx.set_xlabel("loading factor $\\Lambda$", fontsize=8.5); bx.set_ylabel("$|V|$ at the generators", fontsize=8.5)
bx.tick_params(labelsize=7.5); bx.legend(frameon=False, fontsize=7, ncol=5, loc="lower left", handlelength=1.2, columnspacing=0.9)

# --- the reactive output of the generators between their limits
base = net.base_mva
rows = np.arange(len(gen))[::-1]
for r, b in zip(rows, gen):
    cx.barh(r, (model.qmax[b] - model.qmin[b]) * base, left=model.qmin[b] * base, height=0.62, color="0.92", edgecolor="0.6", lw=0.7)
bars = cx.barh(rows, np.zeros(len(gen)), left=model.qmin[gen] * base, height=0.62, color="0.45")
cx.set_yticks(rows); cx.set_yticklabels([f"bus {net.bus_id[b]}" for b in gen], fontsize=7.5)
cx.set_xlabel("reactive output between the limits (megavar)", fontsize=8.5); cx.tick_params(labelsize=7.5)
cx.set_xlim(-45, 55)
cx.axvline(0, color="0.5", lw=0.6)
marks = [cx.plot([], [], "|", color="black", ms=14, mew=1.6)[0] for _ in gen]

state = {"text": ""}


def draw(k):
    vm, st, q = curve.vm[k], curve.status[k], curve.qgen[k]
    nodes.set_array(vm[load_bus]); gens.set_array(vm[gen])
    gens.set_edgecolors([STATUS_COLOR[int(s)] for s in st[gen]])
    for j, b in enumerate(gen):
        lines[j].set_data(curve.lam[: k + 1], curve.vm[: k + 1, b])
        dots[j].set_data([curve.lam[k]], [vm[b]])
        bars[j].set_width((q[b] - model.qmin[b]) * base)
        bars[j].set_color({0: "0.45", 1: ORANGE, -1: BLUE}[int(st[b])])
        marks[j].set_data([q[b] * base], [rows[j]])
    passed = [e for p, es in events.items() if p <= k for e in es]
    if passed:
        e = passed[-1]
        state["text"] = f"bus {net.bus_id[e['bus']]}: {e['kind']} at $\\Lambda$ = {e['lam']:.4f}"
    turn = next((u for u in curve.turns if u["point"] == k), None)
    note.set_text(state["text"] + ("   the loading turns" if turn else ""))
    title.set_text(f"Fourteen buses, loading factor $\\Lambda$ = {curve.lam[k]:.3f}")
    return []


anim = FuncAnimation(fig, draw, frames=frames, blit=False)
anim.save(OUT / "ieee14_limits.gif", writer=PillowWriter(fps=12), dpi=100)
try:
    anim.save(OUT / "ieee14_limits.mp4", writer=FFMpegWriter(fps=12, bitrate=1800), dpi=150)
except Exception as err:                                  # ffmpeg missing or failing: the gif is the deliverable   # noqa: BLE001  ffmpeg missing or failing: the gif is the deliverable
    print("no mp4:", type(err).__name__)
draw(last); fig.savefig(OUT / "ieee14_limits_last_turn.png", dpi=150)
draw(curve.turns[0]["point"]); fig.savefig(OUT / "ieee14_limits_first_turn.png", dpi=150)
print("wrote", OUT, "frames", len(frames))
