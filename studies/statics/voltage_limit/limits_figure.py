"""Figures and numbers on the reactive limits of the generators.

ieee14_limits_curve.png  Left: the magnitude of bus 14 against the loading factor, without limits
                         (the nose of continuation_figure.py) and with the limits of the case at all
                         five generators, both with the balance shared in proportion to the
                         scheduled generation (gridnet.limits). Right: the turns of the curve with
                         limits, the magnitudes at the five generator buses between Lambda = 1.15
                         and 1.31, with the changes of status marked (Avalos et al. 2009 for the two
                         kinds of turn; Dobson & Lu 1992 for the loss of the operating point at a
                         limit).
The five networks with and without limits are printed and logged in results/limits_numbers.log.

Run:  python studies/statics/voltage_limit/limits_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gridnet.limits import continuation_limited, limit_sensitivity, limited_model, solve_limited
from gridnet.network import from_ppc, read_matpower_dict

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
DPI = 200
BLUE, ORANGE, GREEN, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GENCOL = [GREEN, YELLOW, "#8e5bd0", "#d6336c", "0.35"]
LOG = []


def say(*parts):
    line = " ".join(str(p) for p in parts)
    LOG.append(line)
    print(line, flush=True)


def network(case):
    return from_ppc(read_matpower_dict(ROOT / "data" / "matpower" / f"{case}.m"))


net = network("case14")
n = net.n_bus
free = limited_model(net, qmin=np.full(n, -np.inf), qmax=np.full(n, np.inf), share="generation")
lim = limited_model(net, share="generation")
c0 = continuation_limited(free, lam_start=1.0, step=0.02, step_max=0.05, stop_lam=1.0)
c1 = continuation_limited(lim, lam_start=1.0, step=0.004, step_max=0.004, stop_lam=1.0)
gen = np.flatnonzero(lim.gen)
assert c0.turns and c1.turns, f"a curve ended without a turn: {c0.stopped}, {c1.stopped}"

fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.9), gridspec_kw={"width_ratios": [1.1, 1.0]})
ax.plot(c0.lam, c0.vm[:, 13], color="0.6", lw=1.3, ls="--", label="without limits")
ax.plot(c1.lam, c1.vm[:, 13], color=BLUE, lw=1.6, label="with the limits of the case")
for u in c1.turns:
    ax.plot(u["lam"], c1.vm[u["point"], 13], "s", color="black", ms=4, zorder=5)
ax.plot(c0.lam_max, c0.vm[c0.turns[0]["point"], 13], "s", color="black", ms=4, zorder=5)
ax.set_xlabel("loading factor $\\Lambda$"); ax.set_ylabel("$|V_{14}|$ (per unit)")
ax.set_xlim(0.95, 4.3); ax.set_ylim(0.3, 1.1)
# the three turns of the curve with limits lie within 0.04 of the loading: a zoom inside the nose
k0, k1 = c1.turns[0]["point"], c1.turns[-1]["point"]
seg = slice(max(k0 - 12, 0), min(k1 + 12, len(c1.lam)))
zx = ax.inset_axes([0.22, 0.44, 0.42, 0.30])
zx.plot(c1.lam[seg], c1.vm[seg, 13], color=BLUE, lw=1.6)
offsets = [(6, 3, "left"), (0, -9, "center"), (0, -9, "center")]      # label positions of the turns in order
for u, (dx, dy, ha) in zip(c1.turns, offsets + [(4, 6, "left")] * len(c1.turns)):
    v = c1.vm[u["point"], 13]
    zx.plot(u["lam"], v, "s", color="black", ms=4, zorder=5)
    zx.annotate(f"{u['lam']:.4f}", (u["lam"], v), xytext=(dx, dy),        # corner, minimum, corner: the caption
                textcoords="offset points", fontsize=7, va="center", ha=ha)
lams = [u["lam"] for u in c1.turns]
zx.set_xlim(min(lams) - 0.014, max(lams) + 0.014)
vs = c1.vm[seg, 13][(c1.lam[seg] >= min(lams) - 0.012)]
zx.set_ylim(vs.min() - 0.008, vs.max() + 0.012)
zx.tick_params(labelsize=6.5)
ax.indicate_inset_zoom(zx, edgecolor="0.5")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

for j, b in enumerate(gen):
    bx.plot(c1.lam, c1.vm[:, b], color=GENCOL[j], lw=1.4, label=f"bus {net.bus_id[b]}")
for e in c1.events:
    k = e["point"]
    mk = "o" if e["kind"].endswith("reached") else "D"
    bx.plot(e["lam"], c1.vm[k, e["bus"]], mk, color="black", ms=4, mfc="white" if mk == "D" else "black", zorder=5)
for u in c1.turns:
    bx.axvline(u["lam"], color="0.8", lw=0.8, ls=":")
bx.set_xlim(1.15, 1.31); bx.set_ylim(0.975, 1.1)
bx.set_xlabel("loading factor $\\Lambda$"); bx.set_ylabel("$|V|$ at the generator buses")
bx.plot([], [], "o", color="black", ms=4, label="limit reached")
bx.plot([], [], "D", color="black", mfc="white", ms=4, label="setpoint regained")
bx.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
fig.tight_layout()
fig.savefig(OUT / "ieee14_limits_curve.png", dpi=DPI)
plt.close(fig)

say("case14 with limits: turns", [(round(u["lam"], 4), u["kind"], u["extremum"], int(u.get("bus", -1)) + 1) for u in c1.turns])
say("  events", [(round(e["lam"], 4), e["bus"] + 1, e["kind"]) for e in c1.events])
for t in (0, 2):
    s = limit_sensitivity(lim, c1, turn=t)
    say(f"  sensitivity at turn {t}: margin {s.margin_mw:.1f} MW; MW per MW {np.round(s.per_mw_active, 2).tolist()}; MW per Mvar {np.round(s.per_mw_reactive, 2).tolist()}")

# the state at the first corner (the claim "every magnitude is above 1.00 and the largest angle difference is 11 degrees")
k0 = c1.turns[0]["point"]
dth = np.degrees(np.abs(c1.va[k0][net.from_bus] - c1.va[k0][net.to_bus]))
say(f"  at the first corner, Lambda {c1.lam[k0]:.4f}: smallest magnitude {c1.vm[k0].min():.4f} at bus {int(np.argmin(c1.vm[k0])) + 1}; "
    f"largest angle difference {dth.max():.2f} degrees on branch {int(net.from_bus[np.argmax(dth)]) + 1}-{int(net.to_bus[np.argmax(dth)]) + 1}")
# the one generator that starts at a limit: bus 1 without its lower reactive limit, and without any (1.296 and 1.78)
for label, qmin1, qmax1 in (("without the lower limit of bus 1", -np.inf, None), ("without any limit at bus 1", -np.inf, np.inf)):
    qmin_v, qmax_v = lim.qmin.copy(), lim.qmax.copy()
    qmin_v[0] = qmin1
    if qmax1 is not None:
        qmax_v[0] = qmax1
    cv = continuation_limited(limited_model(net, qmin=qmin_v, qmax=qmax_v, share="generation"), lam_start=1.0, step=0.004, step_max=0.004, stop_lam=1.0)
    say(f"  {label}: turns {[(round(u['lam'], 4), u['kind'], u['extremum']) for u in cv.turns]}")

for case in ("case14", "case118", "case300", "case2383wp", "case9241pegase"):
    nt = network(case)
    m0 = limited_model(nt, qmin=np.full(nt.n_bus, -np.inf), qmax=np.full(nt.n_bus, np.inf), share="generation")
    m1 = limited_model(nt, share="generation")
    base = solve_limited(m1, 1.0)
    assert base.converged, (case, base.iterations)
    a = continuation_limited(m0, lam_start=1.0, step=0.1, stop_lam=1e9)
    b = continuation_limited(m1, lam_start=1.0, step=0.02, stop_lam=1e9)
    rising = [e for e in b.events if e["point"] <= b.turns[0]["point"]] if b.turns else b.events
    fixed = int(np.sum(m1.gen & np.isclose(m1.qmax, m1.qmin)))
    say(f"{case}: generator buses {int(m1.gen.sum())} (zero reactive range {fixed}); at a limit at the base loading {int(np.sum(base.status != 0))}; "
        f"changes of status before the first turn {len(rising)}; limit without {a.lam_max:.4f} ({a.end}), with {b.lam_first:.4f} ({b.first}), largest on the traced part (stopped at the first turn) {b.lam_max:.4f}; "
        f"margin without {(a.lam_max - 1) * nt.pd.sum() * nt.base_mva:,.0f} MW, with {(b.lam_first - 1) * nt.pd.sum() * nt.base_mva:,.0f} MW")

(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "limits_numbers.log").write_text("\n".join(LOG) + "\n")
