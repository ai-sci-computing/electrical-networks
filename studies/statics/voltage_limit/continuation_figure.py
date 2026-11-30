"""Figures of the power flow and its solutions and of the loading limit.

Since 2026-09-30 the network figures (2 to 7) are computed in the model with a shared active
balance (gridnet.limits, shares in proportion to the scheduled generation, no reactive limits;
Van Cutsem & Vournas 1998, Sec. 6.5.4, and Avalos et al. 2009, eq. (13)). The single slack
bus of MATPOWER is the special case of one balancing bus, in which the tests compare. The
numbers are printed at the end and logged in results/statics_numbers.log.

1. two_bus_curve.png: the two-bus system, |V_2| against the load with both
   roots of the quadratic, Newton's solutions from a flat start on the high
   branch and from a low start on the low one. two_bus_fold.png: the same
   curve against the loading factor, with the fold from the direct method (checked against
   the closed form of the nose, also in tests/test_continuation.py) and the region beyond
   it shaded, without Newton's markers. two_bus_boundary.png: the plane of the loads with
   the parabola on which the Jacobian is singular,
   the loading ray and the left null vector at the fold as the normal of the parabola.
2. newton_convergence.png: max mismatch per Newton iteration from the flat start on the
   118-, 300-, 2,383- and 9,241-bus cases (MATPOWER manual Sec. 4.1; PEGASE from Josz et
   al. 2016), the slope doubling of quadratic convergence.
3. ieee14_operating_point.png: the fourteen-bus network at its base case, magnitudes as
   node color, active flows as edge widths, generators marked.
4. ieee14_nose.png: the magnitudes of all fourteen buses against the loading factor
   through the nose and down the low branch (Ajjarapu & Christy 1992), with the fold from
   the point-of-collapse method (Canizares & Alvarado 1993).
5. ieee14_singular_value.png: the smallest singular value of the Jacobian along the
   curve, zero at the fold.
6. ieee14_whole_curve.png: the solution curve traced on past the base loading down the
   low-voltage branch, through lambda = 0 to a second fold at negative loading and back
   to lambda = 0, where |V_14| reaches zero and the polar tracing ends; continued in
   rectangular coordinates (gridnet.continuation.continuation_rectangular, which passes
   V_14 = 0) the curve is one closed loop with eight folds that crosses lambda = 1 four
   times, at the operating point, the low-voltage solution and two solutions with bus 14
   near zero; in the single-slack model these four are rows of the certified real
   solutions of studies/statics/solution_set (ieee14_ac_solutions_real.csv).
7. ieee14_margin_sensitivity.png: megawatts of loading margin per megawatt and per
   megavar injected at each bus, from the left null vector at the fold (Greene, Dobson &
   Alvarado 1997, eq. (7), gridnet.continuation.margin_sensitivity).
Run:  python studies/statics/voltage_limit/continuation_figure.py   (needs data/matpower/)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from gridnet.admittance import bus_admittance
from gridnet.continuation import continuation_rectangular, fold_point
from gridnet.limits import (
    _System,
    continuation_limited,
    fold_direct,
    limit_sensitivity,
    limited_model,
    newton_history,
    sigma_min_along,
    solve_limited,
)
from gridnet.network import Network, from_ppc, read_matpower_dict
from gridnet.powerflow import newton_raphson

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
DPI = 200
BLUE, ORANGE, GREEN, YELLOW, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"


def load(case):
    """The case and the angle of its reference bus in radians (the voltage setpoints are
    `limited_model`'s default, VG of the in-service generators and one elsewhere)."""
    ppc = read_matpower_dict(ROOT / "data" / "matpower" / f"{case}.m")
    net = from_ppc(ppc)
    ref = int(np.flatnonzero(net.bus_type == 3)[0])
    return net, float(np.deg2rad(ppc["bus"][ref, 8]))


def two_bus(p, q, x):
    return Network(
        base_mva=100.0, bus_id=np.array([1, 2]), bus_type=np.array([3, 1]),
        pd=np.array([0.0, p]), qd=np.array([0.0, q]), gs=np.zeros(2), bs=np.zeros(2),
        from_bus=np.array([0]), to_bus=np.array([1]), r=np.array([0.0]), x=np.array([x]), b=np.array([0.0]),
        tap=np.ones(1), shift=np.zeros(1), status=np.ones(1, dtype=int), rate_a=np.zeros(1),
    )


class LimitedPoint:
    """One point of a curve, in the shape `sigma_min_along` reads."""

    def __init__(self, curve, k):
        self.lam, self.vm, self.va = curve.lam[[k]], curve.vm[[k]], curve.va[[k]]
        self.kappa, self.status = curve.kappa[[k]], curve.status[[k]]



# =====================================================================================
# 1. Two buses
# =====================================================================================
x, tanphi = 0.2, 0.5                              # load P + jQ with Q = 0.5 P behind x = 0.2
P = np.linspace(0, 1.8, 600)
Q = tanphi * P
a = 1 - 2 * Q * x
disc = a**2 - 4 * x**2 * (P**2 + Q**2)
ok = disc >= 0
hi = np.sqrt((a[ok] + np.sqrt(disc[ok])) / 2)
lo = np.sqrt((a[ok] - np.sqrt(disc[ok])) / 2)
fold2 = fold_point(two_bus(1.0, tanphi, x), lam0=0.5)
p_max, v_nose = fold2.lam, fold2.vm[1]
assert abs(p_max - (np.sqrt(1 + tanphi**2) - tanphi) / (2 * x)) < 1e-8

def two_bus_curve_figure():
    """Both branches with Newton's solutions from the two starts."""
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(P[ok], hi, color=BLUE, lw=1.6, label="high-voltage solution")
    ax.plot(P[ok], lo, color=BLUE, lw=1.6, ls="--", label="low-voltage solution")
    for p in np.linspace(0.15, 1.5, 10):
        net = two_bus(p, tanphi * p, x)
        s_hi = newton_raphson(net, vm0=np.ones(2), va0=np.zeros(2))
        s_lo = newton_raphson(net, vm0=np.array([1.0, 0.1]), va0=np.array([0.0, -0.6]))   # from 0.3 Newton diverges at the two lightest loads
        assert s_hi.converged and s_lo.converged, p
        ax.plot(p, s_hi.vm[1], "o", color=ORANGE, ms=4.5, zorder=5)
        ax.plot(p, s_lo.vm[1], "o", color=ORANGE, ms=4.5, mfc="white", zorder=5)
    ax.plot([], [], "o", color=ORANGE, ms=4.5, label="Newton from a flat start")
    ax.plot([], [], "o", color=ORANGE, ms=4.5, mfc="white", label="Newton from a low start")
    ax.set_xlabel("active load $P_2$ (per unit), with $Q_2 = P_2/2$ and $x_{12} = 0.2$")
    ax.set_ylabel("$|V_2|$ (per unit)")
    ax.set_xlim(0, 1.8); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7.5, loc="center left")     # between the branches, off the data
    fig.tight_layout()
    fig.savefig(OUT / "two_bus_curve.png", dpi=DPI)
    plt.close(fig)


def two_bus_fold_figure():
    """The same curve against the loading factor (base load P_2 = 1, Q_2 = 1/2, so the
    axis values are those of two_bus_curve.png), with the fold from the direct method and the
    region beyond it, where the quadratic has no real root."""
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.axvspan(p_max, 1.8, color="0.93", lw=0)
    ax.plot(P[ok], hi, color=BLUE, lw=1.6, label="high-voltage solution")
    ax.plot(P[ok], lo, color=BLUE, lw=1.6, ls="--", label="low-voltage solution")
    ax.plot(p_max, v_nose, "s", color="black", ms=5, zorder=6, label="fold")
    ax.axvline(p_max, color="0.6", ls=":", lw=0.9)
    ax.text(p_max - 0.02, 0.97, f"$\\Lambda_{{\\max}} = {p_max:.3f}$", ha="right", va="top", fontsize=8.5)
    ax.text((p_max + 1.8) / 2, 0.5, "no solution", ha="center", va="center", fontsize=8, color="0.35", rotation=90)
    ax.set_xlabel("loading factor $\\Lambda$, with $P_2 = 1$, $Q_2 = 1/2$ and $x_{12} = 0.2$")
    ax.set_ylabel("$|V_2|$ (per unit)")
    ax.set_xlim(0, 1.8); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7.5, loc="center left")
    fig.tight_layout()
    fig.savefig(OUT / "two_bus_fold.png", dpi=DPI)
    plt.close(fig)


def two_bus_boundary_figure():
    """The plane of the loads of the two-bus system. The quadratic in zeta = |V_2|^2 has
    real roots while 1 - 4 x Q - 4 x^2 P^2 >= 0, so the loads with a solution lie under the parabola
    Q = 1/(4x) - x P^2, the bifurcation set, on which the Jacobian is singular. The loading ray of
    the base load meets it at Lambda_max, and the left null vector w of the Jacobian there, from
    fold_point, is drawn as computed: it is the normal of the parabola (Greene, Dobson & Alvarado
    1997, the remark after eq. 5; tests/test_continuation.py checks it against the gradient)."""
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    Pb = np.linspace(0, 2.9, 400)
    Qb = 1 / (4 * x) - x * Pb**2
    ax.fill_between(Pb, Qb, 1.75, color="0.93", lw=0)
    ax.fill_between(Pb, -0.5, Qb, color=BLUE, alpha=0.10, lw=0)
    ax.plot(Pb, Qb, color=BLUE, lw=1.6)
    hit = np.array([p_max, tanphi * p_max])
    ax.plot([0, hit[0]], [0, hit[1]], color="0.25", lw=1.1)
    ax.plot(1.0, tanphi, "o", color="0.25", ms=4.5, zorder=5)
    ax.plot(*hit, "s", color="black", ms=5, zorder=6)
    w = np.asarray(fold2.w, dtype=float)
    w = w / np.linalg.norm(w)
    if w @ np.array([2 * x * hit[0], 1.0]) < 0:          # outward, toward the loads without a solution
        w = -w
    t = np.array([w[1], -w[0]])                           # the tangent of the boundary at the fold
    ax.plot(*np.c_[hit - 0.45 * t, hit + 0.45 * t], color="0.45", lw=0.9, ls="--")
    ax.annotate("", xy=hit + 0.5 * w, xytext=hit, arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 1.6})
    ax.text(*(hit + 0.5 * w + [0.05, 0.02]), r"$\nu$", color=ORANGE, fontsize=10, va="center")
    ax.text(1.0 + 0.06, tanphi - 0.09, "$\\Lambda = 1$", fontsize=8.5)
    ax.text(hit[0] + 0.13, hit[1] + 0.01, f"$\\Lambda_{{\\max}} = {p_max:.3f}$", fontsize=8.5, va="bottom")
    ax.text(0.55, -0.22, "two solutions", fontsize=8.5, color=BLUE)
    ax.text(1.9, 1.35, "no solution", fontsize=8.5, color="0.35")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlim(0, 2.9); ax.set_ylim(-0.5, 1.75)
    ax.set_xlabel("active load $\\Lambda P_2$ (per unit)")
    ax.set_ylabel("reactive load $\\Lambda Q_2$ (per unit)")
    fig.tight_layout()
    fig.savefig(OUT / "two_bus_boundary.png", dpi=DPI)
    plt.close(fig)


two_bus_curve_figure()
two_bus_fold_figure()
two_bus_boundary_figure()

# =====================================================================================
# The shared model of a case, without reactive limits
# =====================================================================================
def shared(case):
    net, tref = load(case)
    n = net.n_bus
    return net, limited_model(net, qmin=np.full(n, -np.inf), qmax=np.full(n, np.inf),
                              share="generation", theta_ref=tref)


LOG = []


def say(*parts):
    line = " ".join(str(p) for p in parts)
    LOG.append(line)
    print(line, flush=True)


# =====================================================================================
# 2. Newton's convergence
# =====================================================================================
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for case, col in [("case118", BLUE), ("case300", ORANGE), ("case2383wp", GREEN), ("case9241pegase", YELLOW)]:
    net, model = shared(case)
    full = newton_history(model, 1.0, max_iter=8)
    hist = []
    for h in full:
        hist.append(max(h, 1e-16))
        at_floor = len(hist) > 1 and hist[-2] < 1e-9 and hist[-1] > 0.1 * hist[-2]
        if h < 1e-13 or at_floor:
            break                                    # converged, or stalled at the rounding floor
    if at_floor:
        hist.pop()                                   # the point at the floor is the previous one
    ax.semilogy(range(len(hist)), hist, "o-", color=col, ms=4, lw=1.3, label=f"{net.n_bus:,} buses")
    say(f"newton {case}: mismatch per iteration", " ".join(f"{h:.1e}" for h in hist))
ax.set_xlabel("Newton iteration from the flat start")
ax.set_ylabel("largest power mismatch (per unit)")
ax.set_ylim(1e-15, 1e3)                         # PEGASE starts at 530 per unit
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "newton_convergence.png", dpi=DPI)
plt.close(fig)

# =====================================================================================
# 3. The fourteen-bus operating point
# =====================================================================================
net14, model14 = shared("case14")
sol14 = solve_limited(model14, 1.0, tol=1e-12)
assert sol14.converged
Y, Yf, Yt = bus_admittance(net14, return_branch_matrices=True)
V = sol14.vm * np.exp(1j * sol14.va)
Sf = (Yf @ V).conj() * V[net14.from_bus]              # from-end complex flow per branch (manual eq. 3.15)
St = (Yt @ V).conj() * V[net14.to_bus]
eta = np.degrees(np.abs(sol14.va[net14.from_bus] - sol14.va[net14.to_bus]))
pgen = net14.pg + sol14.kappa * model14.share
say("operating point 14: iterations", sol14.iterations, "balancing power MW", round(sol14.kappa * 100, 3),
    "shares", np.round(model14.share[model14.gen], 4))
say("  magnitudes min", round(sol14.vm.min(), 4), "at bus", int(np.argmin(sol14.vm)) + 1, "max", round(sol14.vm.max(), 4),
    "at bus", int(np.argmax(sol14.vm)) + 1, "; angle of bus 14 deg", round(np.degrees(sol14.va[13]), 2),
    "; largest difference deg", round(eta.max(), 2), "on branch", (int(net14.from_bus[eta.argmax()]) + 1, int(net14.to_bus[eta.argmax()]) + 1))
say("  generation pu at buses 1, 2:", np.round(pgen[[0, 1]], 4), "; losses pu", round(float((Sf + St).real.sum()), 4),
    "; demand pu", round(float(net14.pd.sum()), 4), "; reactive outputs pu", np.round(sol14.qgen[model14.gen], 3))
_lower = np.arange(5)                                     # buses 1 to 5, the meshed part below the three transformers 4-7, 4-9, 5-6
say("  load of buses 1 to 5:", round(float(net14.pd[_lower].sum() * net14.base_mva), 1), "of", round(float(net14.pd.sum() * net14.base_mva), 1),
    "MW, share", round(float(net14.pd[_lower].sum() / net14.pd.sum()), 3))
XY = np.array([  # hand layout after the standard one-line diagram of the IEEE 14-bus system; bus 7 right of
    # the line from 4 to 9, so that branch 4-9 is not hidden under 4-7 and 7-9
    [0.0, 0.0], [2.2, 0.0], [5.2, 0.0], [4.6, 2.1], [2.2, 2.1], [2.2, 4.2], [5.4, 3.3],
    [6.6, 3.3], [4.6, 4.6], [3.9, 5.4], [3.0, 5.0], [0.9, 5.4], [1.9, 6.1], [3.6, 6.7],
])
fig, ax = plt.subplots(figsize=(4.8, 4.6))
segs = [(XY[i], XY[j]) for i, j in zip(net14.from_bus, net14.to_bus)]
widths = 0.6 + 6.0 * np.abs(Sf.real) / np.abs(Sf.real).max()
ax.add_collection(LineCollection(segs, colors="0.55", linewidths=widths, zorder=1))
for (i, j), s_ in zip(zip(net14.from_bus, net14.to_bus), Sf.real):        # arrow in the direction of the flow
    if abs(s_) < 1e-6:
        continue                                         # no active flow (7-8, to the synchronous condenser at bus 8)
    a_, b_ = (XY[i], XY[j]) if s_ >= 0 else (XY[j], XY[i])
    m = 0.55 * a_ + 0.45 * b_
    d = (b_ - a_) / np.linalg.norm(b_ - a_)
    ax.annotate("", xy=m + 0.12 * d, xytext=m - 0.12 * d, arrowprops={"arrowstyle": "-|>", "color": "0.35", "lw": 0.8}, zorder=2)
gen = net14.bus_type != 1
sc = ax.scatter(XY[:, 0], XY[:, 1], c=sol14.vm, cmap="viridis", vmin=1.0, vmax=1.1, s=[180 if g else 110 for g in gen],
                marker="o", edgecolors="black", linewidths=[1.6 if g else 0.6 for g in gen], zorder=3)
for i, (px, py) in enumerate(XY):
    ax.text(px, py, str(i + 1), ha="center", va="center", fontsize=7.5, color="white" if sol14.vm[i] < 1.06 else "black", zorder=4)
cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
cb.set_label("voltage magnitude (per unit)", fontsize=8); cb.ax.tick_params(labelsize=7.5)
ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim(-0.6, 6.9); ax.set_ylim(-0.6, 7.3)
fig.tight_layout()
fig.savefig(OUT / "ieee14_operating_point.png", dpi=DPI)
plt.close(fig)

# =====================================================================================
# 4. The nose of the fourteen-bus system, and 5. the singular value
# =====================================================================================
res = continuation_limited(model14, lam_start=1.0, step=0.05, step_max=0.1, stop_lam=1.0)
assert res.end == "fold" and len(res.turns) == 1
nose = res.turns[0]["point"]
lam_max = res.lam_max
pq = np.flatnonzero(net14.bus_type == 1)
order = np.argsort(res.vm[nose, pq])
eta_nose = np.degrees(np.abs(res.va[nose][net14.from_bus] - res.va[nose][net14.to_bus]))
say("nose 14: Lambda_max", f"{lam_max:.6f}", "; bus 14 from", round(res.vm[0, 13], 3), "to", round(res.vm[nose, 13], 3),
    "; lowest at the nose bus", int(pq[order[0]]) + 1, "at", round(res.vm[nose, pq[order[0]]], 3),
    "; largest difference deg", round(eta_nose.max(), 1), "on branch",
    (int(net14.from_bus[eta_nose.argmax()]) + 1, int(net14.to_bus[eta_nose.argmax()]) + 1),
    "; balancing power at the nose MW", round(res.kappa[nose] * 100, 1))
fig, ax = plt.subplots(figsize=(4.8, 3.4))
cmap = plt.get_cmap("viridis")
label_y = res.vm[-1, pq].copy()                    # labels at the low-branch end, pushed apart where they overlap
for _ in range(50):
    idx = np.argsort(label_y)
    for a_, b_ in itertools.pairwise(idx):
        if label_y[b_] - label_y[a_] < 0.035:
            mid = (label_y[a_] + label_y[b_]) / 2
            label_y[a_], label_y[b_] = mid - 0.0175, mid + 0.0175
for rank, i in enumerate(pq[order]):
    col = cmap(0.15 + 0.7 * rank / max(len(pq) - 1, 1))
    ax.plot(res.lam, res.vm[:, i], color=col, lw=1.3)
    ax.text(res.lam[-1] - 0.03, label_y[list(pq).index(i)], str(i + 1), fontsize=6.5, ha="right", va="center", color=col)
for i in np.flatnonzero(net14.bus_type != 1):
    ax.plot(res.lam, res.vm[:, i], color="0.75", lw=0.9)
ax.plot(lam_max, res.vm[nose, pq].min(), "s", color="black", ms=5, zorder=6)
ax.axvline(lam_max, color="0.7", ls=":", lw=0.9)
ax.text(lam_max - 0.03, 1.08, f"$\\Lambda_{{\\max}} = {lam_max:.3f}$", ha="right", va="top", fontsize=8.5)
ax.set_xlabel("loading factor $\\Lambda$")
ax.set_ylabel("voltage magnitude (per unit)")
ax.set_xlim(0.8, 4.3); ax.set_ylim(0, 1.12)
fig.tight_layout()
fig.savefig(OUT / "ieee14_nose.png", dpi=DPI)
plt.close(fig)

# the two branches told apart in the Jacobian: the V-Q sensitivity of the load buses from dF (until 2026-10-29 from the
# single-slack power-flow Jacobian, manual eq. 4.4, the diagonal of (J_QV - J_Qtheta J_Ptheta^-1 J_PV)^-1), the response of a magnitude to reactive power
# injected at its bus (Kundur 1994, eqs. 14.8-14.10), and the sign of the determinant of the angle block J_Ptheta
from gridnet.powerflow import jacobian as pf_jacobian

_ref14 = int(np.flatnonzero(net14.bus_type == 3)[0])
_pvpq = np.flatnonzero(net14.bus_type != 3)
_pq = np.flatnonzero(net14.bus_type == 1)


def _blocks(k):
    J = pf_jacobian(Y, res.vm[k] * np.exp(1j * res.va[k]), _pvpq, _pq)
    a = len(_pvpq)
    return J[:a, :a], J[:a, a:], J[a:, :a], J[a:, a:]


def vq_state(status, vm, va, kappa, lam):
    """The V-Q sensitivity from dF, the Jacobian of the equations with the shared balance (the column
    of kappa) and the generators' status at a state: the response of the magnitude at load bus i to reactive power
    injected there, the entry of dF^-1 in the row of |V_i| and the column of the reactive balance at i."""
    sysm = _System(model14, status)
    x = sysm.join(vm, va, kappa)
    _, Vk, _ = sysm.F(x, float(lam))
    Jinv = np.linalg.inv(sysm.jac(Vk)[0])
    rows = {int(b): i for i, b in enumerate(sysm.mag)}
    return np.array([Jinv[sysm.pos_mag[int(b)], sysm.n + rows[int(b)]] for b in _pq])


def vq_sensitivity(k):
    """The V-Q sensitivity at point k of the curve."""
    return vq_state(res.status[k], res.vm[k], res.va[k], res.kappa[k], res.lam[k])


det_sign = np.array([np.sign(np.linalg.det(_blocks(k)[0])) for k in range(len(res.lam))])
change = [k for k in range(nose, len(res.lam) - 1) if det_sign[k] != det_sign[k + 1]]
say("V-Q sensitivity 14 at the load buses: base high branch", np.round(vq_sensitivity(0), 3), "; last traced point of the low branch (Lambda",
    round(res.lam[-1], 3), ")", np.round(vq_sensitivity(len(res.lam) - 1), 3), "; just past the fold (Lambda", round(res.lam[nose + 1], 3), ")",
    int((vq_sensitivity(nose + 1) < 0).sum()), "of", len(_pq), "negative")
for k in change:
    say("  det of the angle block changes sign on the low branch between Lambda", round(res.lam[k], 3), "and", round(res.lam[k + 1], 3),
        "; difference across branch 5-6 there", round(float(np.degrees(abs(res.va[k + 1][4] - res.va[k + 1][5]))), 1), "degrees")
sigma = sigma_min_along(model14, res)
say("singular value 14: at the base", round(sigma[0], 3), "; at the nose", f"{sigma[nose]:.1e}", "; back at Lambda = 1 on the low branch",
    round(sigma[-1], 3), "(Lambda", round(res.lam[-1], 3), ")")
fig, ax = plt.subplots(figsize=(4.6, 3.0))
up = np.arange(len(res.lam)) <= nose
ax.plot(res.lam[up], sigma[up], color=BLUE, lw=1.4, label="high-voltage branch")
ax.plot(res.lam[~up], sigma[~up], color=BLUE, lw=1.4, ls="--", label="low-voltage branch")
ax.plot(lam_max, 0, "s", color="black", ms=5, zorder=6, label="fold")
ax.set_xlabel("loading factor $\\Lambda$")
ax.set_ylabel("smallest singular value of $dF$")
ax.set_ylim(bottom=0)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "ieee14_singular_value.png", dpi=DPI)
plt.close(fig)

# the folds of the five networks
for case in ("case14", "case118", "case300", "case2383wp", "case9241pegase"):
    net, model = shared(case)
    c = continuation_limited(model, lam_start=1.0, step=0.1, stop_lam=1e9)
    k = c.turns[0]["point"]
    sv = sigma_min_along(model, LimitedPoint(c, k)) if net.n_bus <= 3500 else [float("nan")]
    say(f"fold {case}: Lambda_max {c.lam_max:.6f} ({c.end}); operates at {1 / c.lam_max:.3f} of its limit; smallest singular value at the fold {sv[0]:.1e}")
    if case in ("case14", "case300"):     # "from such a start the iteration has to be damped": the direct method from the traced point before the fold
        st = {}
        df = fold_direct(model, c.status[k - 1], c.vm[k - 1], c.va[k - 1], c.kappa[k - 1], float(c.lam[k - 1]), stats=st)
        a = np.array(st.get("alphas", []))
        say(f"  direct method from the traced point at Lambda {c.lam[k - 1]:.4f}: {'converged' if df.converged else 'NOT converged'} to {df.lam:.6f} "
            f"in {df.iterations} steps, {int((a < 1).sum())} of them damped (smallest step length {a.min() if len(a) else float('nan'):.3g})")

# =====================================================================================
# 6. The whole curve, and 7. the sensitivity of the margin
# =====================================================================================
whole = continuation_limited(model14, lam_start=1.0, step=0.05, step_max=0.1, max_steps=5000, stop_lam=-10.0)
say("whole curve 14: stopped:", whole.stopped, "; turns", [(round(u["lam"], 4), u["kind"], u["extremum"]) for u in whole.turns],
    "; end Lambda", round(whole.lam[-1], 5), "with |V14|", f"{whole.vm[-1, 13]:.1e}")
second = whole.turns[1]
low1 = next(k for k in range(nose + 1, len(whole.lam) - 1) if (whole.lam[k] - 1) * (whole.lam[k + 1] - 1) <= 0)
eta_low = np.degrees(np.abs(whole.va[low1][net14.from_bus] - whole.va[low1][net14.to_bus]))
say("  low branch at Lambda = 1 (point", low1, "Lambda", round(whole.lam[low1], 3), "): lowest magnitude", round(whole.vm[low1].min(), 3),
    "at bus", int(np.argmin(whole.vm[low1])) + 1, "; largest difference deg", round(eta_low.max(), 0))
# the low-branch state exactly at Lambda = 1, Newton's method from the traced point ("up to 167 degrees")
low_exact = solve_limited(model14, 1.0, status0=whole.status[low1], vm0=whole.vm[low1], va0=whole.va[low1], tol=1e-12)
eta_exact = np.degrees(np.abs(low_exact.va[net14.from_bus] - low_exact.va[net14.to_bus]))
say("  low branch exactly at Lambda = 1:", "converged" if low_exact.converged else "NOT converged", "; lowest magnitude",
    round(float(low_exact.vm.min()), 3), "at bus", int(np.argmin(low_exact.vm)) + 1, "; largest difference deg", round(float(eta_exact.max()), 1))
vq_low = vq_state(low_exact.status, low_exact.vm, low_exact.va, low_exact.kappa, 1.0)
say("  V-Q sensitivity at the load buses on the low branch exactly at Lambda = 1:", np.round(vq_low, 3), ";",
    int((vq_low > 0).sum()), "of", len(_pq), "positive")
# the same component in rectangular coordinates, which pass V_14 = 0: the shared balance of the figures,
# and the single slack of the count of studies/statics/solution_set, whose crossings of Lambda = 1 are matched
# to the certified real solutions
import csv

certified = list(csv.DictReader((ROOT / "studies" / "statics" / "solution_set" / "results" / "ieee14_ac_solutions_real.csv").read_text().splitlines()))
certified = np.array([[float(r[f"e{i}"]) for i in range(2, 15)] + [float(r[f"f{i}"]) for i in range(2, 15)] for r in certified])
rect = {}
for label, share in (("shared balance", model14.share), ("single slack", "single")):
    r = continuation_rectangular(net14, model14.vset, share=share, lam_start=1.0, step=0.05, max_steps=20000)
    rect[label] = r
    vm14 = np.hypot(r.e[:, 13], r.f[:, 13])
    say(f"rectangular whole curve 14, {label}: {r.stopped}, {len(r.lam)} points, folds at Lambda", [round(l, 4) for _, l in r.folds],
        "; crossings of Lambda = 1 with |V14|", [round(float(np.hypot(c["e"][13], c["f"][13])), 4) for c in r.crossings],
        "; |V14| below 0.01 at Lambda", [round(float(l), 3) for l in r.lam[vm14 < 0.01]])
    if label == "single slack":
        for c in r.crossings:
            d = np.abs(certified - np.concatenate([c["e"][1:], c["f"][1:]])).max(axis=1)
            say(f"  crossing at point {c['index']}: certified real solution row {int(np.argmin(d))} (0-based) to {d.min():.1e}")
rw = rect["shared balance"]
vm_rect = np.hypot(rw.e, rw.f)
fig, ax = plt.subplots(figsize=(5.0, 3.4))
ax.plot(rw.lam, vm_rect[:, 8], color="0.75", lw=0.9, label="bus 9")
ax.plot(rw.lam, vm_rect[:, 13], color=BLUE, lw=1.3, label="bus 14")
fold_lams = [l for _, l in rw.folds]
ax.plot(fold_lams, [vm_rect[k, 13] for k, _ in rw.folds], "s", color="black", ms=4, zorder=6, label="folds")
ax.plot([1.0] * len(rw.crossings), [np.hypot(c["e"][13], c["f"][13]) for c in rw.crossings], "o", mfc="white", mec="black", ms=5, zorder=6,
        label="solutions at $\\Lambda = 1$")
near_zero = [int(k) for k in np.flatnonzero(vm_rect[:, 13] < 0.01)]
zero_pass = [k for j, k in enumerate(near_zero) if j == 0 or k - near_zero[j - 1] > 1]       # one mark per pass through zero
ax.plot(rw.lam[zero_pass], [0.0] * len(zero_pass), "x", color="black", ms=6, mew=1.5, zorder=6, label="$|V_{14}| = 0$")
ax.axvline(1, color="0.8", lw=0.7, ls=":")
ax.annotate("operating point", xy=(1, vm_rect[0, 13]), xytext=(1.5, 1.02), fontsize=7.5,
            arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.7})
ax.set_xlabel("loading factor $\\Lambda$")
ax.set_ylabel("voltage magnitude (per unit)")
ax.set_xlim(-8.5, 4.5); ax.set_ylim(0, 1.12)
ax.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=3)
fig.tight_layout()
fig.savefig(OUT / "ieee14_whole_curve.png", dpi=DPI)
plt.close(fig)

sens = limit_sensitivity(model14, res)
say("sensitivity 14: margin MW", round(sens.margin_mw, 1), "; MW per MW at buses 1..14", np.round(sens.per_mw_active, 2),
    "; MW per Mvar at the load buses", dict(zip((pq + 1).tolist(), np.round(sens.per_mw_reactive[pq], 2).tolist())))
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=False)
buses = np.arange(1, 15)
ax.bar(buses, sens.per_mw_active, color=BLUE, width=0.7)
ax.set_xlabel("bus"); ax.set_ylabel("MW of margin per MW injected")
ax.set_xticks(buses); ax.axhline(0, color="0.5", lw=0.6)
bx.bar(pq + 1, sens.per_mw_reactive[pq], color=ORANGE, width=0.7)
bx.set_xlabel("bus"); bx.set_ylabel("MW of margin per Mvar injected")
bx.set_xticks(pq + 1); bx.axhline(0, color="0.5", lw=0.6)
fig.tight_layout()
fig.savefig(OUT / "ieee14_margin_sensitivity.png", dpi=DPI)
plt.close(fig)

(Path(__file__).parent / "results").mkdir(exist_ok=True)
(Path(__file__).parent / "results" / "statics_numbers.log").write_text("\n".join(LOG) + "\n")
print("wrote", OUT)
