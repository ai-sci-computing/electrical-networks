"""Loop flows as local optima: the 22-bus ring of Bukhsh et al. 2013, Sec. III-B, against its loading.

The ring alternates generators (odd buses) and equal loads (even buses) on equal lines. Its AC OPF
has a global optimum without circulating power and a local one in which the voltage angles wind
once around the ring (Bukhsh eq. (14), Table IV: 4538.80 and 5929.14 $/h). The winding number is
the integer of gridnet.cycles.winding_numbers (Delabays et al. 2016, Sec. III, Definition 3.7).

This script
  1. follows both optima in the loading factor lam (the file's loads times lam) by continuation
     with gridnet.opf.ac_opf_scipy and classifies every point with gridnet.opf.kkt_point
     (second-order sufficient conditions, Nocedal & Wright 1999, Thm. 12.6 and Sec. 12.4);
  2. verifies them against the symmetric reduction of the ring: with all generators at
     V_g exp(-i k alpha), alpha = 2 pi q / 11, and all loads at V_l exp(-i (k alpha + delta)),
     the power balance at one load bus is two real equations for (V_l, delta) given V_g
     (Bukhsh eq. (14) with the magnitudes kept as unknowns), and the optimum over V_g in the
     voltage band is a one-dimensional search;
  3. draws figures/loop_flow.png: the two optima as voltage polygons in the complex plane
     (after Bukhsh Fig. 7), the cost of both branches against the loading, and the voltage
     magnitudes that end each branch at the edge of the band.

Run from the repository root: .venv/bin/python studies/statics/optimal_power_flow/loop_flow.py
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, fsolve

from gridnet.cycles import winding_numbers
from gridnet.network import read_matpower_dict
from gridnet.opf import ac_opf_scipy, kkt_point

warnings.filterwarnings("ignore", category=UserWarning)       # scipy's quasi-Newton notices on linear costs

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
(HERE / "results").mkdir(exist_ok=True)
_log = open(HERE / "results" / "loop_flow.log", "w")
_print = print
def print(*a, **k):                                       # every printed number also goes to results/loop_flow.log
    _print(*a, **k); _print(*a, **k, file=_log); _log.flush()
DPI = 200
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "0.45"

CASE = read_matpower_dict(ROOT / "data" / "bukhsh_local_optima" / "testcases" / "case22loop.m")
N = len(CASE["bus"])
M = N // 2                                                     # generator-load pairs
EDGES = [(int(f) - 1, int(t) - 1) for f, t in CASE["branch"][:, :2]]
Y = 1.0 / (CASE["branch"][0, 2] + 1j * CASE["branch"][0, 3])   # series admittance of every line
SD = (CASE["bus"][1, 2] + 1j * CASE["bus"][1, 3]) / CASE["baseMVA"]
VMIN, VMAX = CASE["bus"][0, 12], CASE["bus"][0, 11]
PRICE = CASE["gencost"][0, 5]                                  # $/MWh, linear and equal for all generators


def scaled(lam):
    c = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in CASE.items()}
    c["bus"][:, 2:4] *= lam
    return c


# --- the symmetric reduction ------------------------------------------------------------------------

def symmetric_point(q, lam, vg):
    """(V_l, delta, cost) of the symmetric solution with winding q at generator voltage vg, or None."""
    alpha = 2 * np.pi * q / M

    def residual(u):
        vl, d = u
        current = Y * (vl - vg * np.exp(1j * d)) + Y * (vl - vg * np.exp(-1j * (alpha - d)))
        s = vl * np.conj(current) + lam * SD
        return [s.real, s.imag]

    (vl, d), _, ok, _ = fsolve(residual, [vg * np.cos(alpha / 2), alpha / 2], full_output=True)
    if ok != 1 or vl <= 0:
        return None
    sg = vg * np.conj(Y * (vg - vl * np.exp(-1j * d)) + Y * (vg - vl * np.exp(1j * (alpha - d))))
    return vl, d, PRICE * CASE["baseMVA"] * sg.real * M


def symmetric_optimum(q, lam, grid=2001):
    """Cheapest symmetric solution with both magnitudes in the band: (cost, V_g, V_l) or None."""
    best = None
    for vg in np.linspace(VMIN, VMAX, grid):
        p = symmetric_point(q, lam, vg)
        if p and VMIN - 1e-9 <= p[0] <= VMAX + 1e-9 and (best is None or p[2] < best[0]):
            best = (p[2], vg, p[0])
    return best


def symmetric_limit(q):
    """Largest loading with a symmetric solution of winding q in the band: there V_g = VMAX and V_l = VMIN."""
    gap = lambda lam: (symmetric_point(q, lam, VMAX) or (0.0,))[0] - VMIN
    return brentq(gap, 0.0, 6.0) if gap(0.0) > 0 else None


# --- the optima of the full problem by continuation -------------------------------------------------

def branch(q, lams):
    """Follow the optimum of winding q over the loadings, each start the previous solution."""
    start = {"vm": np.ones(N), "va_deg": -q * 360.0 * np.arange(N) / N}
    rows = []
    for lam in lams:
        c = scaled(lam)
        r = ac_opf_scipy(c, start)
        if not r.success:
            break
        k = kkt_point(c, {"vm": r.vm, "va_deg": r.va_deg, "pg": r.pg, "qg": r.qg}, active_tol=1e-5)
        w = int(winding_numbers(np.radians(k.va_deg), N, EDGES)[0])
        rows.append({"lam": lam, "cost": k.objective, "vg": k.vm[0], "vl": k.vm[1], "winding": w, "strict": k.is_strict_minimum,
                         "voltage": k.vm * np.exp(1j * np.radians(k.va_deg))})
        start = {"vm": r.vm, "va_deg": r.va_deg, "pg": r.pg, "qg": r.qg}
    return rows


def main():
    lams = np.round(np.arange(0.1, 4.01, 0.1), 2)
    branches = {q: branch(q, lams) for q in (0, 1)}
    limits = {q: symmetric_limit(q) for q in (0, 1, 2)}
    print("largest loading of the symmetric solution in the band:", {q: None if v is None else round(v, 3) for q, v in limits.items()})
    print(" lam   q  cost(OPF)   cost(symmetric)  V_g     V_l    winding  strict minimum")
    worst = 0.0
    for q, rows in branches.items():
        for row in rows:
            s = symmetric_optimum(q, row["lam"])
            worst = max(worst, abs(s[0] - row["cost"]) / row["cost"])
            if row["lam"] in (0.5, 1.0, 1.5, 2.0, 2.2, 3.0, 3.7):
                print(f"{row['lam']:4.1f}  {q:2d}  {row['cost']:9.2f}  {s[0]:12.2f}     {row['vg']:.4f}  {row['vl']:.4f}  {abs(row['winding']):4d}     {row['strict']}")
        print(f"q = {q}: optimum found for lam up to {rows[-1]['lam']}, symmetric limit {limits[q]:.3f}")
    print(f"largest relative difference between the OPF and the symmetric reduction: {worst:.1e}")
    # the loop flow without load ("from no load at all, where it costs 1,317 dollars per hour of pure
    # losses"), from the symmetric reduction, which the comparison above checks against the full OPF from 0.1 on
    for q in (0, 1):
        s0 = symmetric_optimum(q, 0.0)
        print(f"  no load, q = {q}: " + ("no symmetric solution in the band" if s0 is None else f"cost {s0[0]:.1f} $/h, V_g {s0[1]:.4f}, V_l {s0[2]:.4f}"))

    # the tie to the lossless ring: with fixed magnitudes and no losses a wound state is stable
    # for |q| < n/4 (Delabays et al. 2016, Sec. IV), here up to q = 5; with losses and free magnitudes
    # the load voltage sags with every turn, and the band decides
    print("load voltage of the symmetric solution at the file's loading with V_g at the top of the band:")
    for q in range(6):
        point = symmetric_point(q, 1.0, VMAX)
        print(f"  q = {q}: " + ("no solution" if point is None else f"V_l = {point[0]:.3f}, angle across the two lines {np.degrees(point[1]):.1f} and {360 * q / M - np.degrees(point[1]):.1f} degrees, cost {point[2]:.0f} $/h"))

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8), gridspec_kw={"width_ratios": [1, 1.1, 1.1]})
    ax = axes[0]
    t = np.linspace(0, 2 * np.pi, 400)
    for radius in (VMIN, VMAX):
        ax.plot(radius * np.cos(t), radius * np.sin(t), color=GRAY, lw=0.8, ls=":")
    for q, color, label in ((0, BLUE, "no circulating flow, winding 0"), (1, ORANGE, "loop flow, winding 1")):
        v = next(r for r in branches[q] if r["lam"] == 1.0)["voltage"]
        v = np.r_[v, v[0]]
        ax.plot(v.real, v.imag, "-o", color=color, ms=3.5, lw=1.3, label=label)
    ax.plot(0, 0, "+", color="k")
    ax.set_aspect("equal"); ax.set_xlabel("Re $V$ (per unit)"); ax.set_ylabel("Im $V$ (per unit)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5, frameon=False)   # above the polygon, not across it

    ax = axes[1]
    for q, color in ((0, BLUE), (1, ORANGE)):
        rows = branches[q]
        ax.plot([r["lam"] for r in rows], [r["cost"] for r in rows], color=color, lw=1.8, label=f"winding {q}")
        ax.axvline(limits[q], color=color, lw=0.8, ls="--")
    s0 = symmetric_optimum(1, 0.0)                       # the loop flow at no load, pure losses, from the symmetric reduction
    ax.plot(0.0, s0[0], "o", color=ORANGE, ms=4)
    ax.set_xlabel("loading factor $\\Lambda$"); ax.set_ylabel("cost (dollars per hour)"); ax.legend(frameon=False, fontsize=7.5)

    ax = axes[2]
    for q, color in ((0, BLUE), (1, ORANGE)):
        rows = branches[q]
        ax.plot([r["lam"] for r in rows], [r["vg"] for r in rows], color=color, lw=1.8, label=f"generators, winding {q}")
        ax.plot([r["lam"] for r in rows], [r["vl"] for r in rows], color=color, lw=1.8, ls="--", label=f"loads, winding {q}")
    for bound in (VMIN, VMAX):
        ax.axhline(bound, color=GRAY, lw=0.8, ls=":")
    ax.set_xlabel("loading factor $\\Lambda$"); ax.set_ylabel("$|V|$ (per unit)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)   # above the curves
    fig.tight_layout()
    fig.savefig(OUT / "loop_flow.png", dpi=DPI)
    print("wrote", OUT / "loop_flow.png")


if __name__ == "__main__":
    main()
