"""The loop-flow reading of the fourteen-bus equilibria by their winding numbers.

Computes, from the classified equilibria of the lossless fourteen-bus case:
  * the simple cycles of the graph and how many have five branches or more (a full turn with every step
    below 90 degrees needs at least five branches);
  * the single-bus saddles of index one, the differences on their branches and the sector each lands in
    (a turned bus of degree two lands in the zero sector or in a sector with +-1, depending on which side
    of 180 degrees its two branches settle);
  * the lowest equilibrium with a nonzero winding vector, its differences along the cycle that carries the
    turn, and its flows against the operating point's, i.e. the circulation it carries (Delabays, Coletta
    and Jacquod 2016, Theorem 3.6: two flow distributions with the same injections differ by loop flows).
Flows are b_e sin(eta_e) in per unit. Run after analyze_solutions.py.
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from gridnet.cycles import fundamental_cycle_basis
from gridnet.graph import incidence_matrix

HERE = Path(__file__).parent
with open(HERE / "data" / "ieee14_lossless.json") as f:
    d = json.load(f)
n, edges, b, P = d["n"], [tuple(e) for e in d["edges"]], np.array(d["b"]), np.array(d["P"])
A = incidence_matrix(n, edges)
C = np.array(fundamental_cycle_basis(n, edges))
cl = pd.read_csv(HERE / "results" / "ieee14_lossless_classified.csv")
sols = pd.read_csv(HERE / "results" / "ieee14_lossless_solutions.csv")
theta = sols[[f"theta_{i}" for i in range(n)]].values
W = np.array([list(map(int, w.split())) for w in cl.winding])


def wrap_deg(x):
    return (x + 180) % 360 - 180


def flows(th):
    return b * np.sin(A.T @ th)


# --- cycles of the graph
G = nx.Graph(edges)
cycles = list(nx.simple_cycles(G))
long = [c for c in cycles if len(c) >= 5]
print(f"planar: {nx.check_planarity(G)[0]}; simple cycles: {len(cycles)}, with five or more branches: {len(long)}, "
      f"longest: {max(map(len, cycles))}")
print("fundamental cycle lengths:", (np.abs(C) > 0).sum(axis=0).tolist())

# --- the operating point and the far-side count
op = int(cl.energy.idxmin())
ETA = np.array([wrap_deg(np.degrees(A.T @ th)) for th in theta])
far = (np.abs(ETA) > 90).sum(axis=1)
print(f"operating point: solution {op}, energy {cl.energy[op]:.2f}, max flow {np.abs(flows(theta[op])).max():.2f} "
      f"on branch {edges[int(np.abs(flows(theta[op])).argmax())]}")
n_near = int((far == 0).sum())
print(f"equilibria with no branch beyond 90 degrees: {n_near}" + (" (the operating point alone)" if n_near == 1 and far[op] == 0 else ""))
nz = ~(W == 0).all(axis=1)
print(f"sectors: {len(set(cl.winding))}, zero sector: {(~nz).sum()}, max |entry|: {np.abs(W).max()}")

# --- single-bus saddles of index one
print("single-bus saddles of index one (bus, shift, branch differences, winding vector):")
for k in cl[cl["index"] == 1].sort_values("energy").index:
    shift = wrap_deg(np.degrees(theta[k] - theta[op]))
    moved = np.nonzero(np.abs(shift) > 90)[0]
    if len(moved) == 1:
        i = moved[0]
        inc = [(edges[e], round(float(ETA[k, e]), 1)) for e in range(len(edges)) if i in edges[e]]
        print(f"  bus {i + 1}: shift {shift[i]:.1f}, energy {cl.energy[k]:.2f}, branches {inc}, winding {cl.winding[k]}")

# --- circulations: the flows of every equilibrium minus the operating point's (a circulation, since both balance P)
F = np.array([flows(th) for th in theta])
circ = np.abs(F - F[op]).max(axis=1)
print(f"largest branch flow of the circulation: zero-sector saddles up to {circ[~nz & (np.arange(len(cl)) != op)].max():.2f}, "
      f"other sectors min {circ[nz].min():.2f}, median {np.median(circ[nz]):.2f}, max {circ[nz].max():.2f}")
print("the lowest equilibria with a nonzero winding vector:")
print(cl[nz].assign(circulation=circ[nz]).sort_values("energy")[["index", "energy", "winding", "max_abs_eta_deg", "circulation"]]
      .head(6).round(2).to_string())
for k in cl[nz].sort_values("energy").index[:2]:
    shift = wrap_deg(np.degrees(theta[k] - theta[op]))
    turned = np.nonzero(np.abs(shift) > 90)[0]
    if len(turned) == 0:
        print(f"solution {k}: no bus turned by more than 90 degrees against the operating point")
        continue
    i = int(turned[0])
    print(f"solution {k}: bus {i + 1} turned by {shift[i]:.1f} degrees; branch differences",
          [(edges[e], round(float(ETA[k, e]), 1)) for e in range(len(edges)) if i in edges[e]])
    print("  circulation per branch (positive from the lower to the higher bus number), entries above 0.05:")
    for e, (a_, b_) in enumerate(edges):
        if abs(F[k, e] - F[op, e]) > 0.05:
            print(f"    {a_ + 1:2d}-{b_ + 1:2d}  b {b[e]:6.2f}  op {F[op, e]:6.2f}  saddle {F[k, e]:6.2f}  diff {F[k, e] - F[op, e]:6.2f}")
hexagon = [6, 11, 10, 9, 14, 13]
k = int(cl[nz].sort_values("energy").index[1])
steps = [wrap_deg(np.degrees(theta[k][hexagon[(m + 1) % 6] - 1] - theta[k][hexagon[m] - 1])) for m in range(6)]
print(f"solution {k}: steps around the hexagon {hexagon}: {np.round(steps, 1).tolist()}, sum {sum(steps):.1f}")
