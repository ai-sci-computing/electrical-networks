"""The adjacency-polytope bound of Chen, Davis & Mehta 2018 for the lossless flow equations.

Chen, Davis & Mehta, "Counting equilibria of the Kuramoto model using birationally invariant
intersection index", SIAM J. Appl. Algebra Geom. 2 (2018): Definition 3, the adjacency polytope
conv{+-(e_i - e_j) : (i, j) an edge} in R^{n-1} (the slack bus's coordinate dropped);
Proposition 4, its normalized volume (n-1)! vol bounds the number of isolated torus solutions
and the mixed volume of the Newton polytopes, since each of them (the convex hull of the
+-(e_i - e_j) over the neighbors j of i, equation 3) lies inside it; Theorem 6, the bound is
2^{n-1} on a tree; Theorem 13, n * binom(n-1, floor((n-1)/2)) on a ring of n buses; Theorem 16,
attained on rings for generic coefficients.

T. Chen, "Unmixing the mixed volume computation", arXiv:1703.01684v2 (2019), Theorem 3: if every
positive-dimensional face of the convex hull of the union of the supports meets every support,
or meets one of them in a single point, or satisfies his condition (C), then the mixed volume
equals the normalized volume of that hull; Proposition 12 verifies the condition for the ring, so
there the adjacency polytope bound IS the mixed volume. For other graphs the two papers state the
inequality only. Equality on every connected graph follows from the same Theorem 3: a proper face of
the adjacency polytope lies in a supporting hyperplane that misses the origin and in the coordinate
subspace of the buses whose supports meet it, so it satisfies condition (C), and the polytope itself
meets every support. Here the mixed volume is computed directly, by Bernstein's polarization
formula (Bernstein 1975, formula (*)), n! V = sum over nonempty subsets I of (-1)^(n-|I|) times
the volume of the Minkowski sum of the polytopes in I, and compared with the bound on eleven
small graphs: equal on every one (2026-09-30).

For the fourteen-bus graph the bound equals the mixed volume, 149,568 (julia/solve_lossless.jl).
Run:  python studies/statics/solution_set/adjacency_polytope.py   (needs data/matpower/case14.m)
"""

import itertools
import math
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from gridnet.network import read_matpower_case

ROOT = Path(__file__).resolve().parents[3]


def adjacency_polytope_bound(n_bus: int, edges, slack: int = 0) -> int:
    """(n-1)! times the volume of conv{+-(e_i - e_j)} over the edges, the slack's coordinate
    dropped (Chen, Davis & Mehta 2018, Definition 3); qhull for the volume."""
    idx = [k for k in range(n_bus) if k != slack]
    col = {k: c for c, k in enumerate(idx)}
    pts = []
    for i, j in edges:
        v = np.zeros(n_bus - 1)
        if i != slack:
            v[col[i]] += 1
        if j != slack:
            v[col[j]] -= 1
        pts.append(v)
        pts.append(-v)
    return round(ConvexHull(np.array(pts)).volume * math.factorial(n_bus - 1))


def newton_polytopes(n_bus: int, edges, slack: int = 0):
    """The Newton polytope of the equation at each bus but the slack: the points 0 and
    +-(e_i - e_j) over the neighbors j of i (Chen, Davis & Mehta 2018, equation 3)."""
    idx = [k for k in range(n_bus) if k != slack]
    col = {k: c for c, k in enumerate(idx)}

    def vec(i, j):
        v = np.zeros(n_bus - 1)
        if i != slack:
            v[col[i]] += 1
        if j != slack:
            v[col[j]] -= 1
        return v

    out = []
    for i in idx:
        pts = [np.zeros(n_bus - 1)]
        for a, b in edges:
            if i in (a, b):
                j = b if a == i else a
                pts += [vec(i, j), -vec(i, j)]
        out.append(np.array(pts))
    return out


def _volume(pts):
    try:
        return ConvexHull(pts).volume
    except Exception:            # a lower-dimensional Minkowski sum has volume zero   # noqa: BLE001  qhull's error on a lower-dimensional Minkowski sum, whose volume is zero
        return 0.0


def mixed_volume(polytopes) -> int:
    """Bernstein's mixed volume (his normalization, n! times Minkowski's) by the polarization
    formula (*) of Bernstein 1975: the alternating sum over nonempty subsets of the volumes
    of the Minkowski sums. Exponential in the number of polytopes; for small graphs only."""
    m = len(polytopes)
    total = 0.0
    for r in range(1, m + 1):
        for subset in itertools.combinations(range(m), r):
            pts = polytopes[subset[0]]
            for k in subset[1:]:
                pts = np.array([a + b for a in pts for b in polytopes[k]])
            total += (-1) ** (m - r) * _volume(pts)
    return round(total)


SMALL_GRAPHS = {
    "triangle": (3, [(0, 1), (1, 2), (0, 2)]),
    "path of four": (4, [(0, 1), (1, 2), (2, 3)]),
    "ring of four": (4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
    "complete graph on four": (4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
    "two triangles sharing an edge": (4, [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]),
    "triangle with a pendant bus": (4, [(0, 1), (1, 2), (0, 2), (2, 3)]),
    "ring of five": (5, [(i, (i + 1) % 5) for i in range(5)]),
    "two triangles sharing a bus": (5, [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4)]),
    "ring of five with a chord": (5, [(i, (i + 1) % 5) for i in range(5)] + [(0, 2)]),
    "complete bipartite on two and three": (5, [(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4)]),
    "ring of six with a chord": (6, [(i, (i + 1) % 6) for i in range(6)] + [(0, 3)]),
}


if __name__ == "__main__":
    for name, (n, e) in SMALL_GRAPHS.items():
        mv, ap = mixed_volume(newton_polytopes(n, e)), adjacency_polytope_bound(n, e)
        print(f"{name:38s} mixed volume {mv:4d}   adjacency polytope bound {ap:4d}")
        assert mv == ap
    # closed forms: a path of four buses (a tree, Theorem 6), rings of five and six (Theorem 13)
    assert adjacency_polytope_bound(4, [(0, 1), (1, 2), (2, 3)]) == 2**3
    assert adjacency_polytope_bound(5, [(i, (i + 1) % 5) for i in range(5)]) == 5 * math.comb(4, 2)
    assert adjacency_polytope_bound(6, [(i, (i + 1) % 6) for i in range(6)]) == 6 * math.comb(5, 2)
    net = read_matpower_case(ROOT / "data" / "matpower" / "case14.m")
    edges = sorted({tuple(sorted((int(a), int(b)))) for a, b in zip(net.from_bus, net.to_bus)})
    bound = adjacency_polytope_bound(net.n_bus, edges, slack=int(np.flatnonzero(net.bus_type == 3)[0]))
    print(f"fourteen-bus graph, {len(edges)} branches: adjacency polytope bound {bound:,} (mixed volume: 149,568)")
    assert bound == 149568
