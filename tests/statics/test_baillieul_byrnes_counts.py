"""Baillieul & Byrnes 1982, Theorem 4.1 and Table IV (p. 734): the lossless flow equations on the complete graph
K_n have C(2n - 2, n - 1) complex solutions for generic couplings, 2, 6, 20, 70, 252 for n = 2 to 6.

The count of the lossless equations in the phasors is at most (n - 1)! times the volume of the adjacency polytope,
the convex hull of the vectors +-(u_i - u_j) over the branches with the reference coordinate dropped (Chen, Davis
& Mehta 2018, Definition 3 and Proposition 4), and on K_n Chen, Davis & Mehta show the bound attained. Here the
bound is computed from the polytope and compared with the printed counts; the solutions themselves, n = 2 to 8,
are counted by the polyhedral homotopy in studies/statics/solution_set/julia/validate_complete_graphs.jl.
"""

from itertools import combinations
from math import comb, factorial

import numpy as np
import pytest
from scipy.spatial import ConvexHull

PRINTED = {2: 2, 3: 6, 4: 20, 5: 70, 6: 252}           # Table IV


def adjacency_polytope_bound(n):
    pts = []
    for i, j in combinations(range(n), 2):
        v = np.zeros(n)
        v[i], v[j] = 1.0, -1.0
        pts += [v[1:], -v[1:]]                          # bus 0 is the reference, its coordinate dropped
    pts = np.array(pts)
    if n == 2:
        return factorial(1) * (pts.max() - pts.min())   # a segment in one dimension
    return factorial(n - 1) * ConvexHull(pts).volume


@pytest.mark.parametrize("n", sorted(PRINTED))
def test_complete_graph_counts_of_baillieul_and_byrnes(n):
    assert PRINTED[n] == comb(2 * n - 2, n - 1)
    assert adjacency_polytope_bound(n) == pytest.approx(PRINTED[n], rel=1e-9)
