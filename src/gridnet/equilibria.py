"""Equilibria of the lossless active-power flow: mismatch, energy, Hessian, Morse index.

Model: on a graph with susceptances b_l > 0 per edge and injections P_i
summing to zero, an equilibrium is an angle vector theta with
    P_i = sum_{j ~ i} b_ij sin(theta_i - theta_j)   for every node i,
i.e. A diag(b) sin(A^T theta) = P with A the incidence matrix. This is the Kuramoto model
with natural frequencies P and couplings b (Doerfler & Bullo 2014, eq. (1); Mehta et al.
2015, eq. (1)), and the lossless power flow with unit voltage magnitudes (Bergen & Hill
1981, Sec. II, with the load buses' dynamics removed).

The equations are the critical-point condition of the potential
    U(theta) = -sum_l b_l cos(eta_l) - sum_i P_i theta_i,   eta = A^T theta,
(Mehta et al. 2015, eq. (2); Doerfler & Bullo 2014, Sec. 4.1, "potential U"): grad U =
-(P - A diag(b) sin(eta)). U is not single valued on the torus when P != 0 (it gains
-2 pi P_i when theta_i winds once), which is why the Morse index and not the value of U is
the invariant used for stability.

Stability: the Jacobian of the first-order dynamics theta' = P - A diag(b) sin(A^T theta)
is minus the Hessian of U, the operating-point Laplacian
    L~(theta) = A diag(b cos(eta)) A^T
(Doerfler & Bullo 2014, eq. (21)). The constant vector is always in its kernel (rotational
symmetry). An equilibrium is locally exponentially stable, modulo that symmetry, iff L~ is
positive definite on the complement of the constants (Manik et al. 2017, Sec. II; their
Corollary 1 is the sufficient edge condition cos(theta_i - theta_j) > 0;
Doerfler & Bullo 2014, Lemma 4.1 for the sufficient condition |eta_l| < pi/2 on every
edge; Delabays et al. 2016, Sec. II). The number of negative eigenvalues on that complement
is the Morse index of the critical point; index 0 means stable. The same Hessian governs
the second-order swing model with positive damping (Bergen & Hill 1981, Sec. IV: the
energy function is a Lyapunov function whose potential part is U).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray
from scipy.sparse.csgraph import connected_components

from .cycles import fundamental_cycle_basis, winding_numbers
from .graph import incidence_matrix, laplacian

Edge = tuple[int, int]


def _wrapped_differences(theta: NDArray[np.float64], A: NDArray[np.float64]) -> NDArray[np.float64]:
    """Edge differences eta = A^T theta wrapped into (-pi, pi]; angles live on the circle."""
    return np.angle(np.exp(1j * (A.T @ theta)))


def lossless_mismatch(theta: ArrayLike, n_nodes: int, edges: Sequence[Edge], b: ArrayLike,
                      P: ArrayLike) -> NDArray[np.float64]:
    """Residual P - A diag(b) sin(A^T theta) of the lossless flow equations (Doerfler &
    Bullo 2014, eq. (1); Bergen & Hill 1981, Sec. II). Zero exactly at equilibria."""
    A = incidence_matrix(n_nodes, edges)
    theta = np.asarray(theta, dtype=np.float64)
    return np.asarray(P, dtype=np.float64) - A @ (np.asarray(b, dtype=np.float64) * np.sin(A.T @ theta))


def energy(theta: ArrayLike, n_nodes: int, edges: Sequence[Edge], b: ArrayLike, P: ArrayLike) -> float:
    """Potential U(theta) = -sum_l b_l cos(eta_l) - P . theta (Mehta et al. 2015, eq. (2), up
    to an additive constant and their factor K/N, their V having the same sign as U; Doerfler & Bullo 2014,
    Sec. 4.1). Evaluated with the given real angles, not wrapped: U is multivalued on the
    torus, and the branch is fixed by the representative theta."""
    A = incidence_matrix(n_nodes, edges)
    theta = np.asarray(theta, dtype=np.float64)
    return float(-np.sum(np.asarray(b) * np.cos(A.T @ theta)) - np.asarray(P) @ theta)


def energy_hessian(theta: ArrayLike, n_nodes: int, edges: Sequence[Edge], b: ArrayLike) -> NDArray[np.float64]:
    """Hessian of U, the operating-point Laplacian L~ = A diag(b cos eta) A^T (Doerfler &
    Bullo 2014, eq. (21); Manik et al. 2017, Sec. on stability, the Hesse matrix M)."""
    A = incidence_matrix(n_nodes, edges)
    eta = A.T @ np.asarray(theta, dtype=np.float64)
    return laplacian(n_nodes, edges, np.asarray(b, dtype=np.float64) * np.cos(eta))


def morse_index(theta: ArrayLike, n_nodes: int, edges: Sequence[Edge], b: ArrayLike,
                tol: float = 1e-9) -> tuple[int, bool]:
    """Morse index of the equilibrium and a degeneracy flag.

    The index is the number of eigenvalues of the Hessian L~ below -tol, taken on the
    complement of the vectors constant on each connected component of the graph (the
    rotational zero modes, one per component, are removed by projecting onto that
    complement, so they never count). The equilibrium is
    degenerate when a further eigenvalue lies in [-tol, tol]: the linearization then does
    not decide stability (Manik et al. 2017, remark after Corollary 1, mu_2 = 0), which
    happens at saddle-node points such as the two-bus merger at P = b.

    Returns (index, degenerate); stable iff index == 0 and not degenerate (Manik et al.
    2017, Sec. II; Doerfler & Bullo 2014, Lemma 4.1 for the sufficient edge condition).
    """
    H = energy_hessian(theta, n_nodes, edges, b)
    # orthonormal basis of the complement of the component indicators: the last n - c columns of
    # the complete QR factor of the n x c indicator matrix
    adj = sp.coo_matrix((np.ones(len(edges)), tuple(np.asarray(edges, dtype=int).T.reshape(2, -1))), shape=(n_nodes, n_nodes))
    c, labels = connected_components(adj, directed=False)
    K = np.zeros((n_nodes, c))
    K[np.arange(n_nodes), labels] = 1.0
    Q, _ = np.linalg.qr(K, mode="complete")
    V = Q[:, c:]
    w = np.linalg.eigvalsh(V.T @ H @ V)
    return int(np.sum(w < -tol)), bool(np.any(np.abs(w) <= tol))


def classify(theta: ArrayLike, n_nodes: int, edges: Sequence[Edge], b: ArrayLike, P: ArrayLike,
             basis: NDArray[np.float64] | None = None, tol: float = 1e-9) -> dict:
    """Everything the analysis of the solution set records per equilibrium: the residual of the flow
    equations, Morse index and degeneracy (above), stability, the winding-number vector
    over the fundamental cycle basis (Manik et al. 2017, Def. 6; Delabays et al. 2016,
    Sec. III; `gridnet.cycles.winding_numbers`), the energy U, and the largest |eta_l|
    (Doerfler & Bullo 2014, Lemma 4.1: below pi/2 the equilibrium is stable for sure).
    `basis` may be a precomputed fundamental cycle basis."""
    A = incidence_matrix(n_nodes, edges)
    theta = np.asarray(theta, dtype=np.float64)
    if basis is None:
        basis = fundamental_cycle_basis(n_nodes, edges)
    eta = _wrapped_differences(theta, A)
    index, degenerate = morse_index(theta, n_nodes, edges, b, tol)
    return {
        "residual": float(np.max(np.abs(lossless_mismatch(theta, n_nodes, edges, b, P)))),
        "index": index,
        "degenerate": degenerate,
        "stable": index == 0 and not degenerate,
        "winding": winding_numbers(theta, n_nodes, edges, basis=basis),
        "energy": energy(theta, n_nodes, edges, b, P),
        "max_abs_eta": float(np.max(np.abs(eta))),
    }
