"""Tests for gridnet.equilibria: mismatch, energy, Hessian, Morse index, classification of
equilibria of the lossless model P_i = sum_j b_ij sin(theta_i - theta_j).

Analytical cases:
  * two-bus: P = b sin(theta) has the two solutions asin(P/b) (stable, index 0) and
    pi - asin(P/b) (index 1); they merge at P = b (Dorfler & Bullo 2014, Sec. 4.1 example);
  * single loop with equal coupling and zero injections: theta_i = 2 pi q i / n is an
    equilibrium with winding number q, stable iff every difference 2 pi q / n lies inside
    (-pi/2, pi/2), i.e. |q| < n/4 (Delabays et al. 2016, Sec. II and IV; Manik et al. 2017,
    Corollary 1);
  * tree: the energy Hessian at the flat state is the susceptance Laplacian (index 0).
"""

import numpy as np
import pytest

from gridnet.cycles import winding_numbers
from gridnet.equilibria import classify, energy, energy_hessian, lossless_mismatch, morse_index
from gridnet.graph import laplacian


def ring(n):
    return [(i, (i + 1) % n) for i in range(n)]


# --- two-bus closed form ----------------------------------------------------------------

@pytest.mark.parametrize("P", [0.0, 0.3, 0.9])
def test_two_bus_solutions_and_indices(P):
    n, edges, b = 2, [(0, 1)], np.array([1.0])
    inj = np.array([P, -P])
    lo = np.array([0.0, -np.arcsin(P)])            # theta_0 - theta_1 = asin(P): stable branch
    hi = np.array([0.0, -(np.pi - np.arcsin(P))])  # the other branch, index 1
    for th in (lo, hi):
        np.testing.assert_allclose(lossless_mismatch(th, n, edges, b, inj), 0, atol=1e-12)
    assert morse_index(lo, n, edges, b) == (0, False)
    assert morse_index(hi, n, edges, b) == (1, False)
    # energies: U = -b cos(eta) - P . theta, the stable branch lies lower
    assert energy(lo, n, edges, b, inj) < energy(hi, n, edges, b, inj) or P == 0.0


def test_two_bus_merge_at_P_equal_b_is_degenerate():
    n, edges, b = 2, [(0, 1)], np.array([1.0])
    th = np.array([0.0, -np.pi / 2])               # the two branches coincide at P = b
    np.testing.assert_allclose(lossless_mismatch(th, n, edges, b, np.array([1.0, -1.0])), 0, atol=1e-12)
    index, degenerate = morse_index(th, n, edges, b)
    assert degenerate and index == 0


# --- energy Hessian is the operating-point Laplacian ------------------------------------

def test_hessian_at_flat_state_is_susceptance_laplacian():
    n = 5
    edges = [(0, 1), (1, 2), (1, 3), (3, 4)]
    b = np.array([2.0, 1.5, 0.7, 1.1])
    np.testing.assert_allclose(energy_hessian(np.zeros(n), n, edges, b), laplacian(n, edges, b))


def test_hessian_is_finite_difference_of_gradient():
    rng = np.random.default_rng(3)
    n, edges = 6, ring(6) + [(0, 3)]
    b = rng.uniform(0.5, 2, len(edges)); P = rng.normal(size=n); P -= P.mean()
    th = rng.uniform(-1, 1, n)
    H = energy_hessian(th, n, edges, b)
    h = 1e-6
    for k in range(n):
        e = np.zeros(n); e[k] = h
        # grad U = -(P - A b sin(A^T theta)) = -mismatch
        col = (-lossless_mismatch(th + e, n, edges, b, P) + lossless_mismatch(th - e, n, edges, b, P)) / (2 * h)
        np.testing.assert_allclose(H[:, k], col, atol=1e-6)


# --- single loop, equal coupling, zero injection ---------------------------------------

@pytest.mark.parametrize("n,q,stable", [(6, 0, True), (6, 1, True), (6, 2, False), (8, 1, True),
                                        (8, 2, False), (8, 3, False), (9, 2, True), (9, 3, False)])
def test_ring_twisted_states(n, q, stable):
    edges, b, P = ring(n), np.ones(n), np.zeros(n)
    th = 2 * np.pi * q * np.arange(n) / n
    np.testing.assert_allclose(lossless_mismatch(th, n, edges, b, P), 0, atol=1e-12)
    assert winding_numbers(th, n, edges).tolist() == [-q] or winding_numbers(th, n, edges).tolist() == [q]
    index, degenerate = morse_index(th, n, edges, b)
    assert (index == 0 and not degenerate) == stable
    if np.cos(2 * np.pi * q / n) < -1e-12:
        assert index == n - 1                    # every branch weight b cos(eta) negative: the Hessian is -|c| L
    # the energy of the twisted state is -n cos(2 pi q / n)
    np.testing.assert_allclose(energy(th, n, edges, b, P), -n * np.cos(2 * np.pi * q / n), atol=1e-12)


def test_ring_quarter_twist_is_degenerate():
    n = 8; edges, b = ring(n), np.ones(n)
    th = 2 * np.pi * 2 * np.arange(n) / n           # every difference is pi/2: cos = 0
    _index, degenerate = morse_index(th, n, edges, b)
    assert degenerate


# --- classify ----------------------------------------------------------------------------

def test_classify_reports_all_fields_and_agrees_with_pieces():
    n, edges, b = 6, ring(6), np.ones(6)
    P = np.zeros(n); th = 2 * np.pi * np.arange(n) / n
    rec = classify(th, n, edges, b, P)
    assert set(rec) >= {"residual", "index", "degenerate", "stable", "winding", "energy", "max_abs_eta"}
    assert rec["residual"] < 1e-12 and rec["index"] == 0 and rec["stable"] and abs(rec["winding"][0]) == 1
    np.testing.assert_allclose(rec["max_abs_eta"], np.pi / 3)
    assert rec["energy"] == energy(th, n, edges, b, P)


def test_morse_index_removes_one_constant_mode_per_component():
    """On a graph in two components the Hessian has one zero eigenvalue per component, the
    common shift of each part's angles; none of them is a degeneracy. Two separate two-bus
    lines, each at its stable equilibrium sin(eta) = P/b, are stable, and with one line at
    its unstable equilibrium the index is one."""
    edges = [(0, 1), (2, 3)]
    b = np.array([1.0, 2.0])
    P = np.array([0.4, -0.4, 0.6, -0.6])
    e1, e2 = np.arcsin(0.4), np.arcsin(0.3)
    th = np.array([e1, 0.0, e2, 0.0])
    assert morse_index(th, 4, edges, b) == (0, False)
    assert classify(th, 4, edges, b, P)["stable"]
    th_u = np.array([e1, 0.0, np.pi - e2, 0.0])
    assert morse_index(th_u, 4, edges, b) == (1, False)
