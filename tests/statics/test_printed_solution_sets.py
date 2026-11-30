"""Printed solution sets of small power flow systems (checked 2026-10-24).

* Mehta, Nguyen & Turitsyn 2016, Appendix A, Tables II-IV: a four-bus system with three lossless branches and four
  power flow solutions printed to two digits.
* The same paper, Appendix B, Tables V-VII: IEEE 14 as they give it, without tap ratios, with the fixed reactive
  injection 0.19 at bus 9; "30 distinct solutions", the first two printed. The 30 real solutions of the fourteen-bus case are for
  MATPOWER's case14 with its taps, a different system.
* Korsak 1972, Sec. 6, Fig. 3: a ring of six equal lossless branches with injections alternating +P and -P has two
  stable solutions, the one with every angle difference arcsin(P/2Y) and the twisted one.

Newton's method is scipy's `root` (hybrid method) on the polar equations. The two systems of Mehta et al. reproduce
their counts but not their printed values, which satisfy other data (two recorded deviations, below).
"""

import numpy as np
from scipy.optimize import root

from gridnet.equilibria import morse_index


def ybus(n, branches):
    """Bus admittance matrix of branches (from, to, z, total charging b), buses numbered from 1, no taps."""
    Y = np.zeros((n, n), dtype=complex)
    for f, t, z, bsh in branches:
        i, j, y = f - 1, t - 1, 1 / z
        Y[i, i] += y + 0.5j * bsh; Y[j, j] += y + 0.5j * bsh
        Y[i, j] -= y; Y[j, i] -= y
    return Y


def solve_from(Y, slack, v_slack, pv, v_pv, p, q, start):
    """Polar power flow: angles at every bus but the slack, magnitudes at the PQ buses; p at every bus but the
    slack and q at the PQ buses are the specified injections. Started from the complex voltages `start`."""
    n = len(Y)
    others = [i for i in range(n) if i != slack]
    pq = [i for i in others if i not in pv]

    def voltages(x):
        va = np.zeros(n); vm = np.ones(n)
        va[others] = x[:len(others)]
        vm[slack] = v_slack; vm[pv] = v_pv; vm[pq] = x[len(others):]
        return vm * np.exp(1j * va)

    def residual(x):
        V = voltages(x)
        S = V * np.conj(Y @ V)
        return np.r_[S.real[others] - p[others], S.imag[pq] - q[pq]]

    x0 = np.r_[np.angle(start)[others] - np.angle(start[slack]), np.abs(start)[pq]]
    sol = root(residual, x0, method="hybr", tol=1e-13)
    V = voltages(sol.x)
    return V, float(np.max(np.abs(residual(sol.x))))


def test_mehta_nguyen_turitsyn_four_bus_system():
    """Their Table II (branches j0.20, j0.05, j0.03), Table III (slack 1.08 at bus 1, PV bus 4 at 1.05 with
    generation 0.1, load 0.3 + j0.1 and a fixed reactive injection 0.5 at bus 3) and Table IV, four solutions
    printed as e + jf to two digits. The count holds: the data as printed have four real solutions (Newton from
    1,000 random starts). The printed values do not (the first deviation): the printed points carry about -3.0 at
    bus 3 and +1.0 at bus 4, ten times the table; with every power multiplied by ten and the 0.5 at bus 3 a shunt
    susceptance the four solutions come within 0.04 to 0.06 of the printed ones, still beyond their rounding."""
    Y = ybus(4, [(1, 2, 0.20j, 0), (2, 3, 0.05j, 0), (2, 4, 0.03j, 0)])
    p = np.array([0, 0, -0.3, 0.1]); q = np.array([0, 0, -0.1 + 0.5, 0])
    rng = np.random.default_rng(0)
    found = []
    for _ in range(1000):
        start = np.r_[1.08, rng.uniform(0.05, 1.3, 3) * np.exp(1j * rng.uniform(-np.pi, np.pi, 3))]
        V, res = solve_from(Y, 0, 1.08, [3], [1.05], p, q, start)
        if res < 1e-10 and not any(np.abs(V - f).max() < 1e-6 for f in found):
            found.append(V)
    assert len(found) == 4
    printed = np.array([[1.08, -0.5 - 0.4j, -0.39 - 0.01j, -0.79 - 0.69j], [1.08, -0.61 - 0.4j, -0.61 - 0.15j, -0.86 - 0.61j],
                        [1.08, 0.61 - 0.4j, 0.02 - 0.26j, 0.9 - 0.54j], [1.08, 0.92 - 0.4j, 0.82 - 0.52j, 0.98 - 0.39j]])
    for V in printed:
        S = V * np.conj(Y @ V)
        assert -3.1 < S[2].real < -2.9 and 0.9 < S[3].real < 1.15       # ten times the table's -0.3 and 0.1
    Y10 = Y.copy(); Y10[2, 2] += 0.5j
    for start in printed:
        V, res = solve_from(Y10, 0, 1.08, [3], [1.05], 10 * p, np.array([0, 0, -1.0, 0]), start)
        assert res < 1e-10 and 0.011 < np.abs(V - start).max() < 0.06


def test_mehta_nguyen_turitsyn_ieee14_printed_solutions():
    """Their Tables V and VI (no taps; the 0.19 at bus 9 a fixed reactive injection, as their Table III defines Qsh)
    and Table VII, two of their 30 solutions, printed as e + jf to two digits. The printed points hold the PV
    magnitudes and the balances of buses 3 to 14 within what two digits allow (0.08 in active, 0.17 in reactive
    power, the largest at bus 9, where the 0.19 would act as a shunt susceptance), but at bus 2 they miss the active
    balance by about one per unit, -1.02 and -0.95 (the second deviation); Newton from them lands 0.24 to 0.29 away."""
    br = [(1, 2, 0.01938 + 0.05917j, 0.0528), (1, 5, 0.05403 + 0.22304j, 0.0492), (2, 3, 0.04699 + 0.19797j, 0.0438),
          (2, 4, 0.05811 + 0.17632j, 0.034), (2, 5, 0.05695 + 0.17388j, 0.0346), (3, 4, 0.06701 + 0.17103j, 0.0128),
          (4, 5, 0.01335 + 0.04211j, 0), (4, 7, 0.20912j, 0), (4, 9, 0.55618j, 0), (5, 6, 0.25202j, 0),
          (6, 11, 0.09498 + 0.1989j, 0), (6, 12, 0.12291 + 0.25581j, 0), (6, 13, 0.06615 + 0.130279j, 0),
          (7, 8, 0.17615j, 0), (7, 9, 0.11001j, 0), (9, 10, 0.03181 + 0.0845j, 0), (9, 14, 0.12711 + 0.27038j, 0),
          (10, 11, 0.08205 + 0.19207j, 0), (12, 13, 0.22092 + 0.19988j, 0), (13, 14, 0.17093 + 0.34802j, 0)]
    Y = ybus(14, br)
    pload = np.array([0, 0.217, 0.942, 0.478, 0.076, 0.112, 0, 0, 0.295, 0.09, 0.035, 0.061, 0.135, 0.149])
    qload = np.array([0, 0.127, 0.19, -0.039, 0.016, 0.075, 0, 0, 0.166, 0.058, 0.018, 0.016, 0.058, 0.05])
    pgen = np.zeros(14); pgen[0] = 2.324; pgen[1] = 0.4
    qsh = np.zeros(14); qsh[8] = 0.19
    pv = [1, 2, 5, 7]; v_pv = [1.045, 1.01, 1.07, 1.09]
    printed = {
        1: [0.17 - 1.03j, -0.83 + 0.58j, -0.26 - 0.06j, -0.11 - 0.13j, -1.03 + 0.29j, -0.71 + 0.07j, -1.08 + 0.11j,
            -0.71 + 0.11j, -0.76 + 0.15j, -0.89 + 0.22j, -0.99 + 0.3j, -0.96 + 0.28j, -0.79 + 0.2j],
        2: [0.53 - 0.9j, -1 + 0.17j, -0.2 - 0.11j, -0.03 - 0.14j, -1.04 + 0.26j, -0.69 + 0j, -1.09 + 0j,
            -0.7 + 0.05j, -0.75 + 0.09j, -0.89 + 0.17j, -0.99 + 0.26j, -0.97 + 0.24j, -0.79 + 0.15j]}
    pq = [i for i in range(1, 14) if i not in pv]
    for k, rest in printed.items():
        V = np.r_[1.06, rest].astype(complex)
        S = V * np.conj(Y @ V)
        dp, dq = S.real - (pgen - pload), S.imag - (qsh - qload)
        assert -1.1 < dp[1] < -0.9, (k, dp[1])                        # bus 2 short of about one per unit (the second deviation)
        assert np.abs(dp[2:]).max() < 0.08 and np.abs(dq[pq]).max() < 0.17, k
        np.testing.assert_allclose(np.abs(V[pv]), v_pv, atol=0.006)


def test_korsak_ring_of_six_has_two_stable_solutions():
    """Korsak 1972, Sec. 6, Fig. 3: six equal branches Y in a ring, injections +P, -P, +P, ... Every branch carries
    P/2 in the direction away from the +P buses plus a common circulation c. With c = 0 every difference is
    arcsin(P/2Y); the twisted solution has the circulation that makes the six differences sum to 2 pi, found here
    by bisection. Both are stable (every |difference| below 90 degrees, Hessian index 0)."""
    n, Y, P = 6, 1.0, 0.2
    edges = [(i, (i + 1) % n) for i in range(n)]
    sign = np.array([1 if e % 2 == 0 else -1 for e in range(n)])   # branch e runs from bus e to e+1; bus e even injects +P
    injections = P * np.array([1 if i % 2 == 0 else -1 for i in range(n)])

    def angles(c):
        return np.arcsin((sign * P / 2 + c) / Y)                      # theta_e - theta_{e+1} on every branch

    lo, hi = 0.0, Y - P / 2 - 1e-12
    for _ in range(200):                                              # sum of the differences = 2 pi: one turn
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if angles(mid).sum() < 2 * np.pi else (lo, mid)
    for c, turns in ((0.0, 0), (lo, 1)):
        d = angles(c)
        assert abs(d.sum() - 2 * np.pi * turns) < 1e-9
        theta = -np.r_[0.0, np.cumsum(d[:-1])]                        # theta_0 = 0, theta_{e+1} = theta_e - d_e
        flows = np.array([Y * np.sin(theta[i] - theta[j]) for i, j in edges])
        balance = np.array([flows[i] - flows[(i - 1) % n] for i in range(n)])
        np.testing.assert_allclose(balance, injections, atol=1e-12)
        assert np.all(np.abs(d) < np.pi / 2)
        index, degenerate = morse_index(theta, n, edges, np.full(n, Y))
        assert index == 0 and not degenerate
    np.testing.assert_allclose(angles(0.0), sign * np.arcsin(P / (2 * Y)))
