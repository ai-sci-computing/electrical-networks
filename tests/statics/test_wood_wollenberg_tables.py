"""The six-bus system of Wood, Wollenberg & Sheble, Power Generation, Operation, and Control, 3rd ed. (2014),
in full: the line outage distribution factors of Figure 7.4 and the power transfer distribution factors of
Figure 7.5 (Example 7A), entry by entry; the AC power flow printout of Example 6A; the DC power flow of
Example 6B (Figure 6.23). The six-bus system is MATPOWER's case6ww, whose loads and schedule (70 MW at buses
4 to 6, 50 and 60 MW at buses 2 and 3) differ from the book's Example 6A data (100 MW and 15 Mvar at buses 4
to 6, 50 MW at buses 2 and 3, voltage setpoints 1.07, 1.05, 1.05); the factors depend on the reactances only.

The tables were transcribed from the page images (printed to four digits) and agree with the computed factors
within 5e-5 in all 110 off-diagonal LODF entries and all 165 PTDF entries. The printout of Example 6A is the
book's data with line 1-4 out of service (its bus 1 lists flows to buses 2 and 5 only, and bus 4 to buses 2
and 5): with that line open Newton's method reproduces every printed generation, loss and angle (a recorded
deviation from the printed data).
"""

from pathlib import Path

import numpy as np
import pytest

from gridnet.network import read_matpower_case
from gridnet.powerflow import generation, newton_raphson
from gridnet.security import dc_power_flow, lodf, ptdf

CASES = Path(__file__).resolve().parents[2] / "data" / "matpower"
LINES = [(1, 2), (1, 4), (1, 5), (2, 3), (2, 4), (2, 5), (2, 6), (3, 5), (3, 6), (4, 5), (5, 6)]
TRANSFERS = [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 3), (2, 4), (2, 5), (2, 6), (3, 4), (3, 5), (3, 6),
             (4, 5), (4, 6), (5, 6)]

# Figure 7.4: rows the monitored line, columns the outaged line, both in the order of LINES
LODF_WW = [
    [0.0000, 0.6353, 0.5427, -0.1127, -0.5031, -0.2103, -0.1221, -0.1369, 0.0135, 0.0096, 0.1316],
    [0.5948, 0.0000, 0.4573, -0.0331, 0.6121, -0.0618, -0.0359, -0.0403, 0.0040, -0.3269, 0.0387],
    [0.4052, 0.3647, 0.0000, 0.1458, -0.1090, 0.2721, 0.1580, 0.1772, -0.0174, 0.3174, -0.1703],
    [-0.1029, -0.0323, 0.1783, 0.0000, 0.1242, 0.2262, 0.4662, -0.3995, -0.5253, 0.1706, 0.1320],
    [-0.5884, 0.7647, -0.1708, 0.1591, 0.0000, 0.2969, 0.1724, 0.1933, -0.0190, -0.6731, -0.1858],
    [-0.1875, -0.0589, 0.3250, 0.2209, 0.2264, 0.0000, 0.2394, 0.2685, -0.0264, 0.3110, -0.2580],
    [-0.1213, -0.0381, 0.2102, 0.5073, 0.1464, 0.2667, 0.0000, -0.1992, 0.5842, 0.2011, 0.4433],
    [-0.1175, -0.0369, 0.2036, -0.3755, 0.1418, 0.2583, -0.1720, 0.0000, 0.4747, 0.1948, -0.4246],
    [0.0146, 0.0046, -0.0253, -0.6245, -0.0176, -0.0321, 0.6382, 0.6005, 0.0000, -0.0242, 0.5567],
    [0.0065, -0.2353, 0.2865, 0.1259, -0.3879, 0.2350, 0.1365, 0.1530, -0.0150, 0.0000, -0.1471],
    [0.1067, 0.0335, -0.1849, 0.1172, -0.1288, -0.2346, 0.3618, -0.4013, 0.4158, -0.1769, 0.0000],
]

# Figure 7.5: rows the monitored line (LINES), columns the transfer (TRANSFERS)
PTDF_WW = [
    [0.4706, 0.4026, 0.3149, 0.3217, 0.4064, -0.0681, -0.1557, -0.1489, -0.0642, -0.0877, -0.0808, 0.0039, 0.0068, 0.0915, 0.0847],
    [0.3149, 0.2949, 0.5044, 0.2711, 0.2960, -0.0200, 0.1895, -0.0438, -0.0189, 0.2095, -0.0238, 0.0011, -0.2333, -0.2084, 0.0249],
    [0.2145, 0.3026, 0.1807, 0.4072, 0.2976, 0.0881, -0.0338, 0.1927, 0.0831, -0.1218, 0.1046, -0.0050, 0.2264, 0.1168, -0.1096],
    [-0.0544, 0.3416, -0.0160, 0.1057, 0.1907, 0.3960, 0.0384, 0.1601, 0.2451, -0.3576, -0.2359, -0.1509, 0.1217, 0.2067, 0.0850],
    [-0.3115, -0.2154, 0.3790, -0.1013, -0.2208, 0.0961, 0.6904, 0.2102, 0.0906, 0.5944, 0.1141, -0.0055, -0.4802, -0.5998, -0.1196],
    [-0.0993, 0.0342, -0.0292, 0.1927, 0.0266, 0.1335, 0.0701, 0.2919, 0.1259, -0.0634, 0.1585, -0.0076, 0.2219, 0.0558, -0.1661],
    [-0.0642, 0.2422, -0.0189, 0.1246, 0.4100, 0.3064, 0.0453, 0.1888, 0.4742, -0.2611, -0.1176, 0.1678, 0.1435, 0.4289, 0.2854],
    [-0.0622, -0.2890, -0.0183, 0.1207, -0.1526, -0.2268, 0.0439, 0.1829, -0.0905, 0.2707, 0.4097, 0.1363, 0.1390, -0.1343, -0.2733],
    [0.0077, -0.3695, 0.0023, -0.0150, 0.3433, -0.3772, -0.0055, -0.0227, 0.3356, 0.3718, 0.3545, 0.7128, -0.0173, 0.3410, 0.3583],
    [0.0034, 0.0795, -0.1166, 0.1698, 0.0752, 0.0761, -0.1201, 0.1664, 0.0717, -0.1961, 0.0903, -0.0043, 0.2865, 0.1918, -0.0947],
    [0.0565, 0.1273, 0.0166, -0.1096, 0.2467, 0.0708, -0.0399, -0.1661, 0.1902, -0.1107, -0.2369, 0.1194, -0.1262, 0.2301, 0.3563],
]


def _case():
    net = read_matpower_case(CASES / "case6ww.m")
    ids = [int(b) for b in net.bus_id]
    edge = {(ids[i], ids[j]): k for k, (i, j) in enumerate(net.edges)}
    return net, ids, edge


@pytest.mark.data("matpower")
def test_figure_7_4_line_outage_distribution_factors_in_full():
    net, _ids, edge = _case()
    idx = [edge[line] for line in LINES]
    computed = lodf(net)[np.ix_(idx, idx)]
    off = ~np.eye(len(LINES), dtype=bool)                  # the book prints 0.0000 for a line's own outage
    np.testing.assert_allclose(computed[off], np.array(LODF_WW)[off], atol=5e-5)


@pytest.mark.data("matpower")
def test_figure_7_5_power_transfer_distribution_factors_in_full():
    net, ids, edge = _case()
    H = ptdf(net)
    computed = np.array([[H[edge[line], ids.index(a)] - H[edge[line], ids.index(b)] for a, b in TRANSFERS]
                         for line in LINES])
    np.testing.assert_allclose(computed, np.array(PTDF_WW), atol=5e-5)


def _example_6a(line_out=None):
    """The book's Example 6A data on case6ww's network: loads 100 MW and 15 Mvar at buses 4 to 6, generators
    at 50 MW at buses 2 and 3, voltage setpoints 1.07 at the reference bus 1 and 1.05 at buses 2 and 3."""
    net, _ids, edge = _case()
    net.pd[3:] = 1.0
    net.qd[3:] = 0.15
    net.pg[:] = [1.10, 0.50, 0.50, 0.0, 0.0, 0.0]
    if line_out is not None:
        net.status[edge[line_out]] = 0
    return net, newton_raphson(net, vset=np.array([1.07, 1.05, 1.05, 1.0, 1.0, 1.0]))


@pytest.mark.data("matpower")
def test_example_6a_printout_is_the_case_with_line_1_4_out():
    net, sol = _example_6a(line_out=(1, 4))
    g = generation(net, sol) * net.base_mva
    assert g[0].real == pytest.approx(228.58, abs=0.005)                      # Pgen at the reference bus
    assert g.real.sum() - 300.0 == pytest.approx(28.58, abs=0.005)           # total losses
    np.testing.assert_allclose(g.imag[:3], [-32.18, 75.71, 24.20], atol=0.005)
    np.testing.assert_allclose(np.degrees(sol.va), [0.0, -14.46, -15.99, -19.08, -16.57, -18.58], atol=0.005)
    np.testing.assert_allclose(sol.vm[3:], [0.99, 1.01, 1.02], atol=0.005)
    # with every line in service the losses are 12.96 MW, not the printed 28.58
    net_all, sol_all = _example_6a()
    assert (generation(net_all, sol_all) * net_all.base_mva).real.sum() - 300.0 == pytest.approx(12.96, abs=0.01)


@pytest.mark.data("matpower")
def test_example_6b_dc_power_flow_figure_6_23():
    net, _ids, edge = _case()
    p = np.array([2.0, 0.5, 0.5, -1.0, -1.0, -1.0])        # 200 MW at the reference bus, 50 and 50, 100 MW loads
    _, f = dc_power_flow(net, p)
    printed = {(1, 2): 60.65, (1, 4): 76.66, (1, 5): 62.69, (2, 3): 13.68, (2, 4): 32.03, (2, 5): 22.26,
               (2, 6): 42.67, (3, 5): 12.54, (3, 6): 51.14, (4, 5): 8.69, (5, 6): 6.18}
    for line, mw in printed.items():
        assert f[edge[line]] * 100 == pytest.approx(mw, abs=0.005)
