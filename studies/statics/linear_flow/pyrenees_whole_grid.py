"""The exchange across the Pyrenees cut that the ratings admit, checked over every branch of the
continental grid and not only over the four branches of the cut (security_results.py checks the
cut alone): one unit put in evenly at the buses of the Iberian side and taken out evenly at the
others, the first branch to reach its rating with all branches in service and after the loss of
each branch of the cut, and the N-1 limit over the loss of every branch of the grid whose loss
does not island it (gridnet.security.transfer_limit_n1).

Run:  python studies/statics/linear_flow/pyrenees_whole_grid.py   (needs data/raw/pypsa-eur-osm-0.7)
Writes results/pyrenees_whole_grid.log."""

from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse.linalg as spl

from gridnet.admittance import dc_model
from gridnet.pypsa_io import read_osm_archive
from gridnet.security import transfer_limit_n1

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
log = open(HERE / "results" / "pyrenees_whole_grid.log", "w")
say = lambda *a: (print(*a), print(*a, file=log))
net, info = read_osm_archive(ROOT / "data" / "raw" / "pypsa-eur-osm-0.7", component=0, trafo_x=0.1)
country = info["buses"].country.values
kv = info["buses"].voltage.values
CUT = [48, 3066, 3071, 3074]                         # the Pyrenees cut of the sweep, as in security_results.py
from gridnet.graph import laplacian
from gridnet.spectral import fiedler, sweep_cut

_, _v = fiedler(laplacian(net.n_bus, net.edges, 1 / net.x), normalized=True)
_S, _ = sweep_cut(laplacian(net.n_bus, net.edges, 1 / net.x), _v, objective="conductance")
assert [l for l, (i, j) in enumerate(net.edges) if _S[i] != _S[j]] == CUT, "the sweep cut is not the four branches of CUT"
G = nx.Graph()
G.add_nodes_from(range(net.n_bus))
G.add_edges_from((int(i), int(j)) for k, (i, j) in enumerate(net.edges) if k not in CUT)
side = np.zeros(net.n_bus, dtype=bool)
side[list(nx.node_connected_component(G, int(np.flatnonzero(country == "ES")[0])))] = True
pattern = np.where(side, 1.0 / side.sum(), -1.0 / (~side).sum())


def first_limit(status, out=None):
    """The exchange in MW at which the first rated branch reaches its rating, and that branch."""
    Bbus, Bf, _, _ = dc_model(replace(net, status=status), sparse=True)
    keep = np.arange(1, net.n_bus)
    theta = np.zeros(net.n_bus)
    theta[keep] = spl.spsolve(Bbus.tocsc()[keep][:, keep], pattern[keep])
    f = np.abs(Bf @ theta)
    if out is not None:
        f[out] = 0.0
    limit = np.where(f > 1e-9, net.rate_a / np.where(f > 1e-9, f, 1.0), np.inf) * net.base_mva
    k = int(np.argmin(limit))
    return limit[k], k


say(f"Iberian side: {side.sum()} buses; the exchange spread evenly over both sides")
lim, k = first_limit(net.status)
say(f"all branches in service: the first rating reached is that of branch {k} ({country[net.from_bus[k]]}-{country[net.to_bus[k]]}, "
    f"{'in' if k in CUT else 'not in'} the cut) at {lim:,.0f} MW")
worst = []
for out in CUT:
    st = net.status.copy(); st[out] = 0
    lim, k = first_limit(st, out)
    worst.append(lim)
    say(f"branch {out} of the cut lost: branch {k} ({country[net.from_bus[k]]}-{country[net.to_bus[k]]}, {'in' if k in CUT else 'not in'} the cut) at {lim:,.0f} MW")
say(f"the cut under the N-1 criterion for its own branches, over the whole grid: {min(worst):,.0f} MW")
n1 = transfer_limit_n1(net, pattern, sparse=True)
k, e = n1.outage, n1.limiting_branch
say(f"the cut under the N-1 criterion over every non-islanding loss of the grid: {n1.limit * net.base_mva:,.0f} MW, "
    f"the loss of branch {k} ({country[net.from_bus[k]]}-{country[net.to_bus[k]]}, {'in' if k in CUT else 'not in'} the cut, "
    f"{kv[net.from_bus[k]]:.0f} kV) bringing branch {e} ({country[net.from_bus[e]]}-{country[net.to_bus[e]]}, "
    f"{'in' if e in CUT else 'not in'} the cut, {kv[net.from_bus[e]]:.0f} kV, {net.rate_a[e] * net.base_mva:,.0f} MVA) to its rating")
fr = (country == "FR") & ~side                       # the exchange taken out in France alone, as in security_results.py
n1_fr = transfer_limit_n1(net, np.where(side, 1.0 / side.sum(), 0.0) - np.where(fr, 1.0 / fr.sum(), 0.0), sparse=True)
say(f"taken out in France alone: {n1_fr.limit_intact * net.base_mva:,.0f} MW intact, {n1_fr.limit * net.base_mva:,.0f} MW under the N-1 criterion "
    f"over every non-islanding loss (the loss of branch {n1_fr.outage}, branch {n1_fr.limiting_branch} at its rating)")
