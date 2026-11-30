"""The random starts of the optimal power flow repeated: which optima the same 21 starts reach in fifteen runs.

The random starts find the cheapest optimum "in every run" and others "in some"; the run-to-run differences trace to the last bit of Accelerate's dot products, so
no single run's tally is reproducible, and the frequencies to quote are those over the fifteen runs here. Until
2026-10-29 a five-run tally existed only from a scratch script; this is that script, with the runs raised to fifteen on 2026-11-07. Each run is
gridnet.opf.ac_opf_multistart with the case's own start and 20 random starts (seed 0, angles in +-90 degrees), on
every case of Bukhsh et al.'s archive that opf_results.py uses (Bukhsh et al. 2013, Sec. IV).

Run:  python studies/statics/optimal_power_flow/ms_repeat.py [case ...]   (with case names: only those, appended to the log and merged
      into the JSON, which is written after every case)
Writes results/ms_repeat.log and results/ms_repeat.json.
"""

import json
import sys
from pathlib import Path

from gridnet.network import read_matpower_dict
from gridnet.opf import ac_opf_multistart

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
BUKHSH = ROOT / "data" / "bukhsh_local_optima"
CASES_ALL = ["WB2", "WB3", "WB5", "case9mod", "LMBM3", "case22loop", "case30loop", "case39mod1", "case39mod2"]
RUNS = 15
CASES = sys.argv[1:] or CASES_ALL
log = open(OUT / "ms_repeat.log", "a" if sys.argv[1:] else "w")
say = lambda *a: (print(*a), print(*a, file=log), log.flush())

tally = json.loads((OUT / "ms_repeat.json").read_text()) if sys.argv[1:] and (OUT / "ms_repeat.json").exists() else {}
if not sys.argv[1:]:
    say(f"{RUNS} runs of the case's own start and 20 random starts (seed 0) per case; distinct optima per run")
for name in CASES:
    p = read_matpower_dict(BUKHSH / "testcases" / f"{name}.m")
    runs = []
    for _ in range(RUNS):
        ms = ac_opf_multistart(p, n_starts=20, seed=0)
        runs.append({"converged": sum(o is not None for o in ms.objectives), "distinct": [round(float(o), 2) for o in ms.distinct]})
    values = []  # one value per optimum: roundings of one optimum differ in the last digit between runs
    for v in sorted({v for r in runs for v in r["distinct"]}):
        if not values or abs(v - values[-1]) > 1e-4 * max(1.0, abs(v)):
            values.append(v)
    count = {v: sum(any(abs(v - w) <= 1e-4 * max(1.0, abs(v)) for w in r["distinct"]) for r in runs) for v in values}
    tally[name] = {"runs": runs, "found_in_runs": {str(v): c for v, c in count.items()}}
    say(f"{name}: " + ", ".join(f"{v:.2f} in {c} of {RUNS}" for v, c in count.items()) + f"; converged starts per run {[r['converged'] for r in runs]}")
    (OUT / "ms_repeat.json").write_text(json.dumps(tally, indent=1))
