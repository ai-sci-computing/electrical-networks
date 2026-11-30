# The structure of the solution set

Stage 1: lossless fixed-magnitude active-power model on the IEEE 14 topology; all solutions by homotopy continuation in `julia/` (HomotopyContinuation.jl), exchanged as CSV/JSON; winding numbers, stability and energy in Python. Stage 2: full AC power flow.

`export_inputs.py` writes the inputs of the Julia solvers, `data/ieee14_lossless.json` (lossless model) and `data/ieee14_ac.json` (full model with the case's bus types and the Newton operating point as the start of `julia/solve_ac.jl`), from MATPOWER's `case14`; run it first.

`adjacency_polytope.py`: the adjacency-polytope bound of Chen, Davis and Mehta 2018 for the fourteen-bus graph (149,568, the mixed volume itself), with the closed-form checks on a path and two rings, and the mixed volume by Bernstein's polarization formula against the bound on eleven small graphs (equal on all).

## The lossless count and its classification, in run order

```
python studies/statics/solution_set/export_inputs.py
cd studies/statics/solution_set/julia
julia --project=. solve_lossless.jl ../data/ieee14_lossless.json ../results/ieee14_lossless_solutions.csv
julia --project=. sweep_loading.jl ../data/ieee14_lossless.json ../results/ieee14_lossless_solutions ../results/sweep
cd ../../../..
python studies/statics/solution_set/analyze_solutions.py
python studies/statics/solution_set/sweep_analysis.py
python studies/statics/solution_set/loop_flow_example.py
python studies/statics/solution_set/post_figures.py
```

- `julia/solve_lossless.jl` (with `julia/lossless_system.jl`, the equations in the unit complex variables): all equilibria of the lossless flow by polyhedral homotopy, the real ones written for the Python side.
- `julia/sweep_loading.jl`: the same solutions followed by a parameter homotopy to every scaled injection.
- `analyze_solutions.py`: Morse index, potential and winding numbers of every equilibrium (`gridnet.equilibria.classify`), to `results/ieee14_lossless_classified.csv`.
- `sweep_analysis.py`: the classification at every loading and the barrier to the lowest saddle, to `results/sweep_classified.csv` and `results/sweep_barriers.csv`, and `figures/ieee14_loading_sweep.png`.
- `loop_flow_example.py`: the simple cycles of the graph, the single-bus saddles and the loop flows of the winding cells, from the classified equilibria.
- `post_figures.py`: the landscape, the two-bus roots, the ring's twisted states, the winding cells and the loading figures from the three CSV files.
- `explanatory_figure.py` (the roots of the two-bus equation in the complex plane) and `polytope_figure.py` (the Newton polytopes of the triangle, their Minkowski sum and the adjacency polytope) need no input and run at any point.

## The checks of the count (Julia, `julia/`)

- `validate_polyhedral.jl`, `validate_complete_graphs.jl`, `validate_monodromy.jl`, `validate_trace_test.jl`: the polyhedral solve against the known counts of trees, rings and complete graphs (Baillieul and Byrnes 1982, Table IV), monodromy against the complete solve, and the trace test on a four-bus system.
- `mixed_volume_vs_adjacency.jl`: the mixed volume against the adjacency-polytope bound of `adjacency_polytope.py` on seventeen graphs.
- `generic_more_seeds.jl`, `generic_random_susceptances.jl`, `perturbed_susceptances.jl`, `escaping_paths.jl`, `shared_endpoints.jl`, `susceptance_homotopy.jl`, `susceptance_homotopy_inspect.jl`: why the fourteen-bus count stops at 149,562, six below the mixed volume, at the case's susceptances.

## The full model (Julia, `julia/`)

- `solve_ac.jl` with `ac_system.jl`: monodromy on the full power flow with the case's bus types, from the operating point that `export_inputs.py` writes; `certify_ac.jl`: interval certification of its solutions (Breiding, Rose and Timme 2023).
- `solve_ac_polyhedral.jl`: the complete solve of the same system by the polyhedral homotopy in the complex form of Chen and Mehta 2018, voltages and their conjugates as separate unknowns. Its mixed volume is 211,320 for the case's bus types; two seeds pooled give 211,320 distinct solutions, 30 of them real, all certified by `certify_ac.jl` (`results/solve_ac_polyhedral.log`, `results/certify_ac_polyhedral.log`). The set of `solve_ac.jl` is contained in it.
- `solve_ac_zero_bus.jl`: the solutions with a voltage equal to zero, which the polyhedral solve cannot see. Only bus 7, the load bus without injection, can be at zero; bus 8 is then cut off and its angle is free. The rest of the network has 70,488 solutions with bus 7 at zero, two of them real, each a one-parameter family of solutions of the whole system (`results/solve_ac_zero_bus.log`).
- `mixed_volume_rectangular.jl` and `mixed_volume_complex.jl`: the mixed volume of the full model with every bus but the slack a load bus, in rectangular coordinates (49,283,072, Mehta, Nguyen and Turitsyn 2016, Table I) and in the complex form of Chen and Mehta 2018, system (5) (427,680, their Table IX).

Run every Julia script from `julia/` with `julia --project=. <script> ../data/<input>.json ...`, the arguments given in its header.
