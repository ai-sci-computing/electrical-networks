# The voltage limit

The power flow along a loading direction, its fold, and the reactive limits of the generators. The scripts write into `figures/` and `results/` and read `data/matpower/`; `continuation_figure.py` also reads the certified solutions in `../solution_set/results/`.

- `continuation_figure.py`: the two-bus curve, its fold and its boundary in the plane of the loads, Newton's convergence on four networks, the fourteen-bus operating point, its nose with the fold computed directly, the smallest singular value along the curve, the margin sensitivities and the whole solution curve through zero; numbers to `results/statics_numbers.log`.
- `limits_figure.py`: the curve of the fourteen-bus system with the reactive limits of its generators against the curve without them; numbers to `results/limits_numbers.log`.
- `limits_animation.py`: the same curve as an animation with the generators framed by their state (`ieee14_limits.gif`) and two stills.
- `shared_results.py`: the loading limits and base states with the shared active balance, without and with the reactive limits, beside those of a single slack bus, to `results/shared_results.log`; it writes no figure and can run at any point.
