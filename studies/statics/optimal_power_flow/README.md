# Optimal power flow

`opf_results.py` computes the DC against the AC optimal power flow on the fourteen-bus system with its nodal prices, the local optima of the cases of Bukhsh et al. (2013) with their certification as strict local minima, and the SDP and SOCP relaxations; results to `results/`. `loop_flow.py` follows the two optima of the 22-bus ring against the loading and draws `figures/loop_flow.png`. `post_figures.py` draws the remaining figures from the results. Run in this order:

```
python studies/statics/optimal_power_flow/opf_results.py
python studies/statics/optimal_power_flow/loop_flow.py
python studies/statics/optimal_power_flow/post_figures.py
```

Needs the extras `power` and `opf` and the datasets `matpower` and `bukhsh` of `scripts/fetch_data.py`.
