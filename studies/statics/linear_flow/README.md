# Linear flow and contingencies

`security_results.py` computes the N-1 screens on the Polish grid (`case2383wp`) and on PEGASE (`case9241pegase`), the self-sensitivities and outage factors on the continental European grid, and the linear against the full flow on the 14-, 118- and 300-bus systems; results to `results/`. `post_figures.py` draws the figures from them into `figures/`. Run in this order:

```
python studies/statics/linear_flow/security_results.py
python studies/statics/linear_flow/post_figures.py
```

Needs the datasets `matpower` and `osm` of `scripts/fetch_data.py`.

`pyrenees_whole_grid.py`: the exchange across the Pyrenees cut that the ratings admit, checked over every branch of the continental grid and not only over the four branches of the cut, with all branches in service and after the loss of each branch; it runs after `security_results.py` and writes `results/pyrenees_whole_grid.log`.

`security_figure.py`: the distribution factors, the effective resistance and the outage factors on a triangle and on the IEEE 14-bus system (`ptdf_lodf.png`).
