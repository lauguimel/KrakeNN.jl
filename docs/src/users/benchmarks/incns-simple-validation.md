# SIMPLE solver: channel and cavity

Two checks of the [SIMPLE solver](../../methods/fv-simple.md): a channel flow with an
exact solution, and the lid-driven cavity against the reference data of
[Ghia et al. (1982)](@cite ghia1982high). All runs on the CPU, Float64.

## Plane Poiseuille flow

Periodic channel of height `H`, driven by a body force `G`, 8 × 64 cells. The exact
profile is the parabola `u(y) = (G/2μ) y (H − y)`. The converged profile has no
cross-flow and converges at second order in space.

![Poiseuille profile against the analytic parabola](../incns-poiseuille.png)

## Lid-driven cavity

Centreline profiles: `u(y)` on the vertical centreline `x = 0.5` and `v(x)` on the
horizontal centreline `y = 0.5`, compared with Ghia et al. Deviations are the largest
centreline difference, as a fraction of the lid speed.

| Case | Grid | Max. deviation | Test threshold |
|---|---|---|---|
| Poiseuille | 8 × 64 | 0.033 % (relative L2) | 1 % |
| Cavity, Re = 100 | 128² | 0.69 % | 5 % |
| Cavity, Re = 1000 | 256² | 4.16 % | – |
| Cavity, Re = 1000 | 512² | 2.31 % | – |

![Cavity Re = 100 centrelines against Ghia et al.](../incns-cavity-re100.png)

![Cavity Re = 1000 centrelines against Ghia et al.](../incns-cavity-re1000.png)

At Re = 1000 the error comes from first-order upwind convection at the steep peaks and
falls with the grid. The 512² run is the GPU benchmark case
([SIMPLE on GPU](incns-simple-gpu.md)).

```@raw html
<details><summary>How this is tested</summary>
```

- `test/analytical/incns_poiseuille.jl`: profile within 1 % (relative L2) of the parabola.
- `test/analytical/incns_cavity_mg_ghia.jl`: Re = 100 centrelines within 5 % of Ghia et al.
- Data and figures: `julia --project=. -t auto docs/generate_incns_figures.jl` (CSV), then
  `conda run -n kraken-v0-3-figures python docs/plot_incns_validation.py`.
- 512² value: the A100 cavity run recorded in `benchmarks/results/`.

```@raw html
</details>
```
