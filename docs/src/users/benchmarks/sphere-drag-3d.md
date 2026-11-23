# 3D STL sphere drag (Re = 20)

This page checks the drag on a sphere read from an STL file against a free-stream
correlation. The case is set up in the
[sphere from an STL file example](../tutorials/sphere-drag-3d.md).

**Reference**: Clift, Grace & Weber, *Bubbles, Drops, and Particles* (1978):
`C_d = (24/Re)(1 + 0.15 Re^0.687)`, which gives `C_d ≈ 2.61` at `Re = 20`.

**Setup**:
- Sphere of radius `R = 16` cells (`D = 32`), `Re = 20`, D3Q19 lattice, interpolated
  bounce-back on the STL surface.
- Duct widths giving a blockage `D/W` from 20 % to 6 %.
- Drag `C_d = 2 F_x / (u_in² A)`, `A` the frontal area, by momentum exchange.
- CUDA Float64.

![sphere drag convergence](sphere-drag-3d.png)

| Blockage `D/W` | `C_d` |
|---------------:|------:|
| 20 %           | 5.438 |
| 14.3 %         | 4.470 |
| 10 %           | 3.830 |
| 8 %            | 3.582 |
| 6 %            | 3.381 |
| `D/W → 0` (fit) | 2.84 |
| Clift (1978)   | 2.61  |

**Verdict**: the confined drag falls steadily as the walls recede; a quadratic
least-squares fit of the five points (R² = 0.9998) gives a free-stream `C_d ≈ 2.84`,
8.9 % above Clift. The remaining gap comes from the lattice resolution of the sphere
(details below); the drag path itself matches the analytic-sphere driver.

::: details How this is tested

**Why the gap is resolution-limited.**
- At fixed 20 % blockage, refining `R = 8 → 16` moved `C_d` by −2.5 % (5.58 → 5.44)
  toward the reference; extrapolating `R → ∞` would close the gap further.
- The `D/W = 6 %` case uses a shorter box (`Nx = 256` instead of `384`) to fit Float64
  in 80 GB, which biases its `C_d` slightly high.
- A cylindrical-tube wall correction (Haberman–Sayre) over-corrects for this square
  duct (per-point estimates 2.96–3.24), so the true limit lies below the tube model,
  consistent with the fit near 2.8.
- A combined blockage and resolution extrapolation has not been done.

**Self-consistency.** `test/test_sphere_stl_drag_krk.jl` checks that the STL `.krk`
sphere reproduces the analytic-sphere driver `run_sphere_libb_3d` (itself checked
against Clift) to 0.4 % at matched lattice placement. The STL surface is placed on
cell centres (`(i − 0.5)·dx`) and the analytic wall on nodes (`i − 1`), so the analytic
sphere is centred at `cx = 29.5`; the two wall-distance arrays then describe the same
obstacle (correlation 1.0). This test needs a GPU; on CPU it is a parse and placement
check.

**Reproduce.**

```bash
# self-consistency twin (GPU)
julia --project=. test/test_sphere_stl_drag_krk.jl

# blockage sweep (CUDA Float64), writes the .krk cases and the CSV
qsub bench/geometry_stl/sphere_drag_convergence.pbs   # R = 16: 20/14/10 % (+ R = 8 smoke)
qsub bench/geometry_stl/sphere_drag_lowblock.pbs      # R = 16: 8/6 % (80 GB GPU)
conda run -n kraken-v0-3-figures python bench/geometry_stl/plot_sphere_drag.py
```

Data: `bench/geometry_stl/sphere_drag_conv*.csv`. Driver path:
`run_simulation` → `run_obstacle_libb_3d`.
:::
