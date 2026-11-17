# Hidden obstacles, found from the flow

Hero animation of the docs home page. A 2D channel holds three cylinders. A
synthetic full velocity field is computed for the true geometry; the fit then
starts from a wrong geometry (centres about one diameter off, radii ±30 %) and
moves the nine unknowns (x, y, r of each cylinder) until the computed flow
matches the data. The animation shows the speed field, PIV-style particle
streaks, the true cylinders as dotted outlines and the current cylinders
sliding and resizing onto them.

## Case

- Domain [0,10]×[0,4], h = 1/32 (320×128 cells; `HO_N` changes cells per unit length).
- Parabolic inlet (W, mean speed 1), outlet (E), no-slip walls (S, N), Re = 20 (`HO_RE`).
- Steady finite-volume Newton solver with immersed curved walls
  (`fv_immersed_boundary`, quadratic closure, M3 mass treatment), on GPU (CUDSS).
- Misfit J = ½ Σ |u − u*|² / Σ |u*|² over all cells.
- Optimiser: BFGS (`benchmarks/validation/gnf_calibration/bfgs.jl`) with step caps
  0.2 per centre coordinate and 0.05 per radius per iteration; stops at 60
  iterations or J < 1e-8.
- Each iteration reuses the solver through `FVShapeMap` while the cell layout is
  unchanged and rebuilds it otherwise; Newton is warm-started from the previous state.

## Gradient

The shape gradient is the discrete adjoint of the solver (`HO_GRAD=adjoint`,
default): one transposed solve per iteration through `FVShapeMap`, valid for
the cell layout of the current geometry. `HO_GRAD=fd` (central finite
differences, 18 extra solves per iteration) exists only as a cross-check:
`HO_GRAD_CHECK=1` prints `GRADCHECK` lines comparing both at the start point.

## Aqua commands

The job folder `W` (default `$HOME/kraken_showcase_hobs`) must contain `src/` =
the repository tree including this folder (it is not committed yet: copy it).

    cd $W/src/docs/showcase/hidden_obstacles
    qsub -v HO_SMOKE=1,HO_GRAD_CHECK=1 run_hidden_obstacles.pbs   # smoke: h=1/12, 3 iterations
    qsub -l walltime=02:00:00 run_hidden_obstacles.pbs             # full

Variant with three clearly different sizes (0.25, 0.65, 0.40), started from three
equal radii, so the cylinders move and resize:

    qsub -l walltime=02:00:00 -v HO_CASE=sizes,HO_ITERS=100,HO_OUT=$W/out_sizes run_hidden_obstacles.pbs

Render only, from saved snapshots:

    julia --project=. render_hidden_obstacles.jl $W/out_full

## Expected runtime (estimate, not measured)

Full run on one H100: setup/precompile 10–30 min in a fresh depot, fit 10–20 s
per iteration (about 10–20 min), rendering 2–5 min. Smoke: a few minutes plus setup.

## Outputs (in `$W/out_full` or `$W/out_smoke`)

- `snapshots/iter_###.bin|.toml`: u, v, solid mask and parameters/misfit of every iterate.
- `static.toml`, `static_truth.bin`, `summary.toml`.
- `hidden_obstacles.mp4`, `hidden_obstacles.gif` (≤ 5 MB, 1600 px wide when it
  fits; the encoder lowers fps, colours, then width otherwise),
  `hidden_obstacles_frame.png` (final frame).
