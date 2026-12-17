# Cylinder radius found from its drag, with a .krk file

Script behind the docs example `docs/src/examples/krk_cylinder_radius_fit.md`.
The case file `examples/sensitivity_cylinder.krk` (unchanged) returns the drag
coefficient of a cylinder in a channel and its derivative with respect to the
radius. The script calls it with a new radius each time (`run_simulation(file;
R = r)` overrides `Define R`) and applies Newton's method until the drag matches
a measured value. CPU, Float64, needs Enzyme.

## Case

- Lattice Boltzmann, 48 × 16 nodes, parabolic inlet, pressure outlet, walls top
  and bottom, ν = 0.05, cylinder centred at (12, 8).
- Measurement: Cd at R = 4.4 (`KR_R_TRUE`), computed by the same file; no noise
  by default (`KR_NOISE`).
- Start: R = 3.75 (`KR_R_START`), the value in the file.
- Newton: R ← R − (Cd − Cd_meas)/(dCd/dR), step capped at 0.5 (`KR_MAX_STEP`),
  stop at |Cd − Cd_meas| ≤ 1e-5 Cd_meas (`KR_RTOL`) or 12 steps (`KR_ITERS`).
- `KR_GRAD_CHECK=1` (default): a `GRADCHECK` line compares dCd/dR with a
  central finite difference of step 0.05 at the start radius.
- Sweep: Cd and dCd/dR at 11 radii from 3 to 5 (`KR_SWEEP_N`, `KR_SWEEP_LO`,
  `KR_SWEEP_HI`) for the figure.

## Run (Aqua, CPU job)

    cd $W/src/docs/showcase/krk_radius_fit
    qsub -v W=$W run_krk_radius_fit.pbs

Locally, from the repository root:

    julia --project=docs/showcase/krk_radius_fit -e 'using Pkg; Pkg.instantiate()'
    julia --project=docs/showcase/krk_radius_fit docs/showcase/krk_radius_fit/krk_radius_fit.jl

## Expected run time (estimate, not measured)

Package setup including Enzyme 15–40 min in a fresh depot. About 20 calls of the
case file (truth, gradient check, Newton steps, sweep), each a steady solve plus
one adjoint on 48 × 16 nodes; the first call also compiles the Enzyme reverse
passes. Budget: under an hour.

## Outputs (in `KR_OUT`, default `output/` here; `$W/out_krkrad` in the PBS job)

- `krk_radius_fit_iterations.csv`: R, Cd, dCd/dR and residual per Newton step.
- `krk_radius_fit_sweep.csv`: R, Cd, dCd/dR, number of cut links and of solid
  nodes per sweep radius.
- `krk_radius_fit_summary.toml`: case, measurement, fit, gradient check, timings.

## Figure

    conda run -n kraken-v0-3-figures python plot_krk_radius_fit.py <KR_OUT>

writes `docs/src/assets/figures/examples/krk_radius_fit.png`.
