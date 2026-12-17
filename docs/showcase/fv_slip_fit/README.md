# Wall slip length fitted from a velocity profile

Script behind the docs example `docs/src/examples/fv_slip_length_fit.md`. The
Navier slip length of the bottom wall of a channel is fitted to sixteen noisy
points of the velocity profile, through the adjoint gradient of the steady
finite-volume solver. CPU only.

## Case

- Channel of height 1, 4 × 64 cells (`SL_NY`), periodic along x, uniform body
  force 1 along x (`SL_FORCE`), viscosity 0.1 (`SL_NU`). Navier slip on the
  bottom wall (`SL_SIDES`, default `S`), no slip on the top wall. Steady
  finite-volume Newton solver, Stokes residual (fully developed flow).
- Hidden slip length 0.08 channel heights (`SL_ELL`); start 0.005 (`SL_ELL_START`).
  `FVNavierSlip(b)` takes the mobility b = ℓ/ν.
- Data: u at 16 cell centres (`SL_NOBS`), Gaussian noise of 1 % of max u
  (`SL_NOISE`), seed 1 (`SL_SEED`). Same solver and grid as the fit.
- Unknown: ln b. Misfit J = ½ Σ ((u − d)/σ)².
- Gradient: `fv_steady_gradient` with `FVProblemMap(fv_with_slip_parameters, 1)`,
  the parameter map tested in `test/analytical/incns_fv_slip_derivatives.jl`.
  `SL_GRAD_CHECK=1` (default) prints a `GRADCHECK` line against a central finite
  difference at the start.
- Optimiser: BFGS (`benchmarks/validation/gnf_calibration/bfgs.jl`), at most 50
  iterations (`SL_ITERS`). Then a scan of the misfit over 41 slip lengths
  (`SL_SCAN`) for the figure.

## Run (Aqua, CPU job)

    cd $W/src/docs/showcase/fv_slip_fit
    qsub -v W=$W run_fv_slip_fit.pbs

Locally, from the repository root:

    julia --project=docs/showcase/fv_slip_fit -e 'using Pkg; Pkg.instantiate()'
    julia --project=docs/showcase/fv_slip_fit docs/showcase/fv_slip_fit/fv_slip_fit.jl

## Expected run time (estimate, not measured)

Package setup 10–30 min in a fresh depot. The fit and the scan: 768 unknowns,
under a minute.

## Outputs (in `SL_OUT`, default `output/` here; `$W/out_fvslip` in the PBS job)

- `fv_slip_fit_iterations.csv`, `fv_slip_fit_profile.csv` (with the exact
  profile for slip on the bottom wall), `fv_slip_fit_data.csv`,
  `fv_slip_fit_scan.csv`, `fv_slip_fit_summary.toml`.

## Figure

    conda run -n kraken-v0-3-figures python plot_fv_slip_fit.py <SL_OUT>

writes `docs/src/assets/figures/examples/fv_slip_fit.png`.
