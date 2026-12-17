# Viscosity law fitted in a 2D channel

Script behind the docs example `docs/src/examples/fv_channel_viscosity_fit.md`. A
small neural network learns a viscosity law from a few noisy points of a velocity
profile, through the adjoint gradient of the steady finite-volume solver. CPU only.

## Case

- Channel of height 1, 4 × 64 cells (`FC_NY`), periodic along x, no-slip walls at
  the bottom and top, uniform body force 1 along x (`FC_FORCE`). Steady
  finite-volume Newton solver; Stokes residual (the flow is fully developed, so the
  inertial term is zero).
- Hidden law: Carreau–Yasuda, η0 = 0.1, η∞ = 0.005, λ = 1, a = 2, n = 0.4.
- Data: u at 16 cell centres across the channel (`FC_NOBS`), Gaussian noise of
  1 % of max u (`FC_NOISE`), seed 1 (`FC_SEED`). Same solver and grid as the fit.
- Unknown: the 19 weights of `DenseNet(1, (6,); activation = :tanh, output = :exp)`
  (`FC_H` hidden units). Input scale 6 Ū (Ū = mean measured velocity). Start: a
  Newtonian law with twice the true low-shear viscosity (`FC_NU_START`).
- Misfit J = ½ Σ ((u − d)/σ)²; 2J/N ≈ 1 means the fit has reached the noise.
- Gradient: `fv_steady_gradient` (discrete adjoint). `FC_GRAD_CHECK=1` (default)
  prints three `GRADCHECK` lines comparing it with central finite differences at
  the start point.
- Optimiser: BFGS (`benchmarks/validation/gnf_calibration/bfgs.jl`), at most 300
  iterations (`FC_ITERS`), step capped at 0.5 per weight (`FC_MAX_STEP`).

Why a `DenseNet` and not `LearnedViscosity`: `test/analytical/lbm_law_test.jl`
(parts b and d) runs this set-up exactly (one-input `DenseNet` in `FVLawViscosity`,
periodic channel, body force, `fv_steady_gradient` with `FVLawParameters`), and
`test/analytical/incns_fv_densenet_test.jl` checks the 2D finite-volume weight
gradient against finite differences. `LearnedViscosity` is tested in the 2D
finite-volume solver only with a second input (a cell field).

## Run (Aqua, CPU job)

The job folder `W` must contain `src/` = the repository tree including this folder.

    cd $W/src/docs/showcase/fv_channel_fit
    qsub -v W=$W run_fv_channel_fit.pbs

Locally on any machine with Julia 1.11 or later, from the repository root:

    julia --project=docs/showcase/fv_channel_fit -e 'using Pkg; Pkg.instantiate()'
    julia --project=docs/showcase/fv_channel_fit docs/showcase/fv_channel_fit/fv_channel_fit.jl

## Expected run time (estimate, not measured)

Package setup and precompilation 10–30 min in a fresh depot. The fit itself: 768
unknowns, each iteration one warm Newton solve plus one adjoint solve, under a
minute for 300 iterations.

## Outputs (in `FC_OUT`, default `output/` here; `$W/out_fvchan` in the PBS job)

- `fv_channel_fit_iterations.csv`: one row per accepted iteration (misfit, gradient
  norm, law error over the band, fitted ν at five sample shear rates).
- `fv_channel_fit_law.csv`: ν(γ̇) of the hidden law, the start and the fit; `in_flow`
  marks the shear rates present in the flow.
- `fv_channel_fit_profile.csv`, `fv_channel_fit_data.csv`: profiles and measured points.
- `fv_channel_fit_summary.toml`: case, band, stop reason, final numbers, gradient
  check, timings.

## Figure

    conda run -n kraken-v0-3-figures python plot_fv_channel_fit.py <FC_OUT>

writes `docs/src/assets/figures/examples/fv_channel_fit.png` (dark theme, uses
`krakendark` when it can find it).
