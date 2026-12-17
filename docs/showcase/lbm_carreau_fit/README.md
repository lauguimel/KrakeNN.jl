# Carreau law fitted with the lattice Boltzmann solver

Script behind the docs example `docs/src/examples/lbm_carreau_fit.md`. The three
free parameters of a Carreau viscosity law are fitted to noisy velocity fields of
a channel narrowed by two half-disks, through the steady adjoint gradient of the
lattice Boltzmann solver. CPU only, no Enzyme.

## Case

- Domain 8 × 4 units, 32 × 16 nodes (`LC_M` = 4 nodes per unit), periodic along
  x, walls at the bottom and top, a half-disk of radius 1.5 on each wall at
  x = 4. Uniform body force along x, three values: reduced force 0.5, 1 and 1.5.
  Steady D2Q9 flow by `run_gnf_periodic_steady`.
- Law: `CarreauYasuda(eta_0, eta_inf, lambda, a, n)` with η0 = ν0 known and
  a = 2. Free: θ = (ln η∞*, ln k*, n), η∞* = η∞/η0, k* = λ ν0/m². Truth
  η∞* = 0.02, k* = 5, n = 0.7. Start: factors 1.5, 0.6, 1.3 on the truth
  (`LC_START`).
- Data: both velocity components at every fluid node for each force, Gaussian
  noise of 1 % of the largest speed of that force (`LC_NOISE`), seed 1
  (`LC_SEED`). Same solver and grid as the fit.
- Misfit J = Σ ½ ((u − d)/σ)²; 2J/M ≈ 1 means the fit has reached the noise.
- Gradient: `gnf_steady_gradient` (steady discrete adjoint, GMRES, tolerance
  1e-8), one per force. `LC_GRAD_CHECK=1` (default) prints three `GRADCHECK`
  lines comparing it with central finite differences at the start point.
- Optimiser: BFGS (`benchmarks/validation/gnf_calibration/bfgs.jl`), at most
  100 iterations (`LC_ITERS`).

Same case and parameter map as `benchmarks/validation/gnf_calibration/`, written
here with the exported functions only.

## Run (Aqua, CPU job)

The job folder `W` must contain `src/` = the repository tree including this folder.

    cd $W/src/docs/showcase/lbm_carreau_fit
    qsub -v W=$W run_lbm_carreau_fit.pbs

Locally on any machine with Julia 1.11 or later, from the repository root:

    julia --project=docs/showcase/lbm_carreau_fit -e 'using Pkg; Pkg.instantiate()'
    julia --project=docs/showcase/lbm_carreau_fit docs/showcase/lbm_carreau_fit/lbm_carreau_fit.jl

## Expected run time (estimate, not measured on this script)

Package setup 10–30 min in a fresh depot. On 32 × 16 one forward from rest
takes about 0.1 s and one adjoint about 0.1 s on one CPU core (cost bench of
`benchmarks/validation/gnf_calibration`); with three forces and warm starts, a
few minutes for 100 iterations.

## Outputs (in `LC_OUT`, default `output/` here; `$W/out_lbmcar` in the PBS job)

- `lbm_carreau_fit_iterations.csv`: one row per accepted iteration (misfit,
  gradient norm, η∞*, k*, n).
- `lbm_carreau_fit_law.csv`: ν/ν0 against reduced shear rate for the hidden law,
  the start and the fit; `in_flow` marks the shear rates present in the flows.
- `lbm_carreau_fit_profile.csv`: u_x on one column for the three forces.
- `lbm_carreau_fit_field.csv`: speed of the measured and fitted flow, largest force.
- `lbm_carreau_fit_summary.toml`: case, truth, start, fit, errors, gradient
  check, timings.

## Figure

    conda run -n kraken-v0-3-figures python plot_lbm_carreau_fit.py <LC_OUT>

writes `docs/src/assets/figures/examples/lbm_carreau_fit.png`.
