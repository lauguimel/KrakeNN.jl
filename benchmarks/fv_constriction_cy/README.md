# Carreau-Yasuda twin fit on a periodic constriction (steady FV)

Recover the parameters of a Carreau-Yasuda viscosity law from steady velocity
data with the steady finite-volume Newton solver and its discrete adjoint.
The case is the constriction of Sunol et al. (arXiv 2510.24673), Fig. 2, in
steady state, the same physical problem as the LBM calibration in
`benchmarks/validation/gnf_calibration/`.

## Case

- Channel of length 8 (periodic in x) and height 4, no-slip walls at y = 0 and
  y = 4, two semicircular obstacles of radius 1.5 centred at (4, 0) and (4, 4):
  throat gap 1.
- Uniform body force G = 5 along x. Navier-Stokes by default (`CYFIT_CONV`).
- Carreau-Yasuda law `eta = eta_inf + (eta0 - eta_inf) (1 + (lambda gamma)^a)^((n-1)/a)`,
  truth eta0 = 1, eta_inf = 0.02, lambda = 5, n = 0.7, a = 2. KrakeNN parameter
  order `ClassicalLaw(CarreauYasuda)`: `[eta0, eta_inf, lambda, a, n]`.
- Shear-rate regularisation `eps = 1e-3` in `FVLawViscosity` (needed for any
  a < 2 and for finite a-derivatives; its effect on eta is below 1e-5).

## Units

The LBM version (`benchmarks/validation/gnf_calibration/common.jl`, lines
11-15, 49, 52-53, and its README) uses reduced units: length = one unit of the
8 x 4 domain, density 1, kinematic viscosity nu0 = eta0, time L^2/nu0, reduced
force G* = G_lat m^3/nu0^2, reduced relaxation time k* = lambda nu0/m^2,
eta_inf* = eta_inf/eta0. The FV problem is written directly in these units:
eta0 = 1, the FV source (body force per unit mass) = G* = 5, lambda = k* = 5,
eta_inf = 0.02. The LBM calibration ran at 0.1-0.3 G* because of its Mach
limit; FV runs at G* = 5.

## Geometry: curved immersed walls

The walls are immersed profile walls (`FVProfileWall`, quadratic ghost
closure, M3 mass treatment), not a staircase mask. Immersed walls must keep
3h from the domain sides, so the computational domain is padded with P = 4
solid cells at the bottom and at the top: Nx = 8/h, Ny = 4/h + 2P. The lower
wall is `y = P h + b(x)` (solid below), the upper one `y = P h + 4 - b(x)`
(solid above), with b the semicircle on [2.5, 5.5] and 0 elsewhere. The
semicircle is a polyline of 2 nq segments equally spaced in angle (nq = 256
per quarter), mirror-symmetric about x = 4; the vertical tangents at x = 2.5
and 5.5 become steep finite slopes. h must be 1/2^k (exact domain width).
The walls are flat at x = 0 and x = 8, so nothing is cut across the periodic
seam.

## Objective and fit

- Observations: u and v at every fluid cell with |x - 4| <= 1.5 (the throat
  window, all fluid y).
- Loss `J = 1/2 sum (u - u*)^2 / sum (u*)^2`.
- Gradient: analytic dJ/dU, then `fv_steady_adjoint` with `FVLawParameters`
  (one refactorisation and one transposed solve per gradient).
- Variables `(ln eta_inf, ln lambda, n, a)`, eta0 = 1 fixed. BFGS with Armijo
  backtracking (`benchmarks/validation/gnf_calibration/bfgs.jl`, the
  optimiser of `benchmarks/fv3d/v5d_fit_carreau.jl`), step capped at
  (0.3, 0.5, 0.1, 0.5).
- One Newton solver for the whole fit; each solve is warm-started from the
  previous state (fallbacks: pseudo-transient continuation from it, from the
  best state, from rest).
- Twin data: the near-Newtonian law (eta_inf 0.2, lambda 1, n 0.95, a 2) is
  solved from rest, continued to the true law (data state), then to the start
  law (fit start).

### Optional fifth unknown: the body force

With `CYFIT_FIT_G=1` the variables are `(ln eta_inf, ln lambda, n, a, ln G)`:
the law and the driving force are learned together from the velocities. The
twin data stay at the true force `CYFIT_G` (5); the fit starts from
`CYFIT_G_START` (4.0); the BFGS step on ln G is capped at 0.3.

- G is written into the solver with `fv_set_params!(solver,
  FVUniformSource(1), [G])` (x-momentum source of every cell, the same array
  layout the case builder fills), at every solve, including the continuation
  and Newton warm starts. The Newton tolerance stays `atol_rel * CYFIT_G * h^2`.
- Gradient: the x-momentum row of every non-solid cell contains `-h^2 G`
  (`src/methods/inc_ns/fv_steady_residual.jl:526`), so
  `dJ/dG = -lambda' dR/dG = h^2 sum lambda_u`. It reuses the adjoint state
  `lambda` of the law gradient (returned by `fv_steady_adjoint` in its stats):
  one refactorisation and one transposed solve per gradient, plus one residual
  evaluation with a dual source (the package's `FVUniformSource` contraction).
- The continuation from the twin data to the start moves the law and ln G
  together; the near-Newtonian law is solved at the true G.

### Optional data mode: finer grid and noise

By default the data are a same-grid, noise-free twin, so the loss can go to
round-off. `CYFIT_DATA_H` and `CYFIT_NOISE` make the data less idealised. It
is still a numerical twin (the data come from the same solver and the same
law), now with a grid gap and noise.

- `CYFIT_DATA_H = h/r`, r an integer (intended: h/2): the case is built and
  solved a second time at the data spacing (true law, true G, same polyline,
  its own Newton solver and the same easy-law -> truth continuation), with
  `r P` padding cells so that the channel bottom `y0 = P h` (and therefore the
  walls) is at the same physical place on both grids. Its velocity is then
  restricted to the fit-grid window cells: each coarse value is the average of
  the r x r fine cells that tile the coarse cell (for r = 2 the coarse centre
  is their common corner). A coarse window cell is kept only if it is fluid on
  the fit grid and all its fine cells are fluid on the data grid; the others
  (near the curved walls) are dropped from the misfit, and their number is
  printed and written to `result.toml`. Why this is consistent:
  `common.jl`, comment block above `cy_ratio`.
- `CYFIT_NOISE` (0): additive Gaussian noise on every kept u and v entry,
  independently, standard deviation `CYFIT_NOISE * max |u, v|` over the kept
  entries, from `Random.MersenneTwister(CYFIT_SEED)` (seed 1 by default). The
  stream is reproducible for a given seed and Julia version: both are written
  to `result.toml`.
- The misfit keeps its form; its normalisation `sum (u*)^2` is taken on the
  noisy target.
- Two reference losses are reported: the loss floor due to the noise (misfit
  of the noise-free restricted data against the noisy data) and the loss of
  the true parameters on the fit grid (the fit grid is solved at the true law
  anyway, on the continuation to the start), with noisy and noise-free data.
  The second one measures the discretisation gap between the two grids: the
  fit cannot be expected to go below it, and the parameters it finds are the
  best ones for the fit grid, not exactly the true ones.
- Stops: the loss cannot reach `CYFIT_FTARGET` (1e-14, unchanged) in this
  mode; the fit ends on the relative-decrease stop `CYFIT_FTOL` (1e-12), the
  step stop (1e-10 in x), a failed line search, or `CYFIT_MAXITER`.
- `CYFIT_DATA_H` unset (= `CYFIT_H`) and `CYFIT_NOISE=0` run the original
  code path: same history, same numbers, no `data` table.

## Files

- `common.jl`: case builder `constriction_problem`, window misfit, Newton
  attempts, continuation, `fit_cy`, viscosity-curve error.
- `run_twin_fit.jl`: twin data, fit, outputs.
- `aqua_test.sh`, `aqua_fit.sh`: run the test file and the fit inside a
  cluster job (they submit nothing). They expect `src/` (git archive of the
  branch) and `env/` (project developing `src/`) in the working directory and
  `JULIA_BIN` in the environment.
- `test/analytical/fv_constriction_cy_test.jl` (repository test folder):
  builder symmetry and area, plane Poiseuille and seam on the padded flat
  channel, adjoint gradient vs central differences (law parameters and G),
  twin recovery smoke (4 and 5 unknowns), finer-grid restriction of a plane
  Poiseuille solution (h = 1/8 fit grid, 1/16 data) and the noise generator.

## Running

From the repository root (or with `src/` and `env/` as in the scripts):

```bash
# CPU test (small grids)
julia --project=. test/analytical/fv_constriction_cy_test.jl
# GPU twin fit, default grid h = 1/32 (256 x 136)
CYFIT_BACKEND=cuda CYFIT_TAG=h32_cuda julia --project=<env with CUDA, CUDSS> \
    benchmarks/fv_constriction_cy/run_twin_fit.jl
```

Environment of `run_twin_fit.jl`: `CYFIT_H` (`1/32`), `CYFIT_BACKEND`
(`cpu` | `cuda`), `CYFIT_MAXITER` (60), `CYFIT_TAG` (`h<1/h>_<backend>`),
`CYFIT_OUT` (`out`), `CYFIT_START` (`eta_inf,lambda,n,a`, default
`0.2,1.0,0.95,2.0`), `CYFIT_P` (4), `CYFIT_NQ` (256), `CYFIT_CONV`
(`upwind` | `central` | `stokes`), `CYFIT_G` (true body force of the data, 5),
`CYFIT_FIT_G` (0 | 1: fit ln G as a fifth unknown, default 0), `CYFIT_G_START`
(start body force when `CYFIT_FIT_G=1`, default 4.0), `CYFIT_ATOL_REL` (Newton
`||R||inf <= atol_rel G h^2`, 1e-10), `CYFIT_STEPS` (continuation steps, 8),
`CYFIT_FTARGET` (1e-14), `CYFIT_GTOL_REL` (0: no gradient stop, since it is relative to the start gradient and a start near the truth stops early),
`CYFIT_FTOL` (relative loss-decrease stop, 1e-12), `CYFIT_DATA_H` (data grid
spacing, default `CYFIT_H`; `h/r`, r integer), `CYFIT_NOISE` (relative noise
standard deviation, 0), `CYFIT_SEED` (noise seed, 1). Without `CYFIT_TAG`,
the data mode appends `_d<1/h_data>` and `_noise<sd>_seed<seed>` to the tag.
Packages used besides KrakeNN: standard libraries
(LinearAlgebra, Printf, Random, Statistics, TOML, Test), and CUDA.jl + CUDSS.jl for
the GPU.

## Outputs (`out/<tag>/`)

- `history.csv`: one row per accepted BFGS point: `iteration`, `loss`,
  `grad_norm` (infinity norm of dJ/dx), `eta_inf`, `lambda`, `n`, `a`,
  `G` (only with `CYFIT_FIT_G=1`),
  `newton_iterations` (Newton iterations since the previous row, line-search
  trials included), `seconds` (since the fit start).
- `result.toml`: `true`, `start`, `final` laws; `rel_err` (final/true - 1 for
  eta_inf, lambda, n, a); `viscosity_curve` (max and median of
  |eta_fit/eta_true - 1| on 65 log-spaced shear rates in [0.1, 10], and the
  same for the start law); `loss` (start, final); `optimizer` (stop reason,
  iterations, evaluations, final x and gradient); `grid` (h, Nx, Ny, P, nq,
  fluid cells, unknowns, observations); `physics` (G, convection, eps, Newton
  tolerance); `backend`; `timing`; with `CYFIT_FIT_G=1` also `rel_err.G` and
  `body_force` (true, start, final G and its relative error); in the data
  mode also `data` (h_data, ratio, P_data, kept and dropped cells, noise
  relative sd and sigma, seed, RNG, Julia version, `loss_floor_noise`,
  `loss_true_params`, `loss_true_params_noise_free`, ftarget, ftol).

The script prints one `ITER` line per accepted point and `CYFIT` summary
lines (`CYFIT final` includes G and its relative error when it is fitted; in
the data mode `CYFIT data`, `CYFIT loss floor` and a last `CYFIT final loss`
line compare the final loss with the noise floor and the true-parameter loss).
Exit status 1 only when no descent step was accepted.
