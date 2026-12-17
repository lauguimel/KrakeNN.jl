# SIMPLE: velocity and pressure in turn

**What it is for.** A cheap way to reach a steady 2D flow when no gradient is needed.
SIMPLE [Patankar and Spalding (1972)](@cite patankar1972calculation) splits the coupled
velocity–pressure problem into small solves done one after the other, many times.

```@raw html
<div align="center">
  <img src="../assets/figures/methods/fv-simple-loop.svg" alt="SIMPLE outer iteration: current u and p, momentum solve with pressure frozen, pressure-correction Poisson equation, under-relaxed correction of u and p, repeat." width="100%"/>
</div>
```

## How it works

Each *outer iteration* does three things:

1. **Momentum.** Solve for a new velocity `u*` with the pressure frozen. `u*` does not
   conserve mass yet.
2. **Pressure correction.** Solve a Poisson equation (a Laplacian of the pressure
   correction equal to the divergence of `u*`) for the pressure change that removes the
   mass error.
3. **Correct.** Update velocity and pressure, each damped by an *under-relaxation*
   factor (`relax = (u = 0.7, p = 0.3)`), so the loop does not overshoot.

`solve_incns_simple` and `solve_incns_manifold` use the SIMPLEC variant by default
(`scheme = :simplec`, which changes the velocity correction of step 3; `:simple` is
also available).

The grid is colocated (all unknowns at cell centres) with the Rhie–Chow face velocity
[Rhie and Chow (1983)](@cite rhie1983numerical), as in the
[Newton solver](fv-concepts.md). Each solve is cheap, but the loop needs many outer
iterations, more on finer grids. Compared with [Newton](fv-newton.md), SIMPLE never
builds the Jacobian, so it needs less memory and returns no gradient.

## How the inner solves are done

- **Factorise once.** The pressure Poisson matrix depends only on the geometry, so it is
  factorised once (CHOLMOD on the CPU, cuDSS on the GPU) and reused at every outer
  iteration (`solve_incns_simple`, `solve_incns_cavity`, `solve_incns_manifold`).
- **Matrix-free multigrid.** `solve_incns_cavity_mg` solves both the momentum and the
  pressure equations with multigrid V-cycles that never assemble a matrix (red–black
  Gauss–Seidel smoothing). This is the path written for the GPU: every operation is a
  KernelAbstractions kernel, and the same source runs on CPU and GPU.

On a 512² cavity on one GPU, the tuned multigrid path runs about 33 times faster than
the same solver on the CPU of the node: [SIMPLE on GPU](../users/benchmarks/incns-simple-gpu.md).

## Run it

Plane Poiseuille flow, driven by a body force in a periodic channel:

```julia
using KrakeNN
res = solve_incns_simple(; nx=8, ny=64, H=1.0, mu=1.0, G=1.0,
                         relax=(u=0.7, p=0.3), tol=1e-10, maxiter=300)
res.converged, res.u, res.p
```

Lid-driven cavity with the multigrid path, CPU, then GPU (same source, two keywords):

```julia
res = solve_incns_cavity_mg(; nx=128, ny=128, U_lid=1.0, Re=100.0,
                            relax=(u=0.7, p=0.3), tol=1e-7, vel_tol=1e-6, maxiter=8000)

using CUDA
res = solve_incns_cavity_mg(; nx=512, ny=512, U_lid=1.0, Re=1000.0,
                            relax=(u=0.5, p=0.2), tol=1e-7, vel_tol=1e-6, maxiter=60000,
                            backend_ka=CUDABackend(), atype=CuArray{Float64})
```

The defaults (`norm_stride=25, mg_cycles=3, mom_mg_cycles=1`) are the measured fast
path. The CUDA-graph executor that completes the fastest GPU configuration is loaded by
hand: `include("src/methods/inc_ns/cavity_mg_cuda.jl")` after `using CUDA`.

The same drivers are reachable as `solve(params, IncNS(:cavity_mg))`. There is no `.krk`
keyword for the FV solvers.

## Related: unsteady projection

`solve_incns_projection` is the time-dependent sibling: an incremental
pressure-correction (fractional-step) scheme, explicit Adams–Bashforth convection and
Crank–Nicolson diffusion. Same grid and operators, no gradient.

## Limits

- 2D, Newtonian, laminar.
- No gradient: use the [Newton solver](fv-newton.md) to fit parameters.
- The cavity drivers use first-order upwind convection, which limits accuracy at high
  Reynolds number on coarse grids ([validation](../users/benchmarks/incns-simple-validation.md)).
  `solve_incns_simple` and `solve_incns_manifold` default to a second-order upwind
  variant (`momentum_advection = :linear_upwind`).

```@raw html
<details><summary>How this is tested</summary>
```

`test/analytical/incns_poiseuille.jl` (analytic channel profile),
`test/analytical/incns_cavity_mg_ghia.jl` (cavity against
[Ghia et al. (1982)](@cite ghia1982high)), `test/analytical/incns_manifold.jl`.
Results: [SIMPLE validation](../users/benchmarks/incns-simple-validation.md).

```@raw html
</details>
```
