# Gradients by adjoint

**What it is for.** To fit parameters `θ` (the weights of a viscosity network, a driving
force, a wall speed, a shape) to measurements, an optimiser needs the gradient of the
misfit `𝒥` with respect to every parameter. The *adjoint* method gives all of it for
the price of one extra linear solve.

```@raw html
<div align="center">
  <img src="../assets/figures/methods/adjoint.svg" alt="Adjoint: converged flow and its Jacobian, one transposed solve for lambda, contraction with dR/dtheta from the residual kernel on dual numbers, gradient for every parameter at once." width="100%"/>
</div>
```

## What an adjoint is

The steady flow `U(θ)` satisfies `R(U, θ) = 0`. Changing one parameter changes `U`
through `J dU/dθ = −∂R/∂θ`: one linear solve per parameter, hundreds for a network.
The adjoint turns the order around. Solve once for the *adjoint state* `λ`, then every
component of the gradient is a cheap product:

```math
J^{\mathsf T} \lambda = \frac{\partial \mathcal{J}}{\partial U}, \qquad
\frac{d\mathcal{J}}{d\theta} = \frac{\partial \mathcal{J}}{\partial \theta} - \lambda^{\mathsf T} \frac{\partial R}{\partial \theta}.
```

`λ` says how much the misfit cares about the residual of each cell. KrakeNN uses the
*discrete* adjoint: it differentiates the discretised equations, so the gradient is the
exact gradient of the computed flow, checked against finite differences in the tests.
The derivation step by step, with a channel example checked by hand, is in
[How the gradient is computed](../users/how-the-gradient-is-computed.md).

## Finite volumes: one transposed solve on the Newton Jacobian

After [Newton](fv-newton.md) converges, `fv_newton_finalize!` rebuilds `J` at the final
state without the pseudo-time term and refactorises it, keeping the analysis.
`fv_steady_gradient(solver, U, θ, objective)` then:

1. solves `Jᵀ λ = ∂𝒥/∂U` with the same factors, transposed (UMFPACK on the CPU, cuDSS on
   the GPU);
2. computes `λᵀ ∂R/∂θ` by running the residual kernel with dual numbers in the
   parameter arrays: no hand-written derivative;
3. differentiates the objective (a small reduction) with dual numbers on the CPU.

With GMRES ([Linear solvers](fv-linear-solvers.md)), step 1 runs GMRES on `Jᵀ` to a
tight tolerance. ILU(0) reuses its factors transposed; the block preconditioners build a
second preconditioner from the blocks of `Jᵀ`. This works in 2D and 3D.

**Network laws.** For a viscosity law, the default `law_gradient = :contraction` takes
the adjoint's sensitivity to each face viscosity (and to each heated cell) and passes it
through the law's own pullback ([The network slot](network-slot.md)). `:duals` is a
slower reference. Parameters are described by `FVParameterMap`, `FVLawParameters`, or
`FVShapeMap` (2D immersed shapes, also by dual numbers).

## Lattice Boltzmann: the adjoint of a fixed point

The LBM solver reaches a steady state by marching in time. That state is a *fixed
point*: one time step `G` leaves it unchanged, `w = G(w)`. Its adjoint is the linear
system `(I − Mᵀ) λ = b`, where `M = ∂G/∂w` is one linearised step. Products with `Mᵀ`
are hand-written kernels; the per-node derivative blocks come from dual numbers.

Plain GMRES needs very many iterations on this system, each paying its own
orthogonalisation. The default solver `:kstep` packs `K` steps into one iteration and
runs GMRES on `I − Mᴷ` (same solution), which cuts the iteration count and spreads that
cost. `K` is odd: one mode flips sign at each step, and an even `K` would cancel it. On a
3D case on one GPU, `:kstep` was about 17 times faster than plain GMRES, with the same
gradient. Other choices: `:gmres`, `:fixed_point`.

Functions: `gnf_steady_adjoint` (2D, D2Q9 lattice, BGK collision) and
`gnf3d_adjoint_solve` (3D, D3Q19 lattice, TRT collision, walls on lattice nodes only).

## Enzyme: shape sensitivities on the CPU

`steady_shape_sensitivity` (after `using Enzyme`) differentiates a hand-kept CPU copy of
the LBM step by reverse-mode automatic differentiation: drag against a cylinder radius,
Nusselt number against a wall position, polymer drag in a viscoelastic flow. CPU and
Float64 only, for these cases.

## Which route for which gradient

| Solver | Gradient with respect to | Linear solve | Device |
|---|---|---|---|
| FV Newton | laws, forces, wall speeds, 2D shapes | `Jᵀ`: LU or GMRES | CPU, GPU |
| LBM steady | viscosity law, per-node viscosity | K-step GMRES | CPU, GPU |
| LBM, Enzyme | cylinder radius, wall position | GMRES | CPU |

## Limits

- Steady flows only: there is no adjoint of a time-dependent run.
- FV gradients in Float64. The cuDSS transposed solve needs CUDSS.jl 1.0 or later;
  older versions are refused (they returned a wrong answer without error).
- The 3D LBM adjoint supports walls on lattice nodes (voxel walls) only.

Validation: [GNF adjoint gradient](../users/benchmarks/gnf-adjoint-gradient.md) ·
[Steady shape sensitivity](../users/benchmarks/ad-shape-sensitivity.md).

```@raw html
<details><summary>How this is tested</summary>
```

`test/analytical/incns_fv_adjoint.jl` (2D, against finite differences),
`test/analytical/incns_fv3d_adjoint_test.jl` (3D),
`test/analytical/incns_fv_law_contraction_test.jl` (law contraction against duals),
`test/ad/gnf_adjoint_test.jl` (LBM steady adjoint).

```@raw html
</details>
```
