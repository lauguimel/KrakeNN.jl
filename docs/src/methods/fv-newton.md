# Newton's method

**What it is for.** Find the steady flow `U` where every cell residual is zero,
`R(U) = 0` ([Cells and residual](fv-concepts.md)), and keep everything needed to compute
gradients afterwards.

```@raw html
<div align="center">
  <img src="../assets/figures/methods/fv-newton-loop.svg" alt="Newton loop: state U, residual R(U), Jacobian J from the same kernel on dual numbers, linear solve J dU = -R, line search, back to the state." width="100%"/>
</div>
```

## The idea

Near the current state, the residual changes almost linearly. The **Jacobian**
`J = ∂R/∂U` is the matrix of these rates of change: entry `(i, k)` says how residual `i`
moves when unknown `k` moves. Newton's method replaces the nonlinear problem by the
linear one and solves it:

```math
J(U_k)\, \Delta U = -R(U_k), \qquad U_{k+1} = U_k + \alpha\, \Delta U .
```

Close to the solution, the number of correct digits roughly doubles at each step
(*quadratic convergence*). Each step costs one linear solve on the whole domain, but few
steps are needed once the iterate is close.

## An exact Jacobian from the residual kernel

Each residual depends only on a few neighbouring cells, so `J` is *sparse*: mostly zeros.
KrakeNN builds it in three steps.

1. **Pattern.** The non-zero positions are read from the stencil once, on the CPU
   (`fv_jacobian_pattern`).
2. **Colouring.** Two columns that never touch the same row can be computed in the same
   pass. A greedy colouring groups the columns into a few such colours
   (`fv_jacobian_coloring`).
3. **Dual numbers.** A dual number carries a value and its derivatives, and arithmetic
   propagates both. The residual kernel itself is run on dual numbers, four colours per
   pass; each pass fills those columns of `J`.

The Jacobian is therefore exact (no finite-difference step), comes from the same code as
the residual, and is built on the CPU or the GPU like the residual.

## Globalisation: making Newton converge from far away

Far from the solution, the full step can make things worse. Two safeguards:

- **Line search (on by default).** Try `α = 1`; while the residual norm does not drop
  enough (Armijo test), halve `α`. Two failed searches in a row stop the solve and flag
  it as stagnated (`linesearch`, `armijo`, `alpha_min`).
- **Pseudo-transient continuation (off by default).** Adds a pseudo-time term `V/Δτ` to
  the momentum rows, which makes the first steps behave like small time steps
  [Kelley and Keyes (1998)](@cite kelley1998convergence). `Δτ` grows as the residual
  falls; once it passes `dtau_max` the term is dropped for good and the last steps are
  pure Newton. Turn it on with `dtau0`.

For strong viscous heating, `fv_thermal_continuation` (2D) raises the heating coefficient
in stages, each solve starting from the previous one.

## Stopping

The solve stops when the largest residual is below `atol` or the residual norm has
fallen by `rtol`, or after `maxit` steps. With the energy equation, each equation is
checked against its own scale ([Thermal flows](../users/fv-thermal.md)).

## Where it is in the code

| Step | Function |
|---|---|
| Build pattern, colours, Jacobian storage | `fv_newton_solver` |
| Run the Newton loop | `fv_newton!` |
| One call: problem in, fields out | `solve_incns_fv_newton` (2D) |
| Prepare the final Jacobian for an adjoint | `fv_newton_finalize!` |

The linear solve inside each step is chosen with the `linsolve` keyword of
`fv_newton_solver`: see [Linear solvers](fv-linear-solvers.md).

## Limits

- Steady flows only; there is no time-dependent FV Newton solver.
- Float64 only.
- A doubly periodic box without walls has a free uniform velocity; Newton stalls unless
  the mean flow is fixed (imposed mean velocity).

```@raw html
<details><summary>How this is tested</summary>
```

`test/analytical/incns_fv_newton.jl` (2D, CPU), `test/analytical/incns_fv_newton_gpu.jl`
(2D, GPU), `test/analytical/incns_fv3d_test.jl` (3D), and the energy tests
`test/analytical/incns_fv_energy*.jl`.

```@raw html
</details>
```
