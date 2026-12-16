# How the gradient is computed

A fit needs the gradient of the misfit with respect to every parameter
([How a fit works](how-a-fit-works.md), step 3). This page explains where that gradient
comes from, why its cost does not grow with the number of parameters, and checks it
by hand on a small channel.

What you need: Julia and KrakeNN. The worked example runs on a laptop CPU in a few
seconds. The solver mechanics (factors, kernels, GMRES options) are in
[Gradients by adjoint](../methods/gradients.md); this page does not repeat them.

## The idea

You choose parameters `θ`: a viscosity, the weights of a network, a wall speed. The
solver computes the steady flow `u` for these parameters. You compare `u` with
measurements and get one number, the misfit `J`. So `J` depends on `θ` only through
`u`, and `u` is not given by a formula: it is whatever solves the discrete equations
`R(u, θ) = 0`. The gradient must go through that solve.

```@raw html
<div align="center">
  <img src="../assets/figures/methods/gradient-passes.svg" alt="Forward pass: viscosity, Newton solve of R(u, nu) = 0, flow u, misfit J. Adjoint pass: dJ/du, one transposed linear solve for lambda on the same factors, then dJ/dnu." width="100%"/>
</div>
```

## The equations

Write ``R(u, \theta) = 0`` for the discrete steady equations (one entry per cell and
per unknown) and ``J(u, \theta)`` for the misfit. The chain rule gives

```math
\frac{dJ}{d\theta} = \frac{\partial J}{\partial \theta}
  + \frac{\partial J}{\partial u}\,\frac{du}{d\theta}.
```

The first term is direct (it is zero when `J` only compares velocities). The second
needs ``du/d\theta``. Differentiating ``R(u(\theta), \theta) = 0`` gives

```math
\frac{\partial R}{\partial u}\,\frac{du}{d\theta} = -\frac{\partial R}{\partial \theta}.
```

``\partial R/\partial u`` is the Jacobian of the solver, a large sparse matrix. This is
one linear solve per parameter: one for a viscosity, five for a Carreau law, hundreds
for a network. This route is called the tangent (or forward) sensitivity.

The adjoint changes the order of the products. Insert the line above into the chain
rule and group ``\frac{\partial J}{\partial u} \left(\frac{\partial R}{\partial u}\right)^{-1}``
into one vector ``\lambda^{\mathsf T}``. Then

```math
\left(\frac{\partial R}{\partial u}\right)^{\mathsf T} \lambda
  = \left(\frac{\partial J}{\partial u}\right)^{\mathsf T},
\qquad
\frac{dJ}{d\theta} = \frac{\partial J}{\partial \theta}
  - \lambda^{\mathsf T}\,\frac{\partial R}{\partial \theta}.
```

The right-hand side of the first equation does not involve ``\theta``. So there is one
linear solve, with the transposed Jacobian, whatever the number of parameters. Each
parameter then costs a product with ``\partial R/\partial \theta``, which is cheap.
``\lambda`` is the adjoint state: it says how much the misfit changes when the residual
of each cell is perturbed.

This gradient is exact for the discretised problem: it is the derivative of the flow
the solver actually computes, on its grid, up to the tolerance of the solves. It is
not the gradient of the continuous equations. The two agree as the grid is refined, in
the same way the flows do.

**Finite volumes.** The Newton solver already builds and factorises
``\partial R/\partial u``. After convergence, `fv_newton_finalize!` refactorises it at
the final state, and `fv_steady_gradient` solves with the same factors transposed
(UMFPACK on the CPU, cuDSS on the GPU). ``\lambda^{\mathsf T}\partial R/\partial\theta``
comes from running the residual kernel on dual numbers, so no derivative is written by
hand. Details: [Finite volumes: one transposed solve](../methods/gradients.md#Finite-volumes-one-transposed-solve-on-the-Newton-Jacobian).

**Lattice Boltzmann.** The LBM solver has no `R(u, θ) = 0` to factorise: it marches in
time until one step `G` leaves the state unchanged, `w = G(w)`. The same reasoning,
applied to ``w - G(w, \theta) = 0``, gives the adjoint system
``(I - M^{\mathsf T})\lambda = (\partial J/\partial w)^{\mathsf T}`` with
``M = \partial G/\partial w``, one linearised time step. It is solved by GMRES with
hand-written kernels for ``M^{\mathsf T}`` (in `src/ad/`), not by factorisation.
Details: [Lattice Boltzmann: the adjoint of a fixed point](../methods/gradients.md#Lattice-Boltzmann-the-adjoint-of-a-fixed-point).

## Worked example: the viscosity of a channel

A 2D channel, periodic along `x`, walls at the bottom and the top, driven by a uniform
force. The viscosity `ν` is the only parameter. The data `d` are the velocity profile
across the channel at `ν = 0.1`, plus 1 % noise. We evaluate the gradient at
`ν = 0.15` four ways and compare them with an exact value.

The exact value comes from a property of this case. The flow is fully developed and
the inertial term is off (`conv = false`), so the discrete equations are linear in the
velocity and the pressure, and `ν` multiplies the viscous term only. The discrete
solution therefore satisfies ``u(\nu) = u(1)/\nu`` exactly, so
``du/d\nu = -u/\nu`` and

```math
\frac{dJ}{d\nu} = -\frac{1}{\nu} \sum_k (u_k - d_k)\, u_k .
```

The full script is
[`docs/showcase/gradient_tutorial/gradient_tutorial.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/v0.8.0/docs/showcase/gradient_tutorial/gradient_tutorial.jl).
The steps:

:::tabs

== Julia

```julia
using KrakeNN, LinearAlgebra

# 1. The problem R(u, ν) = 0: periodic channel, uniform force, Stokes residual
channel(nu) = fv_steady_problem(4, 32; h = 1/32, nu, conv = false,
                                bc = (W = :periodic, E = :periodic, S = :wall, N = :wall),
                                source = (x, y) -> (1.0, 0.0, 0.0))
solve!(s, U) = (fv_newton!(s, U; atol = 1e-12, rtol = 0.0); U)

# 2. Data: the u profile of column 1 at ν = 0.1, with noise
ptrue = channel(0.1)
Utrue = solve!(fv_newton_solver(ptrue), zeros(fv_nunknowns(ptrue)))
profile = LineProfile(:u, [(1, j) for j in 1:32])
clean = fv_obs_values(FVStateObs(ptrue, profile, zeros(32)), Utrue)
data = clean .+ 0.01 * maximum(clean) .* randn(32)

# 3. The misfit J = ½ Σ (u_k − d_k)² and the forward solve at ν = 0.15
prob = channel(0.15)
obj = FVStateObs(prob, profile, data)
map = FVUniformViscosity(); θ = [0.15]
s = fv_newton_solver(prob)
U = solve!(s, zeros(fv_nunknowns(prob)))
u = fv_obs_values(obj, U)

# 4. Adjoint: one transposed solve
g_adj = fv_steady_gradient(s, U, θ, obj; params = map).grad[1]

# The same by hand: ∂J/∂u = u − d at the measured cells, then λ
gU = zeros(length(U)); gU[obj.index[1, :]] .= u .- data
cot, st = fv_steady_adjoint(s, U, gU; params = map, θ)   # st.λ is the adjoint state

# 5. Tangent: one solve for this one parameter
g_tan = dot(gU, fv_steady_tangent(s, U, θ, [1.0]; params = map))

# 6. Checks: central finite difference and the exact value
sfd = fv_newton_solver(prob)
Jat(ν) = (fv_set_params!(sfd, map, [ν]); fv_objective(obj, solve!(sfd, copy(U)), prob))
δ = 1e-4 * 0.15
g_fd = (Jat(0.15 + δ) - Jat(0.15 - δ)) / 2δ
exact = -sum((u .- data) .* u) / 0.15
```

== .krk

Not expressible in `.krk`: the case file has no keyword for a finite-volume problem or
for a gradient request on it.

:::

Results (the script writes them to `output/gradient_tutorial_results.txt`):

```text
# gradient_tutorial results
grid 4 x 32, nu_true = 0.1, nu = 0.15, noise = 0.01, seed = 1
J(nu)                         = 1.4752830620e+00
exact  -(1/nu) sum (u-d) u    = 3.9409587041e+01
adjoint (fv_steady_gradient)  = 3.9409587041e+01   rel. diff 1.17e-13   1.147 s
adjoint by hand (lambda)      = 3.9409587041e+01   rel. diff 1.17e-13
tangent (fv_steady_tangent)   = 3.9409587041e+01   rel. diff 1.16e-13
central difference, step 1.5e-05 = 3.9409586643e+01   rel. diff 1.01e-08
adjoint residual |J^T lambda - dJ/du|_inf = 3.24e-16
|lambda|_inf = 7.4008e+01, nonzero entries 381 of 384
```

What to look for: the adjoint, the hand-built adjoint and the tangent agree with the
exact value to round-off, because they differentiate the same discrete equations. The
finite difference agrees to about eight digits only: it carries its own truncation
and round-off error, which is why tests use it as a check and not as the method.

## What you can differentiate

Each row is a parameter with a working example. "stable" means the path is
released and covered by the full suite, or by a recorded GPU run for GPU-only
paths. Other paths are "in development".

| Parameter | Solver | Status | Example |
|---|---|---|---|
| Weights of a viscosity network | FV 2D | in development | [Viscosity law fitted in a 2D channel](../examples/fv_channel_viscosity_fit.md) |
| Weights of a viscosity network, from PIV | FV 3D | in development | [Viscosity law from PIV in a 3D duct](../examples/nn_piv_viscosity_3d.md) |
| Carreau law parameters | LBM 2D | stable | [Carreau law fitted with lattice Boltzmann](../examples/lbm_carreau_fit.md) |
| Slip length of the walls | FV 2D | in development | [Wall slip length fitted from a velocity profile](../examples/fv_slip_length_fit.md) |
| Shape of immersed obstacles | FV 2D | in development | [Hidden obstacles from the flow](../examples/hidden_obstacles.md) |
| Cylinder radius, from its drag (Enzyme, `.krk`) | LBM 2D | stable | [Cylinder radius found from its drag](../examples/krk_cylinder_radius_fit.md) |

Driving force, wall speed and per-cell viscosity are also parameter maps; they are
listed, with their tests, in [What can be learned from a flow](learn-from-a-flow.md).
Which terms a network can fill: [The network slot](../methods/network-slot.md#Which-terms-can-be-a-network).
Every claim with its test: [Capabilities](../capabilities.md). Function reference:
[Network laws](../api/network-laws.md).

## Limits

- Steady flows only: there is no adjoint of a time-dependent run.
- The gradient is exact for the discrete problem, up to the tolerance of the Newton
  solve and of the transposed solve; a loosely converged flow gives a loose gradient.
- FV gradients are computed in Float64.

```@raw html
<details><summary>How this is tested</summary>
```

The FV adjoint is compared with central finite differences for uniform viscosity,
viscosity fields, wall speeds, problem maps and network weights
(`test/analytical/incns_fv3d_adjoint_test.jl`, `test/analytical/incns_fv_densenet_test.jl`),
and the GPU gradient with the CPU one (`test/analytical/incns_fv_adjoint_gpu.jl`). The
LBM adjoint is checked against finite differences in `test/ad/gnf_adjoint_test.jl` and,
for network weights, in `test/analytical/lbm_law_test.jl`. The tutorial script itself is
not part of the test suite.

```@raw html
</details>
```
