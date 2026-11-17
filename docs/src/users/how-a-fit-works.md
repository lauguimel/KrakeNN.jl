# How a fit works

This page explains how flow parameters are fitted to flow data in KrakeNN: a viscosity
law, a driving force, a wall speed or a body shape, from measured velocities or any
other quantity computed from the flow.

How it works: four pieces, used in a loop.

```@raw html
<div align="center">
  <img src="../assets/figures/fit-loop.svg" alt="Fit loop: flow parameters, steady flow solve, predicted data, misfit with measured data, adjoint gradient, optimiser step back to the parameters" width="100%"/>
</div>
```

1. **Forward solve.** The steady flow is computed for the current parameters `θ`.
2. **Data term.** An objective `J` compares the solved flow with the data.
3. **Adjoint.** One linear solve with the transposed Jacobian (the matrix of
   derivatives of the discrete equations, already factorised by the forward solve)
   gives `dJ/dθ` for all parameters at once, whatever their number.
4. **Optimiser.** Your optimiser uses `J` and `dJ/dθ` to choose the next `θ`.

What you need: Julia and KrakeNN. The sketch below runs on a laptop CPU; on CUDA, load
`CUDA` and `CUDSS` and build the solver with
`fv_newton_solver(p; to=CuArray, linsolve=CUDABackendTag())`.

## 1. Solve the flow

The steady finite-volume solver finds the flow with Newton's method:
`fv_steady_problem` describes the case, `fv_newton_solver` builds the solver and
`fv_newton!` converges the state vector `U` (velocities and pressure in every cell).
The viscosity law enters through `FVLawViscosity`; here it is a small network, the
example followed in [Networks as laws](networks-as-laws.md).

## 2. Say what is free: the parameter map

A map tells the adjoint how `θ` enters the problem. `FVLawParameters(n)` frees the `n`
parameters of the law; the other maps (wall or inlet speed, driving force, viscosity
field, shape) are listed in [What can be learned from a flow](learn-from-a-flow.md).
To free several kinds of parameter together, write one function `f(prob, θ)` that
returns the problem at `θ` and wrap it in `FVProblemMap(f, length(θ))`.

`fv_set_params!(solver, map, θ)` writes new parameter values into the solver. It keeps
the sparsity pattern and the symbolic analysis of the linear solver, so an optimisation
loop does not redo them at every step.

## 3. Compare with the data

The objective is built from the data. `FVStateObs(prob, LineProfile(:u, cells), target)`
observes the streamwise velocity in a list of cells and gives
`J = ½ Σ (u − target)²`. Other objectives: flow rate and pressure drop
(`FVLinearFunctional`, `fv_flow_rate`, `fv_pressure_drop`), wall force and torque
(`FVWallForce`, `FVWallTorque`), and plane velocimetry samples in 3D (`FVPIVObjective`).

## 4. Get the gradient and update

`fv_steady_gradient(solver, U, θ, objective; params = map, ws)` returns a named tuple
with the objective value `J` and the gradient `grad`. It needs the converged `U` of the
current `θ`.

The sketch below puts the four pieces together on a periodic channel driven by a body
force. Synthetic data are made with one set of network weights; the fit starts from
other weights. It is assembled from the calls used in
[`incns_fv_densenet_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_densenet_test.jl)
and
[`incns_fv_adjoint.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl);
the loop itself is not run by a test.

:::tabs

== Julia

```julia
using KrakeNN, Random

net = DenseNet(1, (8, 8); activation=:tanh, output=:exp, scale=(5.0,))  # ν = exp(NN(γ̇))
Ny  = 16
make_problem(θ) = fv_steady_problem(4, Ny; h=1/Ny,
    bc=(W=:periodic, E=:periodic, S=:wall, N=:wall),
    source=(x, y) -> (1.0, 0.0, 0.0),
    viscosity=FVLawViscosity(net, θ; eps=1e-3))

# Synthetic data: the velocity profile across the channel for "true" weights
θ_true = law_init(net; rng=MersenneTwister(1))
p_true = make_problem(θ_true)
s_true = fv_newton_solver(p_true)
U_true = zeros(fv_nunknowns(p_true))
fv_newton!(s_true, U_true; atol=1e-13, rtol=0.0, maxit=30)
cells  = [(2, j) for j in 1:Ny]
data   = [U_true[fv_index(p_true.grid, i, j, 1)] for (i, j) in cells]

# Fit: start from other weights
θ   = law_init(net; rng=MersenneTwister(3))
p   = make_problem(θ)
s   = fv_newton_solver(p)
U   = zeros(fv_nunknowns(p))
map = FVLawParameters(length(θ))
ws  = fv_adjoint_workspace(s, map)
obj = FVStateObs(p, LineProfile(:u, cells), data)

for it in 1:200
    fv_set_params!(s, map, θ)                              # 2. new parameters
    fv_newton!(s, U; atol=1e-12, rtol=0.0, maxit=30)       # 1. forward solve
    g = fv_steady_gradient(s, U, θ, obj; params=map, ws)   # 3. + 4. J and dJ/dθ
    θ .-= 0.1 .* g.grad                                    # plain gradient step
end
```

== .krk

Not expressible in `.krk`: the case file has no keyword for a finite-volume law, a
network or a gradient request.

:::

The plain gradient step stands for any optimiser. KrakeNN returns `J` and `dJ/dθ`; it
does not ship a training loop for network weights. A quasi-Newton method such as
L-BFGS from Optim.jl takes the same two quantities through a callback that solves the
flow and calls `fv_steady_gradient`. For the lattice Boltzmann solver, one fitting
loop is included: `fit(problem, LBM(), data, p0, pspace; observables)` fits a
viscosity (one value, or one value per grid row) to a velocity profile or a drag
coefficient, by projected gradient descent, or by L-BFGS with `method = :lbfgs` once
Optim.jl is loaded.

A worked benchmark is planned: fitting a Carreau–Yasuda law and the driving force
together from the velocities in a curved constriction.

## Limits

- Every adjoint is steady: it differentiates the converged flow, not a time history.
- One velocity profile does not, in general, determine a whole viscosity law; the data
  must cover the range of shear rates where the law is wanted.
- The gradient is that of the discrete solution on the grid used; it is checked against
  finite differences in the tests linked from the
  [parameter catalogue](learn-from-a-flow.md).
- The lattice Boltzmann solvers have their own entry points (`gnf_steady_gradient`,
  `gnf_steady_law_gradient`, `gnf3d_steady_law_gradient`) with a different call; see
  [Networks as laws](networks-as-laws.md), section 2.

Reference: [Networks as laws](networks-as-laws.md) ·
[Capabilities](../capabilities.md) ·
[GNF adjoint gradient](benchmarks/gnf-adjoint-gradient.md).
