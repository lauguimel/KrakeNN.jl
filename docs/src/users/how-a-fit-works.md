# How a fit works

A fit adjusts flow parameters (a viscosity law, a driving force, a wall speed, a body
shape) until the computed flow matches flow data. KrakeNN runs it as a loop of four
steps.

```@raw html
<div align="center">
  <img src="../assets/figures/fit-loop.svg" alt="Fit loop: flow parameters, steady flow solve, predicted data, misfit with measured data, adjoint gradient, optimiser step back to the parameters" width="100%"/>
</div>
```

What you need: Julia and KrakeNN. The sketch below runs on a laptop CPU; on CUDA, load
`CUDA` and `CUDSS` and build the solver with
`fv_newton_solver(p; to=CuArray, linsolve=CUDABackendTag())`.

## 1. Solve the flow

`fv_newton!` computes the steady flow for the current parameters `θ` with Newton's
method: `U` holds the velocities and pressure in every cell. A map says which
parameters are free (`FVLawParameters(n)` for a law; the others are in
[What can be learned from a flow](learn-from-a-flow.md)). `fv_set_params!` writes new
values into the solver and keeps its sparsity pattern and symbolic analysis, so the
loop does not redo them.

## 2. Compare with the data

An objective `J` compares the solved flow with the data.
`FVStateObs(prob, LineProfile(:u, cells), target)` observes the streamwise velocity in
a list of cells and gives `J = ½ Σ (u − target)²`. Flow rates, pressure drops, wall
forces and PIV planes are listed in
[Where the data comes from](learn-from-a-flow.md#Where-the-data-comes-from).

## 3. Get the gradient

`fv_steady_gradient(solver, U, θ, objective; params = map, ws)` returns `J` and its
gradient `grad`. It costs one linear solve with the transposed Jacobian (the matrix of
derivatives of the discrete equations, already factorised by the forward solve),
whatever the number of parameters.
Why, with a worked check: [How the gradient is computed](how-the-gradient-is-computed.md).

## 4. Update the parameters

Your optimiser uses `J` and `grad` to choose the next `θ`. The sketch uses a plain
gradient step on a periodic channel driven by a body force.
The data are made by the solver. The reference uses one set of network weights;
the fit starts from other weights.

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


KrakeNN does not ship a training loop for network weights. A quasi-Newton method such
as L-BFGS from Optim.jl takes `J` and `grad` through a callback that solves the flow and
calls `fv_steady_gradient`. For the lattice Boltzmann solver one loop is included:
`fit(problem, LBM(), data, p0, pspace; observables)` fits a viscosity (one value, or
one per grid row) to a velocity profile or a drag coefficient, by projected gradient
descent, or by L-BFGS with `method = :lbfgs` once Optim.jl is loaded.

See it run: [Viscosity law from PIV in a 3D duct](../examples/nn_piv_viscosity_3d.md).

## Limits

- Every adjoint is steady: it differentiates the converged flow, not a time history.
- One velocity profile does not, in general, determine a whole viscosity law; the data
  must cover the range of shear rates where the law is wanted.
- The gradient is that of the discrete solution on the grid used.
- The lattice Boltzmann solvers have their own entry points (`gnf_steady_gradient`,
  `gnf_steady_law_gradient`, `gnf3d_steady_law_gradient`); see
  [Networks as laws](networks-as-laws.md).

::: details How this is tested

The sketch is assembled from the calls used in
[`incns_fv_densenet_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/v0.8.0/test/analytical/incns_fv_densenet_test.jl) and
[`incns_fv_adjoint.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/v0.8.0/test/analytical/incns_fv_adjoint.jl); the loop itself is not run
by a test. Each gradient is checked against finite differences in the tests listed on
[What can be learned from a flow](learn-from-a-flow.md).

:::

Reference: [Networks as laws](networks-as-laws.md) ·
[Capabilities](../capabilities.md) ·
[GNF adjoint gradient](benchmarks/gnf-adjoint-gradient.md).
