# Gradient of a viscosity law

A shear-thinning fluid flows through a channel narrowed by two half-disks. This example
computes how a misfit between the simulated velocity and a target velocity changes with
each parameter of the viscosity law. That gradient is the ingredient a fit needs: an
optimiser follows it to move the law towards the measurement.

## The case

- Flow: steady, 2D, periodic along the channel, driven by a body force, walls at the
  top and bottom, a half-disk on each wall. Solver: lattice Boltzmann, 32×16 nodes.
- Law: Carreau–Yasuda, with parameters θ = (ln η∞*, ln k*, n, a), where η∞* = η∞/η0
  and k* is the time constant of the law in reduced units.
- Measurement: both velocity components at every fluid node. The targets are 0.8 times
  the converged velocity, so that the gradient is not zero.
- Output: J = ½ Σ (value − target)² and its gradient dJ/dθ.

The gradient is the discrete adjoint (one extra linear solve on the converged state)
of KrakeNN's own step, not a record of the time history. It does not need Enzyme.

## Run it

:::tabs
== Julia
```julia
using KrakeNN

m = 4; Nx, Ny = 8m, 4m
nu0 = 0.17                                   # zero-shear viscosity, lattice units
solid = [(((i - 0.5) / m - 4)^2 + ((j - 0.5) / m)^2 < 1.5^2) ||
         (((i - 0.5) / m - 4)^2 + ((j - 0.5) / m - 4)^2 < 1.5^2) for i in 1:Nx, j in 1:Ny]
g = 0.3 * 5 * nu0^2 / m^3                    # body force, lattice units

closure_of = θ -> CarreauYasuda(nu0, exp(θ[1]) * nu0, exp(θ[2]) * m^2 / nu0, θ[4], θ[3])
θ0 = [log(0.02), log(5.0), 0.7, 2.0]

# 1. Converge the forward flow.
r = run_gnf_periodic_steady(; is_solid=solid, closure=closure_of(θ0), Fx=g,
                            tol=1e-10, check_every=20, fused=true)

# 2. Observe ux and uy at every fluid node.
uref = nu0 / m
nodes = findall(vec(.!solid))
M = 2 * length(nodes)
node = zeros(Int, 1, M); weight = ones(1, M); comp = zeros(Int, M); target = zeros(M)
for (k, nd) in enumerate(nodes)
    node[1, 2k-1] = nd; comp[2k-1] = 1; target[2k-1] = 0.8 * r.ux[nd] / uref
    node[1, 2k]   = nd; comp[2k]   = 2; target[2k]   = 0.8 * r.uy[nd] / uref
end
obs = GNFVelocityObs(node, weight, comp, target, 1 / uref)

# 3. Adjoint gradient of J with respect to θ.
res = gnf_steady_gradient(Array(r.f), Array(r.tau), θ0, obs;
                          is_solid=solid, closure_of=closure_of, Fx=g)
res.J, res.grad
```
== .krk
Not expressible in `.krk`: a `Sensitivity` block accepts shape parameters only, not
the parameters of a viscosity law.
:::

## A network instead of a formula

The same gradient works when the law is a small network. `LBMLawViscosity(law, theta;
eps, nu_scale, gamma_scale)` wraps any one-input law (`ClassicalLaw`, `DenseNet`) and is
passed as `closure` to `run_gnf_periodic_steady`; `nu_scale` and `gamma_scale` convert
the law's units to lattice units. `gnf_steady_law_gradient` (2D) and
`gnf3d_steady_law_gradient` (3D) return the gradient with respect to every weight.

## What comes out

`res.J` is the misfit and `res.grad` its four derivatives, one per law parameter. The
comparison of this gradient with finite differences, on CPU and on one GPU, is on
[GNF adjoint gradient](../users/benchmarks/gnf-adjoint-gradient.md).

The scripts in `benchmarks/validation/gnf_calibration/` use this gradient to fit a
Carreau law (`calibrate_carreau.jl`) and to time it (`cost_bench.jl`).

## Keep in mind

- Only flows periodic along `x` and driven by a body force are covered.
- The network takes one input, the shear rate (no temperature or other fields).
- The observed velocity is the lattice velocity after collision.

Method → [Rheology](../theory/14_rheology.md) · Validation →
[GNF adjoint gradient](../users/benchmarks/gnf-adjoint-gradient.md) · API →
[Network laws](../api/network-laws.md)
