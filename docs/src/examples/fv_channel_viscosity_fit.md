# Viscosity law fitted in a 2D channel

A fluid of unknown viscosity is pushed through a flat channel, and sixteen noisy points
of its velocity profile are measured. A small neural network takes the place of the
viscosity law; its weights are fitted until the simulated profile matches the points.
The whole fit runs on a CPU.

![Velocity profile and viscosity law of the 2D channel fit](../assets/figures/examples/fv_channel_fit.png)

Left: the velocity across the channel (points: the measurement with its noise level,
dashed: the hidden law, dotted: the start, solid: the fitted network). Right: the
viscosity against shear rate. The shaded band is the range of
shear rates present in the flow: the law is learned there, and only there.

## The case

- Flow: steady, incompressible, between two walls, driven by a uniform body force;
  periodic along the channel. Solver: steady finite volumes (Newton).
- Hidden law: a Carreau–Yasuda law (the viscosity falls with the shear rate between
  two plateaus), used only to make the data.
- Measurement: the velocity at sixteen points across the channel, with Gaussian noise
  of 1 % of the largest velocity.
- Unknown: the weights of a network with one hidden layer that gives the viscosity as
  a function of the shear rate. Its output is an exponential, so the viscosity stays
  positive.
- Start: a Newtonian law with twice the true low-shear viscosity.
- Result: misfit TODO, law error over the band TODO, number of
  iterations TODO.

## How the fit works

Each iteration solves the steady flow with the current network, compares the profile
with the sixteen points, and computes the gradient of the misfit with respect to every
network weight with one extra linear solve (the discrete adjoint). A quasi-Newton
optimiser (BFGS) then updates the weights. The misfit is scaled by the noise level, so
a misfit per point near one means the fit has reached the noise. The
script first checks the adjoint gradient against finite differences in three directions. See also
[How a fit works](../users/how-a-fit-works.md) and
[Networks as laws](../users/networks-as-laws.md).

The network enters the solver through the same slot as a classical law:

```julia
using KrakeNN

# One input (shear rate / γref), H tanh units, exponential output.
law = DenseNet(1, (H,); activation = :tanh, output = :exp, scale = (γref,))
θ0 = law_init(law)
θ0[end] = log(ν_start)                        # output bias: a Newtonian start

p = fv_steady_problem(4, Ny; h = 1 / Ny, conv = false,
                      bc = (W = :periodic, E = :periodic, S = :wall, N = :wall),
                      source = (x, y) -> (G, 0.0, 0.0),
                      viscosity = FVLawViscosity(law, copy(θ0); eps = 1e-3))
solver = fv_newton_solver(p)

# Misfit on u at the measured cells, scaled by the noise level σ.
obs = FVStateObs(p, LineProfile(:u, [(1, j) for j in cells]), data ./ σ; scale = 1 / σ)
weights = FVLawParameters(length(θ0))
# ... solve the flow U with fv_newton! ...
r = fv_steady_gradient(solver, U, θ0, obs; params = weights,
                       ws = fv_adjoint_workspace(solver, weights))
r.J, r.grad                                   # misfit and its gradient
```

The full script, with the synthetic data and the optimiser, is
`docs/showcase/fv_channel_fit/fv_channel_fit.jl`; `plot_fv_channel_fit.py` in the same
folder draws the figure. The case cannot be written as a `.krk` file: fits are driven
from Julia.

## What to keep in mind

- The measurement is synthetic and made with the same solver and grid as the fit. It
  shows how the method works, not how it behaves on a real experiment.
- The law is constrained only over the shear rates the flow contains. Outside the
  shaded band, the network is free and its curve means nothing.
