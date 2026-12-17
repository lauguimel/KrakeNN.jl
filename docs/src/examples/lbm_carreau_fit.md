# Carreau law fitted with the lattice Boltzmann solver

A shear-thinning fluid is pushed through a channel narrowed by two half-disks, at
three driving forces, and its velocity is measured everywhere with a little noise.
KrakeNN adjusts the three free parameters of a Carreau viscosity law until the
simulated flows match the measured ones. The whole fit runs on a CPU.

![Measured flow, velocity profiles and viscosity law of the lattice Boltzmann Carreau fit](../assets/figures/examples/lbm_carreau_fit.png)

Left: the speed of the measured flow at the largest force; the dashed line is where
the profiles of the middle panel are read. Middle: the velocity across the channel on
that line, for the three forces (points: the measurement, dashed: the hidden law,
dotted: the start, solid: the fit). Right: the viscosity, scaled by its value at rest,
against the shear rate. The shaded band is the range of shear rates present in the
three flows.

## The case

- Flow: steady, 2D, periodic along the channel, driven by a uniform body force, walls
  at the top and bottom with a half-disk on each. Solver: lattice Boltzmann, 32×16
  nodes, run to a steady state.
- Hidden law: a Carreau law (the viscosity falls with the shear rate between two
  plateaus), used only to make the data. Its viscosity at rest is taken as known.
- Measurement: both velocity components at every fluid node, for three forces, with
  Gaussian noise of 1 % of the largest speed of each flow. Three forces instead of
  one, because each force covers only part of the range of shear rates.
- Unknowns: the high-shear viscosity, the time constant and the power index of the
  law, three numbers.
- Start: each number 30 to 50 % away from its hidden value.
- Result: after 21 iterations the misfit per value is 0.97, at the noise level. Over
  the shear rates of the flows, the fitted viscosity is within 0.5 % of the hidden
  law. The time constant and the power index are within about 1 %; the high-shear
  viscosity is 50 % off (see below).

## How the fit works

Each iteration solves the three steady flows with the current law, compares them with
the measurement, and computes the gradient of the misfit with respect to the three
numbers with one extra linear solve per flow (the discrete adjoint of the lattice
Boltzmann step on the converged state). A quasi-Newton optimiser (BFGS) then updates
the numbers. The misfit is scaled by the noise level, so a misfit per value near one
means the fit has reached the noise. The script first checks the adjoint gradient
against finite differences in three directions. See also
[How a fit works](../users/how-a-fit-works.md) and
[Gradient of a viscosity law](viscosity_law_gradient.md).

```julia
using KrakeNN

# θ = (ln η∞*, ln k*, n): high-shear viscosity, time constant, power index,
# in reduced units; η0 = nu0 is known, a = 2 gives a Carreau law.
closure_of = θ -> CarreauYasuda(nu0, exp(θ[1]) * nu0, exp(θ[2]) * m^2 / nu0, 2.0, θ[3])

# One steady flow per force g (warm-started from the last accepted state).
r = run_gnf_periodic_steady(; is_solid = solid, closure = closure_of(θ), Fx = g,
                            tol = 1e-10, check_every = 20, fit_checks = 20, fused = true)

# Misfit on both velocity components at every fluid node, scaled by the noise σ.
obs = GNFVelocityObs(node, weight, comp, data ./ σ, 1 / σ)
J = gnf_obs_objective(obs, r.ux, r.uy)
out = gnf_steady_gradient(r.f, r.tau, θ, obs; is_solid = solid,
                          closure_of = closure_of, Fx = g,
                          solver = :gmres, tol = 1e-8, restart = 1000, maxiter = 20_000)
out.grad                                       # dJ/dθ for this force
```

The full script, with the synthetic data and the optimiser, is
`docs/showcase/lbm_carreau_fit/lbm_carreau_fit.jl`; `plot_lbm_carreau_fit.py` in the
same folder draws the figure. The case cannot be written as a `.krk` file: fits are
driven from Julia.

## What to keep in mind

- The measurement is synthetic and made with the same solver and grid as the fit. It
  shows how the method works, not how it behaves on a real experiment.
- The law is fixed only where the flows have shear rates: outside the shaded band
  the curve follows from the Carreau formula, not from the data.
- The high-shear viscosity only matters at shear rates far above those of the three
  flows, so the data barely constrain it: it comes out 50 % off while the curve over
  the band is right. A stronger force would be needed to fix it.
- The viscosity at rest is not fitted: it sets the relaxation time of the lattice
  Boltzmann solver and is taken as known.
- Only flows periodic along the channel and driven by a body force are covered, in
  2D. The same gradient exists for a small network in place of the formula
  (`LBMLawViscosity` with `gnf_steady_law_gradient`).
- The observed velocity is the lattice velocity after collision, the same quantity
  in the data and in the fit.
