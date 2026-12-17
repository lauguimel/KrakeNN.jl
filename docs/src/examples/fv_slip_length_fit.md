# Wall slip length fitted from a velocity profile

A fluid is pushed through a flat channel whose bottom wall lets it slip, and sixteen
noisy points of its velocity profile are measured. KrakeNN adjusts the slip length of
that wall until the simulated profile matches the points. The whole fit runs on a CPU.

![Velocity profile and misfit against slip length of the slip-length fit](../assets/figures/examples/fv_slip_fit.png)

Left: the velocity across the channel (points: the measurement with its noise level,
dashed: the hidden slip length, dotted: the start with almost no slip, solid: the
fit). The bottom wall slips, so the velocity there is not zero; the top wall does not
slip. Right: the misfit per point against the slip length, with the iterations of the
fit and the hidden value.

## The case

- Flow: steady, incompressible, between two walls, driven by a uniform body force;
  periodic along the channel; Newtonian viscosity, known. Solver: steady finite
  volumes (Newton).
- Wall slip: Navier slip on the bottom wall: the fluid slides along the wall at a
  speed proportional to the shear stress there. The slip length is that speed
  divided by the shear rate at the wall, a length: the distance below the wall at
  which the profile would reach zero if extended.
- Hidden slip length: 0.08 channel heights, used only to make the data.
- Measurement: the velocity at sixteen points across the channel, with Gaussian noise
  of 1 % of the largest velocity.
- Unknown: the slip length, one number, fitted through its logarithm so that it stays
  positive.
- Start: 0.005 channel heights, almost no slip.
- Result: after 11 iterations the fitted slip length is 0.0797 channel heights, 0.4 %
  from the hidden value, with a misfit per point of 2.0.

## How the fit works

Each iteration solves the steady flow with the current slip length, compares the
profile with the sixteen points, and computes the gradient of the misfit with respect
to the slip parameter with one extra linear solve (the discrete adjoint). A
quasi-Newton optimiser (BFGS) then updates it. The misfit is scaled by the noise
level, so a misfit per point near one means the fit has reached the noise. The script
first checks the adjoint gradient against a finite difference, and after the fit
computes the misfit over a range of slip lengths for the right panel. See also
[How a fit works](../users/how-a-fit-works.md).

The slip law is a parameter of the problem; `FVProblemMap` tells the adjoint how the
parameter enters it:

```julia
using KrakeNN

# FVNavierSlip(b): slip speed = b × wall shear stress; slip length ℓ = b ν.
p = fv_steady_problem(4, Ny; h = 1 / Ny, nu = ν, conv = false,
                      bc = (W = :periodic, E = :periodic, S = :wall, N = :wall),
                      source = (x, y) -> (G, 0.0, 0.0),
                      slip = FVSlipWalls(FVNavierSlip(ℓ_start / ν); sides = (:S,)))
solver = fv_newton_solver(p)
slip = FVProblemMap(fv_with_slip_parameters, 1)   # θ = [b]

# Misfit on u at the measured cells, scaled by the noise level σ.
obs = FVStateObs(p, LineProfile(:u, [(1, j) for j in cells]), data ./ σ; scale = 1 / σ)
fv_set_params!(solver, slip, [b])
# ... solve the flow U with fv_newton! ...
r = fv_steady_gradient(solver, U, [b], obs; params = slip)
r.grad[1]                                         # dJ/db
```

The full script, with the synthetic data and the optimiser, is
`docs/showcase/fv_slip_fit/fv_slip_fit.jl`; `plot_fv_slip_fit.py` in the same folder
draws the figure. The case cannot be written as a `.krk` file: fits are driven from
Julia.

## What to keep in mind

- The measurement is synthetic and made with the same solver and grid as the fit. It
  shows how the method works, not how it behaves on a real experiment.
- The viscosity and the driving force are taken as known. If they were free too, a
  change of viscosity and a change of slip would both change the velocity level; the
  shape of the profile near the wall is what separates them, so the points close to
  the wall matter most.
- Other slip laws (a slip speed that is any increasing function of the wall stress)
  use the same map; the law then has more than one parameter.
- Wall slip has a gradient in the 2D finite-volume solver only: not in 3D, not in the
  lattice Boltzmann solver.
