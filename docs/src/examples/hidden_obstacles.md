# Hidden obstacles from the flow

Three cylinders of unknown position and size sit in a channel; only the flow around
them is known. KrakeNN moves and resizes three trial circles until the simulated flow
matches the measured one.

![Three trial cylinders moving and resizing until the flow matches the measured one](../assets/showcases/hidden_obstacles.gif)

Each frame is one iteration of the fit. Colour: the speed of the current flow. Dotted cyan outlines: the hidden
cylinders. Dark discs with a red rim: the current trial cylinders.

## The case

- Flow: steady, incompressible, in a 2D channel 2.5 times longer than high, with a
  parabolic inflow on the left, an outflow on the right and walls top and bottom. Reynolds number 20, based on a length of about one cylinder diameter.
- Solver: steady finite volumes (Newton), with the cylinder walls cut through the
  grid cells (immersed curved walls), on GPU.
- Measurement: both velocity components in every cell, without noise.
- Unknowns: the centre (two coordinates) and the radius of each of the three
  cylinders, nine numbers in all.
- Start: three circles of the same size, each one overlapping its hidden cylinder.

## How the fit works

Each iteration solves the steady flow around the current circles and compares it with
the measurement. The gradient of the misfit with respect to the nine shape numbers
comes from one extra linear solve with the transposed Jacobian of the solver (the
discrete adjoint). It is not computed by finite differences: those would need eighteen
extra flow solves per iteration, and the script keeps them only as an optional check.
A quasi-Newton optimiser (BFGS) then moves the circles by capped steps. The radii
stay fixed for the first iterations, so the circles move first and resize after. The general
loop is described in [How a fit works](../users/how-a-fit-works.md).

The shape enters through a function that builds the problem from the nine numbers:

```julia
using KrakeNN

# θ = (x1, y1, r1, x2, y2, r2, x3, y3, r3)
function problem(θ)
    circles = ntuple(k -> (θ[3k - 2], θ[3k - 1], θ[3k]), 3)
    ib = fv_immersed_boundary(Nx, Ny; h, circles,
                              closure = :quadratic, mass = :M3, pressure = :linear)
    fv_steady_problem(Nx, Ny; h, nu, conv = true, immersed = ib, wall_flux = 0.0,
                      bc = (W = :inlet, E = :outlet, S = :wall, N = :wall),
                      boundary_velocity = (s, x, y) -> s === :W ? (inlet(y), 0.0) : (0.0, 0.0))
end

p = problem(θ)
solver = fv_newton_solver(p)
shape = FVShapeMap(problem, p, 9)            # the nine shape numbers as parameters
# ... solve the flow U with fv_newton!, then gU = derivative of the misfit in U ...
grad, _ = fv_steady_adjoint(solver, U, gU; params = shape, θ = θ,
                            ws = fv_adjoint_workspace(solver, shape; chunk = 3))
```

The gradient holds while the circles cut the same grid cells; when that set changes,
the script builds a new solver.

The full script is
`docs/showcase/hidden_obstacles/hidden_obstacles.jl`; `render_hidden_obstacles.jl` in
the same folder draws the frames. The case cannot be written as a `.krk` file: fits
are driven from Julia.

## What to keep in mind

- The measurement is synthetic and made with the same solver as the fit, with every
  cell measured and no noise. It shows how the method works, not how it behaves on a
  real experiment.
- The gradient only sees nearby changes. A circle that does not overlap its hidden
  cylinder at the start does not travel towards it: it shrinks instead, because
  shrinking reduces the misfit locally. A start one diameter away from the target
  stalled this way.
