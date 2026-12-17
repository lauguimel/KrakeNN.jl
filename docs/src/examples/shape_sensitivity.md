# Drag and heat-transfer sensitivity to a shape

How much does the drag on a cylinder change when its radius grows a little? How much
does the heat carried across a cavity change when one wall moves? This example computes
these derivatives of a steady flow with respect to a shape parameter, from Julia or from
a `.krk` file.

## The case

- Drag: a cylinder in a 2D channel with a parabolic inlet and a pressure outlet,
  48×16 nodes. The derivative is dCd/dR, the drag coefficient with respect to the radius.
- Heat transfer: a 2D square cavity heated on one side and cooled on the other. The
  derivative is dNu/dL, the mean Nusselt number of the hot wall (heat flux scaled by
  pure conduction) with respect to the position of the cold wall.
- Solver: lattice Boltzmann, on CPU in Float64. The steady state is converged first,
  then one adjoint solve (an extra linear solve on the converged state) gives the
  derivative. Memory does not grow with the number of time steps.
- The radius enters through the distance from each boundary node to the wall, so the
  derivative is smooth as long as the set of nodes cut by the wall does not change.

## Run it

:::tabs
== Julia
```julia
using KrakeNN
using Enzyme          # required: it provides the reverse passes

result = steady_shape_sensitivity(;
    Nx=48, Ny=16, cx=12, cy=8, radius=3.75,
    u_in=0.05, ν=0.05,
    qoi=:drag, wrt=:radius,
    tol=1e-9, max_steps=60_000, gmres_tol=1e-9, adjoint_tol=1e-8,
    fd_check=true, fd_h=0.05,
)

result.gradient        # dCd/dR
result.qoi_value       # Cd at the converged state
result.terms           # the geometry and state-response pieces of the gradient
result.fd_check.relerr # finite-difference check, only when fd_check=true
```
== .krk
```krk
Simulation sensitivity_cylinder D2Q9
Domain L = 48 x 16  N = 48 x 16

Define U = 0.05
Define H = 16
Define cx = 12
Define cy = 8
Define R = 3.75
Define tol = 1e-9
Define gmres_tol = 1e-9
Define adjoint_tol = 1e-8

Physics nu = 0.05

Obstacle cylinder wall(radius = R) { (x - cx)^2 + (y - cy)^2 <= R^2 }

Boundary west  velocity(ux = 4*U*y*(H - y)/H^2, uy = 0)
Boundary east  pressure(rho = 1.0)
Boundary south wall
Boundary north wall

Run 60000 steps

Sensitivity { qoi = drag, wrt = radius }
```
Run it with `using KrakeNN, Enzyme; run_simulation("examples/sensitivity_cylinder.krk")`.
:::

The heat-transfer case uses the same function with `qoi=:nusselt, wrt=:wall_position`,
or the file `examples/sensitivity_cavity_nusselt.krk` (it needs `Module thermal`). A
viscoelastic variant gives the polymer drag of an Oldroyd-B cylinder,
`qoi=:polymer_drag`: see [Shape sensitivity, viscoelastic](../users/benchmarks/ad-shape-sensitivity-viscoelastic.md).

## What comes out

`result.gradient` is the derivative and `result.qoi_value` the drag coefficient (or
Nusselt number) at the converged state. With `fd_check=true` the function also
compares the derivative with central finite differences of the converged flow. The
agreement measured by the tests is on
[Shape sensitivity](../users/benchmarks/ad-shape-sensitivity.md).

## Keep in mind

- Three pairs only: `:drag` and `:polymer_drag` with `:radius`, `:nusselt` with
  `:wall_position`. Any other pair raises an error.
- CPU Float64 only; `using Enzyme` must come before the call. Forward simulations on
  GPU use the production solver, not this path.
- Avoid radius values where a boundary node enters or leaves the cylinder when you
  compare with finite differences.

Method → [Boundary conditions](../theory/05_boundary_conditions.md) · Validation →
[Shape sensitivity](../users/benchmarks/ad-shape-sensitivity.md) · API →
[`.krk` reference](../users/krk-reference.md)
