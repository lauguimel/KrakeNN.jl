# Cylinder radius found from its drag, with a `.krk` file

A cylinder of unknown size sits in a channel, and only its drag coefficient is
measured. A `.krk` case file computes the drag for a given radius together with its
derivative with respect to the radius; a few lines of Julia call that file again with
a corrected radius (Newton's method) until the drag matches the measurement. The whole
fit runs on a CPU.

![Drag coefficient against radius with the Newton iterates, and the start, hidden and fitted cylinders](../assets/figures/examples/krk_radius_fit.png)

Left: the drag coefficient against the radius (grey points), each with a short segment
of the slope given by the adjoint (blue); the dotted line is the measured drag, the
red squares the Newton iterates, numbered from the start. Right: the channel, with the
start circle (dotted), the hidden one (dashed) and the fitted one (red).

## The case

- Flow: steady, 2D, in a channel with a parabolic inflow on the left, an outflow on
  the right and walls at the top and bottom; a cylinder a quarter of the way along.
  Reynolds number about 9, based on the diameter and the peak inflow speed. Solver:
  lattice Boltzmann, 48×16 nodes, CPU, Float64.
- The case file is `examples/sensitivity_cylinder.krk`, used as it is. Its
  `Sensitivity { qoi = drag, wrt = radius }` block makes the run return the drag
  coefficient and its derivative dCd/dR (one adjoint solve on the converged flow).
- Measurement: the drag coefficient at a radius of 4.4 nodes, computed by the same
  file; no noise.
- Unknown: the radius, one number. Start: 3.75 nodes, the value written in the file.
- Result: three Newton steps bring the radius from 3.75 to 4.40 nodes; the error on
  the radius is about two parts in a million. Before the fit, the slope from the
  adjoint and a finite-difference slope (step 0.05 nodes) agree to 0.3 %.

## How the fit works

Newton's method on one number: with the drag Cd(R) and its slope dCd/dR at the
current radius, the next radius is R − (Cd − Cd_measured) / (dCd/dR). The step is
capped at half a node. Each call of the case file is one steady flow and one adjoint
solve. `run_simulation(file; R = r)` replaces the value of `Define R` in the file, so
the file itself never changes. The script first checks dCd/dR against a central
finite difference at the start radius, and computes Cd and its slope at eleven radii
for the left panel. See also [Drag and heat-transfer sensitivity to a
shape](shape_sensitivity.md) and [How a fit works](../users/how-a-fit-works.md).

:::tabs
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
== Julia
```julia
using KrakeNN
using Enzyme                       # required: it provides the reverse passes

file = "examples/sensitivity_cylinder.krk"
Cd_measured = run_simulation(file; R = 4.4).qoi_value   # synthetic measurement

R = 3.75
for it in 1:12
    res = run_simulation(file; R = R)  # Cd and dCd/dR at this radius
    r = res.qoi_value - Cd_measured
    abs(r) <= 1e-5 * Cd_measured && break
    R += clamp(-r / res.gradient, -0.5, 0.5)
end
R                                  # fitted radius
```
:::

The `.krk` file computes the drag and its derivative; the loop that changes the radius
cannot be written in `.krk` and stays in Julia. The full script is
`docs/showcase/krk_radius_fit/krk_radius_fit.jl`; `plot_krk_radius_fit.py` in the same
folder draws the figure.

## What to keep in mind

- The measurement is synthetic and made with the same file and grid as the fit. It
  shows how the method works, not how it behaves on a real experiment.
- The wall cuts the lattice links between nodes at a distance that depends on the
  radius. The derivative is that of a smooth piece of Cd(R): when the radius changes
  which links are cut, Cd(R) can kink, and Newton's method may step over the kink.
- One number, one measurement: the drag fixes the radius here because Cd grows with R
  over the range shown. Several shape numbers need several measurements and a
  gradient-based optimiser instead of Newton's method on one equation.
- The `.krk` gradient covers fixed pairs only: drag against cylinder radius (also the
  polymer drag of a viscoelastic flow) and Nusselt number against heated-wall
  position. CPU, Float64, and Enzyme must be loaded.
