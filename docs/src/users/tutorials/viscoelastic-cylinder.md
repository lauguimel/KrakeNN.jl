# Viscoelastic cylinder

A viscoelastic fluid flows past a cylinder held in the middle of a channel; the page
shows how to set up the case and read the drag on the cylinder.

![Boundary conditions of the confined cylinder: parabolic inlet, outflow, no-slip walls, cylinder on the axis.](viscoelastic-cylinder-bc.svg)

## The case

- Fluid: Oldroyd-B, the simplest viscoelastic model: a Newtonian solvent plus a polymer
  part whose elastic stress relaxes over a time `λ`. Its viscosity does not depend on
  the shear rate; only elasticity changes the flow.
- Two numbers set the flow: the Weissenberg number `Wi = λ U / R` (how elastic the
  fluid is) and the solvent fraction `β = η_s / (η_s + η_p)`.
- Geometry: a cylinder of radius `R` on the axis of a channel of height `4R`, with
  `15R` of channel upstream and downstream.
- Boundaries: velocity inlet (west), pressure outlet (east), no-slip walls (north,
  south and the cylinder surface).
- Solver: lattice Boltzmann for the flow, coupled to a finite-volume solver for the
  polymer stress, which advects the logarithm of the conformation tensor (the tensor
  that describes how stretched the polymer is) so that it stays positive.

## Run it

:::tabs
== Julia
```julia
using KrakeNN

R, Wi, u_mean = 8, 1.0, 0.01875
result = run_viscoelastic_logfv_cylinder_coupled_2d(;
    radius = R, L_up = 15, L_down = 15,
    nu_s = 0.0885, nu_p = 0.0615,       # β = 0.59
    lambda = Wi * R / u_mean, u_mean = u_mean,
    max_steps = 20)
@show result.Cd
```
== .krk
```krk
Simulation cylinder_oldroyd_b D2Q9

Define R = 8
Define Re = 1
Define Wi = 1
Define L_up = 15
Define L_down = 15
Define bsd_fraction = 1.0
Define u_mean = 0.01875

Domain L = 240 x 32  N = 240 x 32
Physics R = R Re = Re Wi = Wi L_up = L_up L_down = L_down bsd_fraction = bsd_fraction u_mean = u_mean
Rheology oldroyd_b { nu_s = 0.0885 nu_p = 0.0615 lambda = Wi*R/u_mean }
Module viscoelastic

Obstacle cylinder wall(radius = R) { (x - L_up*R)^2 + (y - (4*R - 1)/2)^2 <= R^2 }
Boundary west velocity(ux = u_mean, uy = 0)
Boundary east pressure(rho = 1)
Boundary south wall
Boundary north wall

Run 20 steps
```
:::

The `.krk` file is `benchmarks/results/rheotool_compare/viscoelastic/cylinder_oldroyd_b.krk`;
`run_simulation("<path>")` returns the same `Cd`. Both run 20 steps at `R = 8`: a
setup check, not a converged drag. The reference comparison uses `R = 50` and 300 000
steps on a GPU.

The polymer parameters follow `ν_s = β ν`, `ν_p = (1 − β) ν` and `λ = Wi R / U`.
The grammar of the `Rheology` block is in the [`.krk` reference](../krk-reference.md).

## What comes out

The drag coefficient `C_d` on the cylinder, and the first normal-stress difference
`N1` in the wake (the difference between the stretching stress along and across the
flow). Against `Wi`, the drag first decreases, reaches a minimum near `Wi = 0.5`, then
rises. The comparison with the RheoTool solver is on the
[viscoelastic cylinder validation page](../benchmarks/viscoelastic-cylinder.md).

## Keep in mind

- The drag is checked against a reference only for `Wi ≤ 1` at `β = 0.59`. Runs stay
  finite up to `Wi = 10`, but beyond `Wi ≈ 1` the drag still changes with the grid.
- The `N1` trend follows the reference solver; its value is not checked.
- At `β ≤ 0.1` the runs finish, but no grid study exists for them.

Method → [Viscoelastic flows](../../theory/15_viscoelastic.md) · Validation → [Viscoelastic cylinder](../benchmarks/viscoelastic-cylinder.md) · API → [Viscoelastic physics](../../api/physics-viscoelastic.md)
