# Cylinder at Re = 20 (2D)

This page checks the drag on a circular cylinder in a channel at Reynolds number 20,
computed by the lattice Boltzmann solver, against a published benchmark.

**Reference**: [Schäfer & Turek](@cite schafer1996benchmark), benchmark 2D-1, `C_d ≈ 5.58` at Re = 20.

**Setup** (the case of the [Flow past a cylinder](../../examples/06_cylinder_2d.md) example):

- 2D lattice Boltzmann, D2Q9 (a 2D lattice with 9 particle velocities per node), BGK collision.
- Channel of 400 × 100 nodes, cylinder of radius 10 nodes at (80, 50), `Re = u_in D / ν = 20`.
- Velocity inlet `u_in = 0.04` (Zou–He), density outlet `ρ = 1`.
- Drag by momentum exchange, averaged over the last 2000 of 40 000 steps.

![Bar chart comparing the drag coefficient from the KrakeNN lattice Boltzmann run with the Schäfer–Turek reference value at Re = 20.](../../examples/cylinder_drag.svg)

| Quantity | Reference | KrakeNN | Checked by |
|---|---|---|---|
| `C_d` | 5.58 | not recorded | range test only |
| Lift / drag | 0 (symmetric) | — | ratio below 0.05 |
| Density | 1 | — | within 0.9–1.1 |

**Verdict**: the test only bounds `C_d` between 3 and 8 and checks that the wake is
symmetric; no recorded run on this page gives a measured `C_d` to compare with 5.58.
The main source of error is the staircase shape of the cylinder on the grid.

::: details How this is tested

**Drag coefficient.**

```math
C_d = \frac{F_\text{drag}}{\frac{1}{2}\, \rho\, u_\infty^2\, D}
```

At Re = 20 the flow is steady and symmetric: two recirculation bubbles form behind
the cylinder, and there is no vortex shedding (the von Kármán street starts around
Re ≈ 47).

**Momentum exchange.** The force on the body is summed over every link between a
fluid node and a solid node [Mei *et al.*](@cite mei2002accurate), without
integrating pressure and shear stress on a surface:

```math
\mathbf{F}_q = \left[ f_{\bar{q}}(\mathbf{x}_f, t) + f_q(\mathbf{x}_f, t^+) \right] \mathbf{c}_q
```

where `f_q` is the population before streaming, `f_q̄` the population in the opposite
direction after streaming, and `c_q` the lattice velocity. With bounce-back walls
the surface is a staircase, so there is no smooth surface to integrate over; the sum
works on the populations directly, each link contributes independently, and the
collision and streaming steps are unchanged.

**Parameters.**

| Parameter | Value |
|---|---|
| Lattice | D2Q9 |
| Domain | 400 × 100 |
| Cylinder | radius 10, centre (80, 50) |
| Inlet (west) | Zou–He velocity, `u_in = 0.04` |
| Outlet (east) | Zou–He pressure, `ρ = 1` |
| `ν` | `u_in D / Re = 0.04` |
| Steps | 40 000, drag averaged over the last 2000 |

The inlet speed (Mach number about 0.07) keeps the method in its incompressible
range. The 400-node length leaves about 16 diameters of wake downstream.

**Accuracy.** With 20 nodes across the diameter, the discrete cylinder is a rough
polygon. The former example page expected `C_d` within 2–5 % of the reference at this
resolution and within 1 % at a radius of 20 to 40 nodes; these figures are not backed
by a recorded run in the repository.

**Toward vortex shedding.** At Re = 100 or 200 the same setup sheds vortices; the drag
then oscillates, and the Strouhal number `St = f D / u_∞` follows from the frequency of
the lift.

**Tests.**

- [`test/test_cylinder.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/main/test/test_cylinder.jl):
  `run_cylinder_2d` on 300 × 80 nodes, radius 10, Re = 20, 50 000 steps; checks
  no NaN, `3 < C_d < 8`, `|F_y/F_x| < 0.05`, `0.9 < ρ < 1.1`.
- [`test/test_cylinder_libb.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/main/test/test_cylinder_libb.jl):
  the same benchmark with interpolated (curved) walls, compared with the staircase
  driver over Re = 5 to 40.

References: [Schäfer & Turek](@cite schafer1996benchmark), [Mei *et al.*](@cite mei2002accurate),
[Ladd](@cite ladd1994numerical), [Krüger *et al.*](@cite kruger2017lattice), ch. 11.
:::
