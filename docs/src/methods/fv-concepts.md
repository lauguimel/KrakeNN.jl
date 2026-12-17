# Cells and residual

**What it is for.** The finite-volume (FV) Newton solver turns the steady Navier–Stokes
equations into one equation per cell and per unknown. This page explains that step:
the grid, the unknowns, and the *residual* that Newton's method drives to zero.

```@raw html
<div align="center">
  <img src="../assets/figures/methods/fv-cell.svg" alt="A 3 by 3 block of grid cells. The centre cell holds u, v, p at its centre; arrows on its four faces show the fluxes whose sum is the cell residual." width="100%"/>
</div>
```

## The grid and the unknowns

The domain is a uniform Cartesian grid of square (2D) or cubic (3D) cells of side `h`.
Every unknown sits at the cell centre: velocity `u, v` (and `w` in 3D) and pressure `p`.
This is a *colocated* grid (all unknowns at the same point). With the energy equation,
each cell also carries a temperature `T` ([Thermal flows](../users/fv-thermal.md)).

All unknowns of all cells are stacked in one vector `U`, cell after cell.

## The residual

Integrate each equation over a cell. What remains is a sum over the cell faces of what
crosses them. The **residual** of a cell is that sum minus the source inside the cell:
zero when the cell is in balance.

```math
R_{\text{mom}} = \sum_{\text{faces}} \big( F_f\, \mathbf{u}_f - h\, \nu_f (\nabla\mathbf{u} + \nabla\mathbf{u}^{\mathsf T})\cdot\mathbf{n} + h\, p_f\, \mathbf{n} \big) - h^2 \mathbf{s},
\qquad
R_{\text{mass}} = \sum_{\text{faces}} F_f
```

Here `F_f` is the volume flux through face `f` (2D form; in 3D, `h` becomes `h²` on
faces and `h²` becomes `h³`). A steady flow is a state `U` where every residual is zero:
`R(U) = 0`. That is a large system of nonlinear equations, solved by
[Newton's method](fv-newton.md).

## How each face term is computed

- **Convection**: the velocity carried through a face is the upstream cell value
  (first-order *upwind*, the default), or the mean of the two cells
  (`convection = :central`, second order, 2D only). Upwind adds numerical diffusion;
  central can oscillate when convection dominates diffusion over one cell.
- **Viscous stress**: the full stress with a viscosity that may vary from face to face,
  so a shear-thinning law or a network fits in the same term
  ([The network slot](network-slot.md)).
- **Face velocity**: on a colocated grid, the plain average of two cell velocities lets
  the pressure oscillate from cell to cell (a *checkerboard*). The Rhie–Chow correction
  [Rhie and Chow (1983)](@cite rhie1983numerical) adds a pressure-gradient term to the
  face velocity, which removes it. It also gives every continuity row a pressure entry,
  which matters for the [linear solvers](fv-linear-solvers.md).

## Boundaries and solids

Each side of the box is `:wall` (prescribed velocity, still or moving), `:inlet`,
`:outlet` (zero velocity gradient, zero pressure) or `:periodic`. Solid cells, given as a
mask, are no-slip walls at the cell face. In 2D, immersed boundaries place a curved wall
inside a cell. One pressure cell per closed fluid region is pinned to zero, since
pressure is otherwise defined only up to a constant. A flow can also be driven by an
imposed mean velocity; the driving force then becomes one more unknown.

## Where it is in the code

`fv_steady_problem` builds the problem (grid, boundaries, viscosity, energy).
`fv_residual!` evaluates `R(U)`. The residual is one KernelAbstractions kernel
(a GPU-portable loop), generic in the number type: the same code runs on CPU and GPU and,
fed with dual numbers, gives the Jacobian ([Newton](fv-newton.md)) and the gradient
([Gradients](gradients.md)).

## Limits

- Uniform grid spacing only; no stretched or unstructured mesh.
- 3D: no immersed boundaries and no central convection (upwind only).
- The Newton solver works in Float64.

```@raw html
<details><summary>How this is tested</summary>
```

`test/analytical/incns_fv_newton.jl` (2D residual and Newton),
`test/analytical/incns_fv_convection_central.jl` (central convection),
`test/analytical/incns_fv3d_test.jl` (3D residual), and the immersed-boundary tests
`test/analytical/incns_fv_immersed*.jl`.

```@raw html
</details>
```
