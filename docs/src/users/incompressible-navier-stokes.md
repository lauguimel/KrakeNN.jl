# Finite volumes

The finite-volume (FV) solvers compute **steady** incompressible flows: the state the
flow settles into when nothing changes any more. They cut the domain into cells, write
one balance per cell, and solve all the balances together.

## When FV, when lattice Boltzmann

A steady incompressible flow is an elliptic problem: a pressure change at one point is
felt everywhere at once. An FV solver can couple the whole domain in each iteration, so
it reaches the steady state in few iterations. Lattice Boltzmann (LBM) moves information
by about one cell per time step and has to wait out the transient, which takes many more
steps. For flows that change in time (vortex shedding, start-up), the time steps are the
answer itself, and LBM is the right tool.

| Problem | Solver |
|---|---|
| Steady flow, fit a law or parameter | FV Newton |
| Steady flow, no gradient needed | FV Newton or SIMPLE |
| Time-dependent flow | [Lattice Boltzmann](../concepts_index.md) |

## Two FV solvers

- **Newton** solves all cell balances at once with their exact derivatives. It returns
  gradients, accepts a network as viscosity law (and, in development, in other
  terms) and has an energy equation. 2D and 3D.
  It is the FV solver used to learn from a flow.
- **SIMPLE** solves velocity and pressure one after the other. Cheap per iteration, no
  gradient. 2D.

## The pages, in reading order

1. [Cells and residual](../methods/fv-concepts.md): grid, unknowns, what "residual" means.
2. [Newton's method](../methods/fv-newton.md): the Jacobian, line search, pseudo-time.
3. [Linear solvers](../methods/fv-linear-solvers.md): direct factorisation, GMRES and
   preconditioners, in 2D and 3D; what was tried and why it fails.
4. [SIMPLE](../methods/fv-simple.md): the segregated solver.
5. [Energy equation](fv-thermal.md): temperature, viscous heating, thermal laws.
6. [Gradients](../methods/gradients.md): the adjoint of the Newton solver.

Validation: [SIMPLE validation](benchmarks/incns-simple-validation.md) ·
[SIMPLE on GPU, performance](benchmarks/incns-simple-gpu.md) ·
[Viscosity law from PIV (3D duct)](../examples/nn_piv_viscosity_3d.md).
