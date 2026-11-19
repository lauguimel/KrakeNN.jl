# Methods

This section is a short course on how KrakeNN computes a flow and its gradient. Each
page explains one idea, says which method the code uses where, and names the function
that does it.

KrakeNN has two flow solvers. Finite volumes (FV) solve the steady equations directly.
Lattice Boltzmann (LBM) marches in time, for flows that change in time. Both can return
a gradient. In both, the viscosity law can be a neural network; the finite-volume
solver also accepts networks in other terms ([The network slot](network-slot.md)).

```@raw html
<div class="kraken-caps">
  <a class="kraken-cap" href="../users/incompressible-navier-stokes">
    <span class="kraken-cap-title">Finite volumes, steady flows</span>
    <span class="kraken-cap-sub">Cells, a residual per cell, and Newton's method to set every residual to zero.</span>
  </a>
  <a class="kraken-cap" href="../concepts_index">
    <span class="kraken-cap-title">Lattice Boltzmann</span>
    <span class="kraken-cap-sub">Particle populations that collide and stream on a lattice, for time-dependent flows.</span>
  </a>
  <a class="kraken-cap" href="./gradients">
    <span class="kraken-cap-title">Gradients by adjoint</span>
    <span class="kraken-cap-sub">How one extra linear solve gives the gradient for every parameter at once.</span>
  </a>
  <a class="kraken-cap" href="./network-slot">
    <span class="kraken-cap-title">The network slot</span>
    <span class="kraken-cap-sub">Where a formula or a network enters the equations, and how its weights get a gradient.</span>
  </a>
</div>
```

Modules for heat, axisymmetric flows and non-Newtonian fluids in the LBM solver are
under *Physics modules* in the sidebar. The energy equation of the FV solver is on
[Thermal flows (steady FV)](../users/fv-thermal.md).
