# What can be learned from a flow

KrakeNN returns the gradient of a steady flow with respect to its parameters, so that
they can be fitted to measured velocities, a flow rate, a force or any other quantity
computed from the flow.

How it works: you choose which parameters are free, KrakeNN solves the steady flow,
compares it with your data, and one adjoint solve (a single extra linear solve on the
converged flow) gives the derivative of the misfit with respect to every free parameter
at once. The loop is described in [How a fit works](how-a-fit-works.md).

What you need: Julia and KrakeNN; a GPU is optional (CUDA with cuDSS for the
finite-volume solver).

## What each solver can fit

FV = the steady finite-volume solver (Newton's method). LBM = the lattice Boltzmann
solver, run to a steady state.

```@raw html
<table class="kraken-matrix">
  <thead><tr><th scope="col">Parameter</th><th scope="col">FV 2D</th><th scope="col">FV 3D</th><th scope="col">LBM 2D</th><th scope="col">LBM 3D</th></tr></thead>
  <tbody>
  <tr><th scope="row">Formula law</th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl" title="Test: law parameter gradient">○</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl" title="Test: Carreau parameter gradient">○</a></td><td><a class="yes" href="../users/benchmarks/gnf-adjoint-gradient#Example" title="Carreau–Yasuda parameter gradient">✓</a></td><td class="no" aria-label="not available"></td></tr>
  <tr><th scope="row">Network law</th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_densenet_test.jl" title="Test: network weight gradient">○</a></td><td><a class="yes" href="../examples/nn_piv_viscosity_3d" title="Network law fitted to PIV planes">✓</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm_law_test.jl" title="Test: network weight gradient">○</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm3d_law_test.jl" title="Test: network weight gradient">○</a></td></tr>
  <tr><th scope="row">Law with temperature</th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_thermal_adjoint_test.jl" title="Test: gradient through the temperature">○</a></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td></tr>
  <tr><th scope="row">Viscosity per cell</th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl" title="Test: viscosity field gradient">○</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl" title="Test: per-cell viscosity gradient">○</a></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td></tr>
  <tr><th scope="row">Wall or inlet speed</th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl" title="Test: lid and inlet amplitude">○</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl" title="Test: side velocity">○</a></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td></tr>
  <tr><th scope="row">Driving force</th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl" title="Test: residual derivative only">○</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl" title="Test: uniform source">○</a></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td></tr>
  <tr><th scope="row">Wall slip</th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_slip_derivatives.jl" title="Test: slip-length gradient">○</a></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td></tr>
  <tr><th scope="row">Body shape</th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_shape.jl" title="Test: annulus radius and position">○</a></td><td class="no" aria-label="not available"></td><td><a class="yes" href="../users/benchmarks/ad-shape-sensitivity#Julia-Example" title="Drag against cylinder radius">✓</a></td><td class="no" aria-label="not available"></td></tr>
  </tbody>
</table>
<p class="kraken-matrix-legend">✓ opens a page where it runs · ○ opens the test that checks it (no page yet) · blank: not available.</p>
```

The lattice Boltzmann formula-law gradient and shape sensitivities are stable; every
other combination is in development.

## The parameters

```@raw html
<div class="kraken-cards kraken-features">
  <a class="kraken-card text" href="../users/benchmarks/gnf-adjoint-gradient#Example">
    <div class="kraken-card-body">
      <h3>Formula law</h3>
      <p>The parameters of a Carreau–Yasuda or power law, fitted to the flow they produce.</p>
    </div>
  </a>
  <a class="kraken-card text" href="../examples/nn_piv_viscosity_3d">
    <div class="kraken-card-body">
      <h3>Network law</h3>
      <p>Every weight of a small network that gives the viscosity, from one adjoint solve.</p>
    </div>
  </a>
  <a class="kraken-card text" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_thermal_adjoint_test.jl">
    <div class="kraken-card-body">
      <h3>Law with temperature</h3>
      <p>A network viscosity of shear rate and temperature, differentiated through the energy equation, viscous heating included.</p>
    </div>
  </a>
  <a class="kraken-card text" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl">
    <div class="kraken-card-body">
      <h3>Viscosity per cell</h3>
      <p>One viscosity value in every cell of a Newtonian flow.</p>
    </div>
  </a>
  <a class="kraken-card text" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl">
    <div class="kraken-card-body">
      <h3>Wall or inlet speed</h3>
      <p>The amplitude of a fixed velocity profile on a moving wall or an inlet.</p>
    </div>
  </a>
  <a class="kraken-card text" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl">
    <div class="kraken-card-body">
      <h3>Driving force</h3>
      <p>A uniform body force, that is a mean pressure gradient, or a uniform mass source.</p>
    </div>
  </a>
  <a class="kraken-card text" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_slip_derivatives.jl">
    <div class="kraken-card-body">
      <h3>Wall slip</h3>
      <p>The parameters of a slip law on chosen walls, such as the Navier slip length.</p>
    </div>
  </a>
  <a class="kraken-card text" href="../users/benchmarks/ad-shape-sensitivity#Julia-Example">
    <div class="kraken-card-body">
      <h3>Body shape</h3>
      <p>A few parameters of an immersed body: radius and position of a circle or annulus, or a heated-wall position.</p>
    </div>
  </a>
</div>
```

Several parameters can be free at the same time: `FVProblemMap(f, n)` takes any
function `f(prob, θ)` that returns the problem at `θ`, so a law and a driving force can
share one parameter vector and one gradient.

## Call it from Julia

Each finite-volume parameter has a map, the Julia object that says how `θ` enters the
problem, passed as `fv_steady_gradient(solver, U, θ, objective; params = map)`.

- Formula law: `FVProblemMap(fv_with_gnf_parameters, n)` (FV); `gnf_steady_gradient` (LBM 2D).
- Network law: `FVLawParameters(n)` with the law in `FVLawViscosity` (FV);
  `gnf_steady_law_gradient` (LBM 2D) and `gnf3d_steady_law_gradient` (LBM 3D), with the
  law in `LBMLawViscosity`.
- Law with temperature: `FVLawParameters(n)`, with `FVStateTemperature()` as a law input.
- Viscosity per cell: `FVViscosityField()`.
- Wall or inlet speed: `FVSideVelocity(prob, side; shape)`.
- Driving force: `FVUniformSource(comp)`.
- Wall slip: `FVProblemMap(fv_with_slip_parameters, length(fv_slip_parameters(law)))`,
  with slip walls `FVSlipWalls(FVNavierSlip(b); sides = ...)`.
- Body shape: `FVShapeMap(builder, prob, n)` (FV);
  `steady_shape_sensitivity(; qoi, wrt)` (LBM 2D).

The `.krk` case file requests one kind of gradient only, the lattice Boltzmann shape
sensitivity, through its `Sensitivity { qoi = drag, wrt = radius }` block (see
[steady shape sensitivity](benchmarks/ad-shape-sensitivity.md); the block is not yet in
the `.krk` reference pages). Everything else is driven from Julia.

## Where the data comes from

The finite-volume objectives are point and line observations of the state
(`FVStateObs`, with `LineProfile`), linear functionals such as a flow rate or a
pressure drop (`FVLinearFunctional`, `fv_flow_rate`, `fv_pressure_drop`), wall forces
and torques (`FVWallForce`, `FVWallTorque`), and, in 3D, plane particle-image
velocimetry samples (`FVPIVObjective`). The lattice Boltzmann adjoints take velocity
observations (`GNFVelocityObs`) or any derivative of the objective with respect to the
lattice velocity. The data can be measurements or the output of another simulation.

## Limits

- Law inputs: shear rate, prescribed cell fields and temperature in the finite-volume
  solver; the shear rate only in the lattice Boltzmann solver. The law is a scalar
  viscosity law.
- Lattice Boltzmann laws: in 2D a periodic channel, optionally with obstacles; in 3D a
  periodic box driven by a body force, with voxel solids.
- Viscosity per cell: Newtonian problems only; with a generalised-Newtonian law the
  cell field is not used and its derivative is zero.
- Wall or inlet speed: one number, the amplitude `U` of a fixed profile `shape`; the
  profile itself is not a parameter.
- Driving force: uniform in space; no GPU test.
- Body shape (FV): a few parameters of a fixed analytic family (circle, annulus); the
  cell layout must stay the same; 2D only; tested on CPU only.
- Body shape (LBM): fixed pairs of quantity and parameter (drag against cylinder
  radius, also the polymer drag of a viscoelastic flow; Nusselt number against
  heated-wall position); CPU, Float64; Enzyme must be loaded.
- No gradient: outlet pressure; a free inlet profile; the initial condition (every
  adjoint is steady, it differentiates the converged flow, not a time history); thermal
  boundary values (wall temperatures, heat fluxes); wall slip and body shape in 3D;
  slip in the lattice Boltzmann solver.

::: details How this is tested

"Checked against finite differences" means that a test perturbs the parameter,
re-solves the flow and compares the change of the objective with the adjoint gradient.

- Formula law and network law, FV 2D and 3D: checked against parameter duals and
  finite differences ([densenet](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_densenet_test.jl),
  [law](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_law_test.jl),
  [3D](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl)); CUDA parity
  ([adjoint GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint_gpu.jl),
  [network GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/nn_law_gpu.jl)).
- Formula law and network law, LBM 2D: checked against finite differences
  ([gnf adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/ad/gnf_adjoint_test.jl),
  [network law](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm_law_test.jl)).
- Network law, LBM 3D: checked against finite differences
  ([3D law](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm3d_law_test.jl)); CUDA parity
  ([3D GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/gnf3d_adjoint_gpu.jl)).
- Law with temperature, FV 2D: against duals and full re-solve finite differences,
  viscous heating on ([thermal adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_thermal_adjoint_test.jl)).
- Viscosity per cell, FV 2D and 3D: checked against finite differences
  ([adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl),
  [3D](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl)).
- Wall or inlet speed, FV 2D and 3D: checked against finite differences for a moving
  lid and a parabolic inlet ([adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl),
  [3D](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl)); CUDA parity for the lid.
- Driving force: in 3D checked against finite differences
  ([3D](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl)); in 2D checked on the residual
  derivative only ([adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl)).
- Wall slip, FV 2D: checked against an exact flow-rate derivative and finite
  differences ([slip derivatives](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_slip_derivatives.jl));
  CUDA parity ([slip GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_slip_gpu.jl)).
- Body shape, FV 2D: checked against finite differences for the inner radius and the
  horizontal centre position of an annulus
  ([shape](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_shape.jl)).
- Body shape, LBM 2D: checked against finite differences
  ([AD sensitivity](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/ad/test_ad_sensitivity.jl)); see
  [steady shape sensitivity](benchmarks/ad-shape-sensitivity.md).

:::

Next: [How a fit works](how-a-fit-works.md) · [Networks as laws](networks-as-laws.md) ·
[Capabilities](../capabilities.md).
