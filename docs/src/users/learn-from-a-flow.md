# What can be learned from a flow

This page lists the flow parameters for which KrakeNN returns the gradient of a steady
flow, so that they can be fitted to measured velocities, a flow rate, a force or any
other quantity computed from the flow.

How it works: you choose which parameters are free, KrakeNN solves the steady flow,
compares it with your data, and one adjoint solve (a single extra linear solve on the
converged flow) gives the derivative of the misfit with respect to every free parameter
at once. An optimiser then updates the parameters. The loop is described step by step
in [How a fit works](how-a-fit-works.md).

What you need: Julia and KrakeNN; a GPU is optional (CUDA with cuDSS for the
finite-volume solver). Almost every gradient below is requested from Julia, not from a
`.krk` case file.

The viscosity law is the parameter followed through these pages, because it is the
one a network can replace; see [Networks as laws](networks-as-laws.md). It is one row
of the table, not the only one.

## The parameter catalogue

FV = the steady finite-volume Newton solver. LBM = the lattice Boltzmann solver, run to
a steady state. "Map" is the Julia object that says how the parameter vector `θ` enters
the problem; it is passed to `fv_steady_gradient(solver, U, θ, objective; params = map)`.
"Checked against finite differences" means a test perturbs the parameter, re-solves the
flow and compares the change of the objective with the adjoint gradient.

| Parameter | Solver | Map or entry point | How it is tested | Status | Limits |
|---|---|---|---|---|---|
| Constitutive-law parameters: a formula (Carreau–Yasuda, power law) or the weights of a network | FV 2D and 3D | `FVLawParameters(n)` with a law in `FVLawViscosity`; a generalised-Newtonian formula through `FVProblemMap(fv_with_gnf_parameters, n)` | checked against parameter duals and finite differences ([densenet](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_densenet_test.jl), [law](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_law_test.jl), [3D](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl)); CUDA parity ([adjoint GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint_gpu.jl), [network GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/nn_law_gpu.jl)) | in development | scalar viscosity law; inputs: shear rate, prescribed cell fields, temperature when the energy equation is on |
| Constitutive-law parameters | LBM 2D | `gnf_steady_gradient` (formula), `gnf_steady_law_gradient` (any law in `LBMLawViscosity`) | checked against finite differences ([gnf adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/ad/gnf_adjoint_test.jl), [network law](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm_law_test.jl)) | stable (formula), in development (network) | periodic channel, optionally with obstacles; one law input, the shear rate |
| Constitutive-law parameters | LBM 3D | `gnf3d_steady_law_gradient` | checked against finite differences ([3D law](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm3d_law_test.jl)); CUDA parity ([3D GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/gnf3d_adjoint_gpu.jl)) | in development | periodic box driven by a body force, voxel solids; one law input, the shear rate |
| Viscosity in each cell (a field, one value per cell) | FV 2D and 3D | `FVViscosityField()` | checked against finite differences ([adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl), [3D](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl)) | in development | Newtonian problems; with a generalised-Newtonian law the cell field is not used and its derivative is zero |
| Wall or inlet speed | FV 2D and 3D | `FVSideVelocity(prob, side; shape)` | checked against finite differences for a moving lid and a parabolic inlet ([adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl), [3D](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl)); CUDA parity for the lid | in development | one number, the amplitude `U` of a fixed profile `shape`; the profile itself is not a parameter |
| Driving force (uniform body force, i.e. a mean pressure gradient) or a uniform mass source | FV 2D and 3D | `FVUniformSource(comp)` | 3D: checked against finite differences ([3D](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl)); 2D: checked on the residual derivative only ([adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl)) | in development | uniform in space; no GPU test |
| Wall slip (the parameters of a slip law, e.g. the Navier slip length `b`) | FV 2D | `FVProblemMap(fv_with_slip_parameters, length(fv_slip_parameters(law)))`, with slip walls `FVSlipWalls(FVNavierSlip(b); sides = ...)` | checked against an exact flow-rate derivative and finite differences ([slip derivatives](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_slip_derivatives.jl)); CUDA parity ([slip GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_slip_gpu.jl)) | in development | 2D only |
| Shape of an immersed body | FV 2D | `FVShapeMap(builder, prob, n)` | checked against finite differences for the inner radius and the horizontal centre position of an annulus ([shape](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_shape.jl)) | in development | a few parameters of a fixed analytic family (circle, annulus); the cell layout must stay the same; 2D only; tested on CPU only |
| Cylinder radius (drag, also the polymer drag of a viscoelastic flow) or heated-wall position (Nusselt number) | LBM 2D | `steady_shape_sensitivity(; qoi, wrt)`, or the `.krk` block `Sensitivity { qoi = drag, wrt = radius }` | checked against finite differences ([AD sensitivity](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/ad/test_ad_sensitivity.jl)); see [steady shape sensitivity](benchmarks/ad-shape-sensitivity.md) | stable | fixed pairs of quantity and parameter; CPU, Float64; Enzyme must be loaded |
Several parameters can be free at the same time. `FVProblemMap(f, n)` takes any
function `f(prob, θ)` that returns the problem at `θ`, so a law and a driving force,
for instance, can share one parameter vector and one gradient.

## What has no gradient

- Outlet pressure.
- A free inlet profile (only the amplitude of a fixed profile, see above).
- The initial condition: every adjoint is steady, it differentiates the converged flow,
  not a time history.
- Thermal boundary values (wall temperatures, heat fluxes).
- Wall slip and immersed shape in 3D, and slip in the lattice Boltzmann solver.

## Julia or `.krk`

The `.krk` case file can request one kind of gradient: the lattice Boltzmann shape
sensitivities of the last table row, through its `Sensitivity` block (see
[steady shape sensitivity](benchmarks/ad-shape-sensitivity.md); the block is not yet in
the `.krk` reference pages). Every other row is driven from Julia. A `.krk`
keyword for laws and networks in the finite-volume solver does not exist yet.

## Where the data comes from

The objective compares the solved flow with data. The objectives available in the
finite-volume solver are point and line observations of the state (`FVStateObs`, with
`LineProfile`), linear functionals such as a flow rate or a pressure drop
(`FVLinearFunctional`, `fv_flow_rate`, `fv_pressure_drop`), wall forces and torques
(`FVWallForce`, `FVWallTorque`), and, in 3D, plane particle-image-velocimetry samples
(`FVPIVObjective`). The lattice Boltzmann adjoints take velocity observations
(`GNFVelocityObs`) or any derivative of the objective with respect to the lattice
velocity. The data can be measurements or the output of another simulation.

Next: [How a fit works](how-a-fit-works.md) · [Networks as laws](networks-as-laws.md) ·
[Capabilities](../capabilities.md).
