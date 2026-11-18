# Validation: finite volumes

What the steady finite-volume solver is checked against: exact discrete solutions,
manufactured solutions, analytical channels and the GPU copy of each CPU path. Each
block lists the test files; open a block to see what each one checks. The gradient
checks of this solver are on the [gradients page](gradients.md).

Pass or fail per test is not generated yet; the full test suite runs in the `full` job
of the continuous-integration workflow. GPU files skip themselves on machines without
a CUDA GPU.

## Viscoelastic transport (3D)

| Case | Quantity | Reference | Page |
|---|---|---|---|
| Four constitutive models | shear and extension fixed points | closed form, RheoTool | [models](ve-constitutive-models.md) |
| Oldroyd-B channel | conformation profile, order | exact channel profile | [Poiseuille](ve3d-poiseuille-convergence.md) |

## SIMPLE solver

The pressure-correction solver is checked on a channel and a lid-driven cavity:
[SIMPLE: channel and cavity](incns-simple-validation.md). Its GPU timings are on
[SIMPLE on GPU](incns-simple-gpu.md).

## Newton solver: tests

::: details Residual, Newton and Jacobian (7 files)

| Test | What it checks |
|---|---|
| [`incns_fv_steady_residual`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_steady_residual.jl) | exact discrete solutions, manufactured-solution orders |
| [`incns_fv_steady_residual_gpu`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_steady_residual_gpu.jl) | GPU residual equals CPU, no allocation |
| [`incns_fv_newton`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_newton.jl) | quadratic convergence; cavity against Ghia |
| [`incns_fv_newton_gpu`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_newton_gpu.jl) | GPU Newton follows the CPU history |
| [`incns_fv_layout_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_layout_test.jl) | field layout and dependency rules |
| [`incns_fv_jacobian_pattern_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_jacobian_pattern_test.jl) | coloured Jacobian equals the dense one |
| [`incns_fv_convection_central`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_convection_central.jl) | optional central convection: orders, cell Péclet |

:::

::: details Viscosity laws (2 files)

| Test | What it checks |
|---|---|
| [`incns_fv_gnf`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_gnf.jl) | power-law channel; obstacle channel against LBM |
| [`incns_fv_gnf_gpu`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_gnf_gpu.jl) | GPU viscosity-law path equals CPU |

:::

::: details Energy equation (7 files)

| Test | What it checks |
|---|---|
| [`incns_fv_energy_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_energy_test.jl) | temperature carried by the flow, analytical gates |
| [`incns_fv_energy_open_bc_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_energy_open_bc_test.jl) | Graetz inlet problem, energy balance |
| [`incns_fv_thermal_coupling_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_thermal_coupling_test.jl) | temperature-dependent viscosity, order at least 1.8 |
| [`incns_fv_energy_theta_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_energy_theta_test.jl) | shifting the temperature changes nothing |
| [`incns_fv_energy_floor_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_energy_floor_test.jl) | stopping rule at round-off level |
| [`incns_fv_energy_gpu`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_energy_gpu.jl) | energy equation and its adjoint on GPU |
| [`incns_fv_e5_compare_smoke_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_e5_compare_smoke_test.jl) | FV against LBM comparison script runs |

:::

::: details 3D (3 files)

| Test | What it checks |
|---|---|
| [`incns_fv3d_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_test.jl) | 3D reduces to 2D; Jacobian; manufactured solution |
| [`incns_fv3d_krylov_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_krylov_test.jl) | iterative solver (GMRES) equals direct solver |
| [`incns_fv3d_thermal_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_thermal_test.jl) | 3D energy equation, thermal Newton |

:::

::: details Immersed walls (14 files)

| Test | What it checks |
|---|---|
| [`incns_fv_immersed`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed.jl) | wall closures exact on quadratic profiles |
| [`incns_fv_immersed_mms`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_mms.jl) | manufactured solution near a curved wall |
| [`incns_fv_aligned_c1`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_aligned_c1.jl) | grid-aligned wall reference, orders reported |
| [`incns_fv_immersed_objectives`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_objectives.jl) | force and torque on the wall |
| [`incns_fv_immersed_mass`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_mass.jl) | mass balance in a closed domain |
| [`incns_fv_immersed_m3_algebra`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_m3_algebra.jl) | exact Jacobian, full rank |
| [`incns_fv_immersed_mass_compiler`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_mass_compiler.jl) | kernels compile to concrete types |
| [`incns_fv_immersed_mass_contract`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_mass_contract.jl) | defaults, topology, viscosity-law options |
| [`incns_fv_immersed_mass_quadrature`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_mass_quadrature.jl) | wall flux quadrature and its error estimate |
| [`incns_fv_immersed_m3_convergence`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_m3_convergence.jl) | solution independent of the pressure pin |
| [`incns_fv_immersed_channel`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_channel.jl) | open channel past a circle: mass, drag |
| [`incns_fv_immersed_walls_channel`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_walls_channel.jl) | inclined channel: velocity and temperature orders |
| [`incns_fv_immersed_gpu`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_gpu.jl) | immersed walls on GPU (opt-in) |
| [`incns_fv_slip_immersed`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_slip_immersed.jl) | wall slip on an inclined immersed wall |

:::

::: details Wall slip (2 files)

| Test | What it checks |
|---|---|
| [`incns_fv_slip_channel`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_slip_channel.jl) | Navier, nonlinear and yield-stress slip channels |
| [`incns_fv_slip_gpu`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_slip_gpu.jl) | slip and central convection on GPU |

:::

::: details How this is tested

Each file is registered in `test/runtests.jl` and states its acceptance thresholds in
its header, fixed before the first measurement. Most checks are discrete: the solver
must reproduce a solution it can represent exactly, or match a dense reference
Jacobian to round-off. Order checks refine the grid and compare the observed slope
with the scheme's order. GPU files compare the GPU result with the CPU result on the
same problem; they run only when a CUDA GPU is present, and `KRAKEN_REQUIRE_GPU=1`
turns a skip into a failure.

:::
