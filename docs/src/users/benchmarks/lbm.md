# Validation: lattice Boltzmann

What the lattice Boltzmann solver is checked against: flows with an exact answer,
published benchmarks and other solvers (OpenFOAM, RheoTool). One row per case; the page
behind each link gives the setup, the result and how it is tested.

## Flows with an exact answer

| Case | Quantity | Reference | Page |
|---|---|---|---|
| Poiseuille, Taylor–Green, conduction, cavity | order of convergence | analytical, de Vahl Davis | [accuracy](../../benchmarks/accuracy.md) |
| Couette channel | velocity profile | linear profile | [Couette](../../examples/02_couette_2d.md) |
| Taylor–Green vortex | energy decay rate | exponential decay | [Taylor–Green](../../examples/03_taylor_green_2d.md) |
| Heat conduction | temperature profile | linear profile | [conduction](../../examples/07_heat_conduction.md) |
| Pipe flow, axisymmetric | velocity profile | parabolic profile | [Hagen–Poiseuille](../../examples/09_hagen_poiseuille.md) |

## Benchmarks

| Case | Quantity | Reference | Page |
|---|---|---|---|
| Lid-driven cavity | centreline velocities | Ghia et al.; OpenFOAM | [cavity](cartesian-cavity.md) |
| Cylinder, Re = 20 | drag coefficient | Schäfer & Turek | [cylinder](cylinder-2d.md) |
| Sphere from STL, 3D | drag coefficient | Clift et al. | [sphere](sphere-drag-3d.md) |
| Heated cavity | Nusselt number | de Vahl Davis; OpenFOAM | [natural convection](thermal-natural-convection.md) |
| Electroconvection | onset threshold | Luo et al. | [electroconvection](electroconvection.md) |

## Non-Newtonian and viscoelastic fluids

| Case | Quantity | Reference | Page |
|---|---|---|---|
| Power-law heated cavity | Nusselt number | Turan et al. | [power-law convection](gnf-natural-convection.md) |
| Generalised-Newtonian channel, 3D | order of convergence | exact channel solution | [3D channel](gnf3d-channel-convergence.md) |
| Oldroyd-B cylinder | drag coefficient | RheoTool | [viscoelastic cylinder](viscoelastic-cylinder.md) |

The examples that set up these flows are in [Classical flows](../../examples/01_poiseuille_2d.md).
Grid refinement (patches and adaptive refinement) is in development and has no
validation row; see [Limitations](../../theory/10_limitations.md).

::: details How this is tested

Each page states its reference, the grids, the quantity compared and the threshold the
test applies, and links the test files. Most cases run on CPU in the test suite; the
GPU and 3D cases record a cluster run on the page. Pass or fail per test is not
generated yet; the full suite runs in the `full` job of the continuous-integration
workflow.

:::
