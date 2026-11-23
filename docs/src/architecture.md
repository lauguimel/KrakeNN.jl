# Architecture

KrakeNN is a fluid-mechanics framework written in Julia, on GPU, that returns the
gradient of a steady flow with respect to its parameters (the constitutive law, the
driving force, the wall or inlet speed, the wall slip, the shape of an immersed body),
so that they can be fitted to flow data; where a law is unknown, a network can take its
place. The parameters and their limits: [What can be learned from a flow](users/learn-from-a-flow.md).

It is built as several solvers on shared pieces, with capabilities added over releases.
The shared pieces are the
KernelAbstractions GPU kernels, the `.krk` case file, one law interface
(`law_value` / `law_pullback!`) that takes a formula or a network wherever a solver
reads a law (the viscosity in every solver; more terms in 3D finite volumes, in
development), and steady adjoints
that differentiate through the solve. The solvers are the lattice Boltzmann method
(LBM, 2D and 3D) and steady finite-volume (FV) solvers in 2D (Newton, with an energy
equation, and SIMPLE).

LBM is the most complete method and the one the `.krk` case file drives. The FV
Newton solver, its energy equation and the network laws are called from Julia. See the
[capability matrix](capabilities.md) for what each solver does, with links to the tests.

## Maturity

The framework is organised in three tiers. The `Status` column is the contract:
**Stable** means shipped and validated (the LBM rows since v0.2); **Experimental**
means the code is present but validation is partial or undocumented; **Planned** means
designed or scoped but not shipped.

### Stable — shipped and validated

| Capability | Status | Notes |
|---|---|---|
| LBM core | Stable | D2Q9 / D3Q19, BGK; D2Q9 MRT; Guo body forces; axisymmetric |
| Thermal | Stable | double-distribution / Boussinesq, 2D and 3D |
| Viscoelastic | Stable | Oldroyd-B (2D, log-conformation) |
| Boundary conditions | Stable | spatial, Zou-He, bounce-back, periodic |
| Geometry | Stable | STL + voxelization, embedded boundaries |
| Units & DSL | Stable | units system; `.krk` DSL + CLI |
| Backends | Stable | CPU, CUDA via KernelAbstractions |
| Output | Stable | VTK / PNG / GIF |
| Steady incompressible Navier–Stokes, SIMPLE | Stable | structured FV/FD, SIMPLE coupling, CPU and CUDA; see [Incompressible Navier–Stokes](users/incompressible-navier-stokes.md) |
| Shared linear-solve service | Stable | `lin_factorize` / `lin_solve!`: CHOLMOD / UMFPACK on CPU, cuDSS on CUDA through the `CUDSS` extension; transposed solves and refactorisation, used by the FV adjoint, are on `dev/platform` |

### On `dev/platform`, after v0.6.0 — tested, release pending

| Capability | Status | Notes |
|---|---|---|
| Steady FV Newton solver (2D) | Tested on CPU in CI, CUDA tests outside CI | colocated FV residual with its exact Jacobian, solved by Newton through the linear-solve service; Newtonian, generalised-Newtonian and network viscosity laws; walls, periodic, inlet/outlet, immersed curved walls |
| Steady FV Newton solver (3D) | Tested on CPU in CI | 3D residual, Jacobian and discrete adjoint, optional energy equation, plane-PIV objective, GMRES + ILU(0) branch; no CUDA parity test file yet |
| FV energy equation | Tested on CPU in CI | temperature as a fourth Newton unknown with viscous heating and temperature-dependent viscosity; see [Thermal coupling](users/fv-thermal.md) |
| Steady adjoints | Tested on CPU in CI, CUDA tests outside CI | FV: discrete adjoint on the Newton factors (`fv_steady_gradient`) for viscosity, law parameters and immersed-wall shape; LBM 2D and 3D: steady fixed-point adjoint for law parameters (`gnf_steady_law_gradient`, `gnf3d_steady_law_gradient`) |
| Network laws | Tested on CPU in CI | `DenseNet` in the law slot of the FV and LBM solvers; ONNX import (`load_onnx_law`, test outside CI); see [Networks as laws](users/networks-as-laws.md) |

### Experimental — code present, partial or undocumented validation

| Capability | Status | Notes |
|---|---|---|
| Generalised-Newtonian / other viscoelastic models | Experimental | power-law, Carreau, Cross, Bingham, Herschel–Bulkley, FENE-P, Saramito — 2D, beyond Oldroyd-B |
| Outflow / Neumann / symmetry BCs | Experimental | partial |
| Grid refinement (patch and conservative AMR) | Under development | not validated; not part of the supported feature set |
| Method-agnostic platform contract | Experimental | `solve` / `sample` / `observe` wrap the LBM and IncNS drivers from Julia; a `.krk` file cannot select the method |
| Shape sensitivities with Enzyme (LBM 2D) | Experimental | `steady_shape_sensitivity`, CPU, Float64; reachable from the `.krk` `Sensitivity` block |

### Planned — on the roadmap, NOT shipped

| Capability | Status | Notes |
|---|---|---|
| Curvilinear / multi-block grids | Planned | — |
| Multiphase | Planned | VOF / phase-field / Shan-Chen / species |
| Additional GPU backends | Planned | ROCm / oneAPI |

**Out of scope:** unstructured FEM/DG; general unstructured-mesh FV CFD; CAD mesh
authoring.

## Choosing a method

A case is today written for one solver. The `.krk` case file runs LBM cases; the FV
solvers are set up from Julia (`fv_steady_problem`, `fv_newton_solver`,
`solve_incns_simple`). The platform contract (`solve`, `sample`, `observe`) gives LBM
and IncNS results a common type from Julia, but no `.krk` keyword selects the method.
LBM suits transient flows; the steady FV Newton solver suits steady problems and gives
the discrete adjoint on its own factors.
