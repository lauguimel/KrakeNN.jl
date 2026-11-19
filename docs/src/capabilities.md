# Capabilities matrix

This page says what each solver computes and which gradients it returns, with a link to
the test behind each claim. The flow parameters that can be fitted (law, driving force,
wall or inlet speed, wall slip, immersed shape), with the limits of each, are listed in
one table in [What can be learned from a flow](users/learn-from-a-flow.md).

KrakeNN has several solvers that share the same pieces: the KernelAbstractions GPU
kernels, the law interface (`law_value` / `law_pullback!`, a formula or a network
wherever a solver reads a law) and steady adjoints. §0 gives one
row per solver. §1 to §10 detail the lattice Boltzmann (LBM) core. The finite-volume
(FV) Newton solver is documented in
[Incompressible Navier–Stokes](users/incompressible-navier-stokes.md) (its SIMPLE
sibling), [Thermal coupling](users/fv-thermal.md) and
[Networks as laws](users/networks-as-laws.md). For what is shipped and what is planned,
see the [architecture overview](architecture.md).

Rows were last checked against the code in November 2026, after v0.6.0. The FV Newton
solver, its energy equation, the network laws, the ONNX reader and the 3D LBM adjoint
are not in a release yet; they are listed under *Unreleased* in the CHANGELOG.

## 0. Capability matrix

Each row is a solver; each column is something its gradient can fit.

```@raw html
<table class="kraken-matrix">
  <thead><tr><th scope="col">Solver</th><th scope="col">Network law</th><th scope="col">Formula law</th><th scope="col">Force or wall speed</th><th scope="col">Body shape</th><th scope="col">GPU</th></tr></thead>
  <tbody>
  <tr><th scope="row">FV 2D<small>finite volumes, steady</small></th><td><a class="dev" href="./examples/fv_channel_viscosity_fit" title="Network law fitted in a 2D channel">✓</a></td><td><a class="dev" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl" title="Test: law parameter gradient">✓</a></td><td><a class="dev" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl" title="Test: lid speed and body force">✓</a></td><td><a class="dev" href="./examples/hidden_obstacles" title="Hidden obstacles found from the flow">✓</a></td><td><a class="dev" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_newton_gpu.jl" title="Test: Newton solve on CUDA">✓</a></td></tr>
  <tr><th scope="row">FV 3D<small>finite volumes, steady</small></th><td><a class="dev" href="./examples/nn_piv_viscosity_3d" title="Network law fitted to PIV planes">✓</a></td><td><a class="dev" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl" title="Test: Carreau parameter gradient">✓</a></td><td><a class="dev" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl" title="Test: side velocity and source">✓</a></td><td class="no" aria-label="not available"></td><td><a class="dev" href="./examples/nn_piv_viscosity_3d" title="The PIV fit runs on GPU; no CPU–GPU comparison test yet">✓</a></td></tr>
  <tr><th scope="row">LBM 2D<small>lattice Boltzmann, time-dependent</small></th><td><a class="dev" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm_law_test.jl" title="Test: network weight gradient">✓</a></td><td><a class="stable" href="./examples/lbm_carreau_fit" title="Carreau law fitted with lattice Boltzmann">✓</a></td><td class="no" aria-label="not available"></td><td><a class="stable" href="./examples/krk_cylinder_radius_fit" title="Cylinder radius from its drag">✓</a></td><td><a class="stable" href="./users/tutorials/cartesian-cavity#Running-it" title="A lid-driven cavity run on GPU">✓</a></td></tr>
  <tr><th scope="row">LBM 3D<small>lattice Boltzmann, time-dependent</small></th><td><a class="dev" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm3d_law_test.jl" title="Test: network weight gradient">✓</a></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td><td><a class="stable" href="./users/benchmarks/gnf3d-channel-convergence#GPU-results" title="3D channel run on GPU">✓</a></td></tr>
  </tbody>
</table>
<p class="kraken-matrix-legend"><span class="tick stable">✓</span> stable · <span class="tick dev">✓</span> in development (tested, not yet in a release). A tick opens its example or test; an empty cell is not available.</p>
```

In the table below, each claim links to the test file that checks it. Tests run on CPU in CI unless stated.
The GPU column links CUDA tests that skip themselves without a GPU; CI has no GPU
runner, so these run on the cluster, not in CI. Recorded cluster runs exist for the FV
Newton solver and its network-law gradient (A100, H100) and for the LBM 2D and 3D
network-law gradients (H100), and for the FV energy GPU test (H100, 2026-11-14).

| Solver | Physics | Gradient | Network as law | GPU |
|---|---|---|---|---|
| LBM 2D (D2Q9) | Newtonian, heat, GNF, viscoelastic, axisymmetric (1) | GNF law parameters; body shape (2) | `DenseNet`, shear-rate input (3) | CUDA parity (4) |
| LBM 3D (D3Q19) | Newtonian, sphere, GNF channel (5) | law parameters (6) | `DenseNet`, shear-rate input (7) | CUDA parity (8) |
| FV Newton 2D (steady) | Newtonian, GNF, immersed curved walls (9) | viscosity, law parameters, immersed shape (10) | `DenseNet`; ONNX import (11) | CUDA with cuDSS (12) |
| FV + energy (2D, steady) | temperature as fourth unknown (13) | through the temperature (14) | inputs shear rate and temperature (15) | CUDA parity, H100 (16) |
| FV Newton 3D (steady) | Newtonian, GNF, energy, voxel solids (17) | viscosity, speeds, source, law (18) | network-law parameters (18) | CPU tests only (19) |

Notes, with the tests behind each cell:

1. Newtonian BGK / MRT / TRT, thermal DDF, generalised-Newtonian and viscoelastic
   models, axisymmetric. Tests: [cavity](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/test_cavity.jl), [thermal](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/test_thermal.jl),
   [rheology](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/test_rheology.jl), [viscoelastic](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/test_viscoelastic.jl),
   [axisymmetric](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/test_axisymmetric.jl).
2. GNF law parameters by the steady fixed-point adjoint, matrix-free
   ([gnf_adjoint_test](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/ad/gnf_adjoint_test.jl)); shape and parameter sensitivities
   (e.g. drag against cylinder radius) by Enzyme reverse mode, CPU
   ([test_ad_sensitivity](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/ad/test_ad_sensitivity.jl)).
3. `DenseNet` through `LBMLawViscosity`, shear-rate input only; weight gradient by the
   steady adjoint ([lbm_law_test](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm_law_test.jl)).
4. KernelAbstractions (CPU, CUDA); CUDA parity of the network forward run and weight
   gradient ([nn_law_lbm_gpu](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/nn_law_lbm_gpu.jl)); see also
   [GPU certification](users/benchmarks/gpu-certification.md).
5. Newtonian BGK / TRT, cut-link sphere, generalised-Newtonian channel (Julia API).
   Tests: [cavity 3D](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/test_cavity_3d.jl), [sphere](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/test_sphere_libb.jl),
   [GNF channel order](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/gnf3d_channel_order.jl).
6. Law parameters by the steady fixed-point adjoint (K-step or GMRES); halfway
   bounce-back on voxel solids, body force, periodic box
   ([gnf3d_adjoint_test](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/ad/gnf3d_adjoint_test.jl)).
7. `DenseNet` through `LBMLawViscosity`, shear-rate input only
   ([lbm3d_law_test](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm3d_law_test.jl)).
8. CUDA parity of the forward run, adjoint products and gradients
   ([gnf3d_adjoint_gpu](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/gnf3d_adjoint_gpu.jl)).
9. Incompressible Navier–Stokes, colocated, exact Jacobian; Newtonian,
   generalised-Newtonian; walls, periodic, inlet/outlet, immersed curved walls. Tests:
   [newton](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_newton.jl), [GNF](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_gnf.jl),
   [immersed](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed.jl).
10. Discrete adjoint on the Newton factors (one refactorisation, one transposed solve):
    viscosity (uniform or per cell), law parameters
    ([adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl)), immersed-wall shape parameters
    ([shape](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_shape.jl)).
11. `DenseNet` through `FVLawViscosity`, inputs shear rate and prescribed fields; weight
    gradient checked against duals and finite differences
    ([densenet](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_densenet_test.jl)); ONNX import
    ([onnx_law_test](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/platform/onnx_law_test.jl), run by the full CI job only, not by
    the quick job).
12. CUDA with cuDSS: Newton ([newton GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_newton_gpu.jl)), adjoint
    ([adjoint GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint_gpu.jl)), network law and its gradient
    ([nn_law_gpu](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/nn_law_gpu.jl)).
13. Temperature as fourth Newton unknown, convection–diffusion, viscous heating,
    temperature-dependent viscosity; walls, periodic, voxel solids. Tests:
    [energy](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_energy_test.jl),
    [coupling](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_thermal_coupling_test.jl).
14. The same adjoint through the temperature, viscous heating included
    ([thermal adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_thermal_adjoint_test.jl)).
15. Network law with inputs shear rate and temperature (`LearnedViscosity`,
    `FVStateTemperature`), weight gradient checked
    ([thermal adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_thermal_adjoint_test.jl)).
16. CUDA parity, one recorded run on H100, 80 of 80 checks
    ([energy GPU](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_energy_gpu.jl)).
17. Incompressible Navier–Stokes in 3D, Newtonian and generalised-Newtonian, optional
    energy equation (temperature as fifth unknown), voxel solids, imposed flow rate;
    checked by reduction to the 2D rows and coloured = dense Jacobian. Tests:
    [fv3d](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_test.jl),
    [energy](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_thermal_test.jl).
18. Discrete adjoint against centred finite differences: uniform and per-cell
    viscosity, side velocity, source, Carreau and network-law parameters; objectives
    plane PIV, flow rate, wall force ([adjoint](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl));
    the same gradients through GMRES + ILU(0)
    ([krylov](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_krylov_test.jl)).
19. KernelAbstractions residual kernel; the test files above run on CPU, no CUDA parity
    test file yet.

What the matrix does not say: the `.krk` case file drives the LBM cases only (and the
LBM shape sensitivities through its `Sensitivity` block); the FV solvers, the network
laws and the ONNX reader are called from Julia. The LBM-versus-FV comparisons with one
network law use one geometry, a plane channel. KrakeNN returns gradients; it does not
ship a training loop for network weights.

---

The sections below detail the LBM core. Every entry links to the theory page that
derives it, the example that exercises it, and the API or .krk reference that documents
how to call it. A ✓ means the feature runs and a test in `test/` exercises it. Rows
marked **code present, later release** exist in the codebase (and in some cases are
fully tested) but are not part of the validated surface.

Legend: ✓ = works and tested · ~ = implemented, partial validation ·
— = not applicable · ✗ = not yet

---

## 1. Core LBM

| Capability | 2D | 3D | GPU | .krk | Theory | Example | API |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| D2Q9 / D3Q19 lattice | ✓ | ✓ | ✓ | ✓ | [01](theory/01_lbm_fundamentals.md), [02](theory/02_d2q9_lattice.md), [06](theory/06_from_2d_to_3d.md) | [Poiseuille 2D](examples/01_poiseuille_2d.md), [Cavity (2D & 3D)](examples/04_cavity_2d.md) | [lattice](api/lattice.md) |
| BGK collision | ✓ | ✓ | ✓ | ✓ | [03](theory/03_bgk_collision.md) | [Cavity 2D](examples/04_cavity_2d.md) | [collision](api/collision.md) |
| MRT collision | ✓ | ✗ | ✓ | ~ EHD only (`ns_scheme = mrt`) | [12](theory/12_mrt.md) | — | [collision](api/collision.md) |
| TRT collision | ✓ | ✓ | ✓ | ~ 2D only (see below) | — | — | `fused_trt_libb_v2_step_3d!` (3D cut-link driver, Julia API) |
| Streaming (periodic/wall) | ✓ | ✓ | ✓ | ✓ | [04](theory/04_streaming.md) | [Couette](examples/02_couette_2d.md) | [streaming](api/streaming.md) |
| Macroscopic recovery (ρ, u) | ✓ | ✓ | ✓ | — | [01](theory/01_lbm_fundamentals.md) | — | [macroscopic](api/macroscopic.md) |
| Body force (Guo forcing) | ✓ | ✓ | ✓ | ✓ | [07](theory/07_body_forces.md) | [Poiseuille 2D](examples/01_poiseuille_2d.md) | [collision](api/collision.md) |
| Axisymmetric (z, r) | ✓ | — | ✓ | ✓ | [09](theory/09_axisymmetric.md) | [Hagen–Poiseuille](examples/09_hagen_poiseuille.md) | [drivers](api/drivers.md) |

**Limitations:** MRT is D2Q9 only, and a plain `.krk` file cannot select it (only the
EHD solver reads `ns_scheme = mrt`). TRT in 3D exists for the cut-link obstacle and
sphere drivers and is called from Julia, not selected from `.krk`. In 2D, `.krk` selects TRT
with `Physics collision = trt`, for Newtonian flows with no body force and wall
boundaries only. D3Q27 is not implemented.

## 2. Boundary conditions

| BC type | 2D | 3D | Spatial f(x,y,z) | Time f(t) | .krk syntax |
|---|:-:|:-:|:-:|:-:|---|
| Wall (bounce-back) | ✓ | ✓ | — | — | `Boundary north wall` |
| Velocity (Zou-He) | ✓ | ✓ | ✓ | ✓ | `Boundary west velocity(ux=4*U*y*(H-y)/H^2)` |
| Pressure/density outlet | ✓ (west, east) | ~ east and top faces only | ~ | ✓ | `Boundary east pressure(rho=1.0)` |
| Periodic | ✓ | ✓ | — | — | `Boundary x periodic` |
| Fixed temperature (Dirichlet) | ✓ | ✓ | ✗ | ✗ | `Boundary west wall(T=1.0)` (see below) |
| Adiabatic (zero-flux) | ✓ | ✓ | — | — | default when no `T=` specified |
| Outflow / Neumann / symmetry | ~ | ~ | — | — | recognized, partial |

- Theory: [05 BCs](theory/05_boundary_conditions.md), [19 spatial BCs](theory/19_spatial_bcs.md)
- .krk: [BC types](krk/bc_types.md), [Expressions](krk/expressions.md)
- Expression whitelist: arithmetic, `sin/cos/tan/exp/log/sqrt/abs/clamp`,
  variables `x, y, z, t, Lx, Ly, Lz, Nx, Ny, Nz, dx, dy, dz` + `Define`d vars.

**Limitations:** the 3D pressure outlet works on the east and top faces only and is
checked by one no-NaN smoke test. Thermal BCs are scalar only (no `T = f(x,y,t)`). In a `.krk` file the `T = ...` values on `Boundary` lines are used by `heat_conduction` cases only (one opposing pair of faces). The `natural_convection` and `rayleigh_benard` cases ignore them and use the driver values (hot = 1, cold = 0; hot west and cold east for natural convection, hot south and cold north for Rayleigh-Bénard).
Outflow/Neumann/symmetry are recognized by the parser but kernels are
minimal — use with caution.

## 3. Thermal

| Capability | 2D | 3D | Refined | GPU | .krk | Theory / Example |
|---|:-:|:-:|:-:|:-:|:-:|---|
| Passive scalar transport (DDF) | ✓ | ✓ | in development | ✓ | `Module thermal` | [08 thermal DDF](theory/08_thermal_ddf.md) |
| Boussinesq buoyancy | ✓ | ✓ | in development | ✓ | chosen by the `Simulation` name (see below) | [Rayleigh-Bénard](examples/08_rayleigh_benard.md) |
| Heat conduction (pure) | ✓ | ✓ | — | ✓ | ✓ | [Heat conduction](examples/07_heat_conduction.md) |
| Natural convection (cavity) | ✓ | ✓ | in development | ✓ | ✓ | driver `run_natural_convection_2d/3d` |
| Natural convection, generalised Newtonian (power law, Carreau-Yasuda…) | ✓ | ✗ | ✗ | ✓ (one A100, Float64) | ✓ | [GNF natural convection](users/benchmarks/gnf-natural-convection.md); driver `run_natural_convection_gnf_2d` |
| ν(T) Arrhenius (kernel) | ✓ | ✗ | ✗ | ✓ | ✗ | code: `collide_boussinesq_vt_2d!` |
| ν(T) modified Arrhenius (Rc) | ✓ | ✗ | ✗ | ✓ | ✗ | driver via `Rc` keyword |
| α(T), κ(T) variable diffusivity | ✗ | ✗ | — | — | ✗ | not implemented |
| Validation vs De Vahl Davis (Ra=1e3) | ✓ +0.05 % (N = 64, CPU) | — | in development | ✓ | — | hot-wall Nu₀ = 1.117 ref |
| Validation vs Fusegi (3D Ra=1e3) | — | ~ 5% | in development | ✓ | — | Nu = 1.085 ref |

**Limitations:**
- Boussinesq buoyancy is built into the `natural_convection` and `rayleigh_benard`
  cases, chosen by the `Simulation` name (not enabled by the BCs); Ra and Pr come from
  `Physics`/`Setup`.
- The 3D Fusegi figure (~ 5 %) was measured before v0.7, when the adiabatic
  faces bounced the thermal populations back instead of reflecting them
  specularly; it will be recomputed.
- ν(T) is wired at the **driver** level (`run_natural_convection_2d(; Rc=5)`)
  but **not yet dispatched from .krk**. Adding `Rc = 5` in `Physics {}` does
  not activate the variable-viscosity kernel. Workaround: call the Julia
  API directly.
- No custom `ν(x, y, z, t, γ̇, T)` user-defined function inlined into the LBM
  thermal kernels from `.krk` — this requires a parser extension (not implemented).
  From Julia, the steady FV solver takes any law of `(γ̇, T)` through the law slot
  (see §0 and [Networks as laws](users/networks-as-laws.md)).
- Thermal BCs are scalar only; `T = sin(π*y)*t/T_max` is not supported yet.

## 4. Grid refinement (under development)

Grid refinement (patch and conservative AMR) is under development and not
validated; it is not part of the supported feature set. No refinement
capability is listed as working here. The code and its tests remain in the
repository for development purposes. The reasons it is not validated are
given in [Limitations](theory/10_limitations.md).
The `.krk` `Refine` keyword is parsed but is under development and not
validated; see [directives](krk/directives.md).

## 5. Geometry and obstacles

| Capability | Status | .krk syntax | Notes |
|---|:-:|---|---|
| Implicit condition (circle, box, sphere) | ✓ | `Obstacle cyl { (x-cx)^2 + (y-cy)^2 <= R^2 }` | any boolean expression |
| STL import (binary + ASCII) | ✓ | `Obstacle body stl(file="geom.stl", scale=0.5)` | auto-detect format |
| 3D voxelization (Möller–Trumbore ray casting) | ✓ | — | requires watertight mesh |
| 2D voxelization (slice at z_slice) | ✓ | `stl(file=..., z_slice=0.0)` | — |
| Named primitives `circle()`, `box()`, `sphere()` | ✗ | not implemented | ergonomic sugar for common shapes |
| Multiple obstacles | ✓ | repeat `Obstacle` block | — |
| Fluid region (inverse logic) | ✓ | `Fluid inside { x < L/2 }` | — |

- Theory: — (voxelization is implementation detail, not LBM theory)
- API: [io](api/io.md) — `read_stl`, `voxelize_2d`, `voxelize_3d`

**Limitation:** no named primitives yet. Users must spell out
`(x-cx)^2 + (y-cy)^2 <= R^2`. A possible syntax, not implemented:
```
Obstacle cyl circle(center=[0.5, 0.5], radius=0.1)
Obstacle box rectangle(xmin=0.2, xmax=0.8, ymin=0.3, ymax=0.7)
Obstacle sph sphere(center=[0.5, 0.5, 0.5], radius=0.1)
```

## 6. Sanity checks (parameter validation)

Running `sanity_check(setup)` — and the check that `run_simulation` does
automatically — covers the following:

| Check | Level | What it verifies |
|---|---|---|
| Relaxation τ = 3ν + 0.5 | error/warn | τ < 0.5 unstable; τ < 0.51 marginal; τ > 10 over-diffusive |
| Compressibility | error/warn | Ma = U_ref/c_s; error above 0.1 |
| Spatial resolution | warn | N < 10 or N/Re < 1 |
| Thermal τ_α = 3α + 0.5 | error/warn | same bounds as flow τ |
| Prandtl number | warn | Pr < 0.1 or > 10 extreme for SRT thermal |
| Rheology τ_min | warn | from `nu_min` in GNF models |
| Fine-grid checks (refinement) | warn | under development, not validated |
| Two-phase density/viscosity ratio | warn | code present, not part of the validated surface |

- N/Re < 1 flags an under-resolved boundary layer.
- .krk: [Sanity checks](krk/sanity.md)
- Parameter summary is printed at run-time with 2D/3D tag.

**Limitations / planned:**
- No Ra-vs-N thermal BL resolution check (planned — ~ Ra^{1/4} minimum N).
- No CFL check for prescribed-velocity advection.
- Custom user checks not yet exposed in .krk.

## 7. KRK DSL

| Feature | Status | Reference |
|---|:-:|---|
| `.krk` extension + VSCode highlighting | ✓ | [overview](krk/overview.md) |
| Core directives (Simulation, Domain, Physics, Run, Output) | ✓ | [directives](krk/directives.md) |
| Boundary / Initial / Obstacle / Fluid / Velocity blocks | ✓ | [directives](krk/directives.md) |
| Modules: `thermal`, `axisymmetric` | ✓ | [modules](krk/modules.md) |
| Rheology block (GNF + VE parsing) | ✓ | [directives](krk/directives.md) |
| `Refine` block | in development | [directives](krk/directives.md) |
| Define user variables | ✓ | [expressions](krk/expressions.md) |
| Expressions (math + `x, y, z, t`) | ✓ | [expressions](krk/expressions.md) |
| **Greek letters** (ν/nu, ρ/rho, σ/sigma, τ/tau …) | ✓ | [aliases](krk/aliases.md) |
| ASCII aliases (`nu` → `ν`) | ✓ | [aliases](krk/aliases.md) |
| **CLI wrapper** (`kraken run sim.krk`) | ✓ | `bin/kraken` (also `kraken info sim.krk`) |
| `Backend` directive | ✓ | [directives](krk/directives.md) |
| Preset templates (cavity_2d, etc.) | ✓ | [presets](krk/presets.md) |
| Setup helpers (`Setup reynolds = 100`) | ✓ | [helpers](krk/helpers.md) |
| Sweep (parametric studies) | ✓ | [directives](krk/directives.md) |

**Limitations:**
- No `include` directive for reusable .krk fragments.
- No conditional blocks (`if Re > 100 { ... }`).
- Sweeps are Cartesian product; no Latin hypercube.

## 8. GPU support

| Backend | Status | File type | Notes |
|---|:-:|---|---|
| CPU (KernelAbstractions) | ✓ | Float32/Float64 | reference |
| CUDA (NVIDIA) | ~ | Float32/Float64 | A100 and H100 runs (see below) |
| ROCm (AMD) | ✗ | — | KA supports it, not tested |
| oneAPI (Intel) | ✗ | — | — |

- All kernels use `KernelAbstractions.@kernel` → single source, multi-backend.
- CUDA runs were made on A100 and H100 nodes of the QUT Aqua cluster; the certification
  CSV covers the A100 only. CUDA tests in the suite skip themselves without a GPU, and
  CI has no GPU runner.

**Performance reference:** the one committed CUDA throughput measurement is 3461 MLUPS
(BGK D2Q9, Float64, `N = 2048`, A100-40GB), 0.32 of that GPU's bandwidth ceiling
(`benchmarks/results/certification_a100.csv`; see
[GPU certification](users/benchmarks/gpu-certification.md)). No H100 LBM throughput
number is published.

## 9. Rheology

Beyond Oldroyd-B (the validated viscoelastic model), the models below are
**implemented in code**; their validation level differs from row to row. The "GPU"
column means the collision kernel is KernelAbstractions-based, which does not imply a
GPU test. "Thermal coupling" is the shift of the model parameters with temperature
(`thermal_shift_factor`); it is implemented for the generalised-Newtonian models only,
and only one driver calls the thermal rheology kernel (`collide_rheology_thermal_2d!`,
via `run_natural_convection_gnf_2d`, 2D natural convection, reachable from `.krk`).

| Model | 2D | 3D | GPU | Thermal coupling |
|---|:-:|:-:|:-:|:-:|
| Newtonian | ✓ | ✓ | ✓ | — (constant viscosity, see below) |
| Power-law | ✓ | ✓ (isothermal; Julia API) | ✓ | ✓ 2D natural convection, `run_natural_convection_gnf_2d` |
| Carreau-Yasuda | ✓ | ✓ (isothermal; Julia API) | ✓ | run-through test only, no reference |
| Carreau-Yasuda steady adjoint (see below) | ✓ | ~ (network-law tests only) | ✓ (one A100) | — |
| Cross | ✓ | ✓ (isothermal; Julia API) | ✓ | accepted by `run_natural_convection_gnf_2d`, not tested there |
| Bingham (Papanastasiou) | ✓ | ✗ | ✓ | accepted by `run_natural_convection_gnf_2d`, not tested there |
| Herschel–Bulkley | ✓ | ✗ | ✓ | accepted by `run_natural_convection_gnf_2d`, not tested there |
| Oldroyd-B (log-conf) | ✓ | ✓ (FVFD) | ✓ | ✗ |
| FENE-P | ✓ | ✓ (FVFD) | ✓ | ✗ |
| Saramito (EVP) | model type and `.krk` parsing only | ✗ | ✗ (no solver kernel) | ✗ |

**Notes on the table.** In the GNF thermal driver, the Newtonian case is the `n = 1`
power law. The Carreau–Yasuda steady adjoint is `gnf_steady_gradient` in 2D (tests
`test/ad/gnf_adjoint_test.jl`, `test/ad/gnf_adjoint_enzyme_test.jl`; one A100 run,
Float64, archived under `benchmarks/validation/gnf_adjoint/results/`). In 3D,
`gnf3d_steady_law_gradient` takes any law through `LBMLawViscosity`, including
`ClassicalLaw(CarreauYasuda(...))`, but its tests use a `DenseNet` law (see §0).

**3D generalised-Newtonian (Julia API only).** `run_gnf_channel_3d` (D3Q19 TRT, LI-BB
walls, Guo forcing; Power-law, Carreau-Yasuda, Cross) is isothermal, has no `.krk`
keyword yet, and is verified against an exact planar-channel solution on CPU Float64
(`test/analytical/gnf3d_channel_order.jl`, observed order 1.93 to 2.00) and on an A100
(Float64, N = 32 to 256, order 1.95 to 2.001, archived sweep, not a test). With a
constant viscosity it equals the Newtonian step (`test/analytical/gnf3d_parity.jl`); the
strain-rate estimate is in `test/analytical/gnf3d_strain_rate.jl`. Bingham and
Herschel-Bulkley have no 3D path. See
[3D GNF channel](users/benchmarks/gnf3d-channel-convergence.md).

**3D viscoelastic (since v0.5.0).** Oldroyd-B, FENE-P, Giesekus and PTT (linear and
exponential) run in 3D in log-conformation form on the FVFD path only
(`run_viscoelastic_fvfd_poiseuille_3d`, `run_viscoelastic_fvfd_extensional_3d`). Oldroyd-B
is validated against analytic solutions and RheoTool on periodic Poiseuille and, with the
velocity imposed, planar extension. The coupled planar-extension mode is not validated: two
known defects of its driver (a velocity read-back after collision, and Zou-He face
rebuilds that skip the periodic z planes) are open and recorded as broken tests.
FENE-P, Giesekus and PTT against their closed-form simple-shear fixed points
(FENE-P also against its transcendental planar-extension fixed point), and in the coupled
flows through their Oldroyd-B limit and qualitative trends — see
[Viscoelastic constitutive models](users/benchmarks/ve-constitutive-models.md). The 3D
LBM-CDE drivers (sphere, Couette, Poiseuille) accept Oldroyd-B only, in direct conformation
form, and the sphere driver is not validated against a viscoelastic reference. The 3D
viscoelastic tests run on CPU; the GPU and thermal-coupling columns above refer to 2D.

Effective viscosity dispatches at compile-time (zero-cost abstraction
via Julia's JIT). See `src/rheology/` (models, viscosity, strain_rate).

## 10. Output and diagnostics

| Output | Status | .krk syntax |
|---|:-:|---|
| VTK (+ PVD time series) | ✓ | `Output vtk every 1000 [rho, ux, uy]` |
| PNG snapshots (CairoMakie) | ✓ | `Output png every 500 [uy]` |
| GIF animations | ✓ | `Output gif every 100 [ux] fps=15` |
| Diagnostics CSV | ✓ | `Diagnostics every 100 [step, drag, lift]` |
| ParaView-ready layout | ✓ | — (VTK pvd files) |

- API: [io](api/io.md), [postprocess](api/postprocess.md)
- Helper: `open_paraview(result)` opens the latest output in ParaView.

---

## Not part of the validated surface

These features exist in the codebase (tests often pass) but are not documented
as validated:

- **Multiphase (VOF + PLIC)**: `src/kernels/vof_2d.jl`, `src/kernels/pressure_vof_2d.jl`
- **Phase-field (Allen-Cahn)**: `src/kernels/phasefield_2d.jl`
- **Shan–Chen spinodal**: `src/drivers/multiphase.jl`
- **Species transport**: `src/kernels/species_2d.jl`
- **Viscoelastic cylinder driver**: `src/drivers/viscoelastic.jl`
- **3D generalised-Newtonian rheology**: Bingham and Herschel–Bulkley have no 3D
  path; power law, Carreau-Yasuda and Cross run in 3D through `run_gnf_channel_3d`
  (Julia API, see §9; 3D viscoelastic: see §9)
- **3D MRT**: not implemented (D3Q19 BGK and TRT only)
- **Left-out test modules**: conservative-tree AMR, multiblock, SLBM and Gmsh drag
  have test files that the default suite does not run; set `KRAKEN_TEST_EXPERIMENTAL=1`
  to run them.

---

## Quick decision helper

| I want to… | I need… |
|---|---|
| lid-driven cavity 2D | BGK + wall BCs + velocity BC. [Example](examples/04_cavity_2d.md) |
| flow past a cylinder | BGK + parabolic inlet + `Obstacle` block. [Example](examples/06_cylinder_2d.md) |
| natural convection in a cavity | `Module thermal` + two `wall(T=...)` BCs. [Example](examples/08_rayleigh_benard.md) |
| refine near a wall | not available (refinement in development) |
| run on H100/A100 | `Backend cuda`, or `run_simulation(...; backend=CUDABackend())` |
| vary the viscosity with temperature | call `run_natural_convection_2d(; Rc=10)` directly (not via .krk yet) |
| use an STL geometry | `Obstacle body stl(file="geom.stl")` |
| sweep parameters | `Sweep Re = [100, 200, 400]` |
| run from the terminal | `kraken run sim.krk` (CLI wrapper, `bin/kraken`) |
