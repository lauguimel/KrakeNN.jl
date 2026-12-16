# KrakeNN

[![Build Status](https://github.com/lauguimel/KrakeNN.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/lauguimel/KrakeNN.jl/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://lauguimel.github.io/KrakeNN.jl/stable)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A GPU fluid-mechanics framework in Julia that returns the gradient of a steady
flow with respect to its parameters (the constitutive law, the driving force, the wall
or inlet speed, the wall slip, the shape of an immersed body), so that they can be
learned from the flow itself, from measurements or from any other flow data. Where a
law is unknown, a small network can stand in for it, and its weights get the same
gradient. In both solvers the network can be the viscosity law. In the 3D
finite-volume solver it can also give the second normal stress coefficient or the
relaxation term of a viscoelastic fluid (in development). A network trained elsewhere
can be read from an ONNX file.

KrakeNN has a steady finite-volume Newton solver (2D and 3D, with an optional energy
equation) and lattice Boltzmann solvers (2D and 3D), on GPU kernels written once with
KernelAbstractions (CPU, CUDA). Gradients are available for steady flows only. Wall slip and immersed shape
parameters are supported in 2D finite volumes. Lattice Boltzmann shape sensitivities
include a cylinder radius. A wall or inlet speed is the amplitude of a fixed profile.
A shape is described by a few parameters of a fixed family. There is no gradient
for the outlet pressure, the inlet profile, the initial condition or thermal
boundary values. Most gradients are requested from Julia; `.krk` requests shape
sensitivity through its `Sensitivity` block. The parameter catalogue, with the test behind each row:
[What can be learned from a flow](docs/src/users/learn-from-a-flow.md).

## Scope

Lattice Boltzmann core:

- Single-phase LBM in 2D and 3D (BGK; MRT in 2D; TRT, see the capabilities matrix for where)
- Thermal flows via double-distribution (DDF) coupling
- Spatial boundary conditions (Zou–He, bounce-back, periodic, outflow)
- `.krk` configuration DSL for parametric runs
- GPU-portable kernels via `KernelAbstractions.jl` (CPU / CUDA)
- Viscoelastic Oldroyd-B (log-conformation) — drag within 1% of stored RheoTool values on the confined cylinder at Wi ≤ 1 (see the cylinder page for the provenance of those references)
- Physical ↔ lattice unit-conversion module; STL / analytical immersed-boundary geometry

Multiphase flows and the broader non-Newtonian rheology family are present in
the source tree but remain in development and are not part of the validated
surface.

Grid refinement (patch and conservative AMR) is in development and not validated; it is not part of the supported feature set.

For a complete, up-to-date feature matrix — with status (✓/~/✗), links to
theory pages, examples, and API — see the
[**Capabilities matrix**](docs/src/capabilities.md).

## Installation

KrakeNN is not yet registered. Install from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/lauguimel/KrakeNN.jl", rev="v0.8.0")
```

Julia 1.11 or later is required. On Julia 1.12 or later with an AVX-512 CPU, start
Julia with `-C x86-64-v3` to avoid incorrect adjoint gradients with the native CPU target.

For NVIDIA GPU execution, add CUDA to the active environment and load it:

```julia
Pkg.add("CUDA")
using CUDA, KrakeNN
```

For the direct GPU solver, also add CUDSS and load it with CUDA:

```julia
Pkg.add("CUDSS")
using CUDA, CUDSS
```

For body-fitted mesh import, add and load Gmsh:

```julia
Pkg.add("Gmsh")
using Gmsh
```

## Quickstart

From a clone of the repository (`git clone https://github.com/lauguimel/KrakeNN.jl`),
run `examples/quickstart.jl` on CPU. It runs a lid-driven cavity from the
`examples/cavity.krk` configuration file, then the same kind of case built from
Julia, and stops with an error if the flow is not finite. CI runs this exact file.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/quickstart.jl
```

```julia
# KrakeNN quickstart: the README shows this file verbatim and CI runs it on CPU.
# From a clone of the repository:
#
#     julia --project=. examples/quickstart.jl
using KrakeNN

# 1. Run a lid-driven cavity described by a .krk configuration file.
#    `max_steps` overrides the file's `Run 60000 steps` so the script finishes
#    in a few seconds on a laptop CPU.
krk_file = joinpath(@__DIR__, "cavity.krk")
result = run_simulation(krk_file; max_steps = 2000)
println("krk cavity : max |ux| = ", maximum(abs, result.ux))

# 2. The same kind of case built from Julia, without the .krk file.
config = LBMConfig(D2Q9(); Nx = 32, Ny = 32, ν = 0.1, u_lid = 0.1, max_steps = 100)
cavity = run_cavity_2d(config)
println("julia cavity: max |ux| = ", maximum(abs, cavity.ux))

# Sanity checks: the script fails (non-zero exit) if the flow blew up.
@assert all(isfinite, result.ux) && all(isfinite, result.uy)
@assert all(isfinite, cavity.ux) && all(isfinite, cavity.uy)
@assert maximum(abs, cavity.ux) > 0
println("quickstart OK")
```

Expected output (about 20 s the first time, most of it compilation):

```
krk cavity : max |ux| = 0.10000000000000012
julia cavity: max |ux| = 0.1000000000000001
quickstart OK
```

To use a GPU, add a `Backend cuda` line to the `.krk` file, or
pass `backend = CUDABackend()` to `run_simulation`.

See `docs/src/getting_started.md` and the `examples/` directory for more
cases (Poiseuille, Couette, Taylor–Green, cylinder flow, Rayleigh–Bénard,
Hagen–Poiseuille, and 3D cavity).

## Features

- D2Q9 and D3Q19 lattices
- BGK and MRT collision operators
- Thermal coupling via double-distribution functions
- Declarative `.krk` DSL for reproducible parametric studies
- GPU-portable kernels: single source, runs on CPU / CUDA
- VTK output for ParaView post-processing
- Tests cover kernels, boundary conditions, and end-to-end drivers

## Documentation

Full documentation (theory, examples, API reference) is built with
Documenter.jl:

```bash
julia --project=docs docs/make.jl
```

## Citation

If you use KrakeNN in academic work, please cite:

```bibtex
@software{kraken_jl,
  author  = {Maitrejean, Guillaume and Zhao, Jiachen and Sauret, Emilie},
  title   = {KrakeNN: a GPU-portable Lattice Boltzmann framework in Julia},
  year    = {2026},
  url     = {https://github.com/lauguimel/KrakeNN.jl},
  version = {0.8.0},
}
```

## License

KrakeNN is released under the MIT License. See [LICENSE](LICENSE) for
details.
