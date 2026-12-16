# Installation

This page comes before the story: it gets KrakeNN running.
Install the package, choose CPU or NVIDIA GPU execution, then run a small cavity.
KrakeNN is in development.

## Install Julia and KrakeNN

KrakeNN requires Julia 1.11 or later. Install Julia with
[juliaup](https://github.com/JuliaLang/juliaup):

:::tabs
== Linux and macOS
```bash
curl -fsSL https://install.julialang.org | sh
```
== Windows
```powershell
winget install julia -s msstore
```
:::

KrakeNN is not registered in the General registry. In Julia, create a local
package environment, a folder recording the packages used by this project:

```julia
using Pkg
Pkg.activate("krakenn-080")
Pkg.add(url="https://github.com/lauguimel/KrakeNN.jl", rev="v0.8.0")
# The cavity check below uses CPU() to name its execution device.
Pkg.add("KernelAbstractions")
```

CUDA and Gmsh are optional packages; the base installation does not load them.

!!! warning "Julia 1.12 or later on AVX-512 CPUs"
    On x86-64 CPUs with AVX-512, an instruction-set extension, Julia 1.12 or
    later with the native CPU target can silently return wrong adjoint gradients.
    Start Julia with `julia -C x86-64-v3 --project=krakenn-080` as a workaround.
    KrakeNN warns at load time when this CPU feature is present and the CPU
    target is unset or `native`.

## Linux with an NVIDIA GPU

Add CUDA to the environment created above:

```julia
using Pkg
Pkg.add("CUDA")
using CUDA, KrakeNN
@assert CUDA.functional() "An NVIDIA GPU and a working driver are required"
CUDA.versioninfo()
```

CUDA.jl supplies its CUDA toolkit. The NVIDIA driver must be installed on the
machine; installing the toolkit does not install that driver.
Use Float64, Julia's double-precision floating-point type, for production runs.

Run the [cavity check](#Check-the-installation) with the CUDA selection shown below.

## CPU only: Linux, macOS and Windows

The base installation runs without a GPU. Start Julia with threads enabled:

```bash
julia --threads=auto --project=krakenn-080
```

CPU execution is suitable for the small installation check and short unit tests.
Long simulations need an NVIDIA GPU.
macOS is documented as a CPU platform.

Run the [cavity check](#Check-the-installation) with its default CPU selection.

## Windows with an NVIDIA GPU

Install Julia through the Windows tab above, then install KrakeNN in the local
package environment. Add and check CUDA as on Linux:

```julia
using Pkg
Pkg.add("CUDA")
using CUDA, KrakeNN
@assert CUDA.functional() "An NVIDIA GPU and a working driver are required"
CUDA.versioninfo()
```

The repository's continuous integration, its automatic build and test workflow,
runs on Linux; macOS and Windows are not tested there.

Run the [cavity check](#Check-the-installation) with the CUDA selection.

## A shared GPU cluster

Use the Julia module provided by your site. On a shared filesystem, give each
job its own Julia depot, the directory holding downloaded packages and caches.
Set it before installing packages or starting Julia:

```bash
module load julia
# TMPDIR must be a temporary directory belonging to this job.
export JULIA_DEPOT_PATH="$TMPDIR/krakenn-depot"
# Set this where the system CUDA driver must be used.
export JULIA_CUDA_USE_COMPAT=false
julia --threads=auto
```

Inside that Julia session, run the installation commands above, then add CUDA
and check `CUDA.functional()` as in the Linux GPU section. Adapt resource
requests to your site's scheduler.

Run the [cavity check](#Check-the-installation) with the CUDA selection inside
the GPU allocation.

## Optional packages

An extension loads when KrakeNN and its optional package are both loaded.
Add only the packages needed by your case:

- NVIDIA execution: `Pkg.add("CUDA")`, then `using CUDA, KrakeNN`.
- Direct sparse GPU solver: `Pkg.add(["CUDA", "CUDSS"])`, then
  `using CUDA, CUDSS, KrakeNN`. cuDSS is NVIDIA-only; adjoint transposed solves
  require CUDSS.jl 1.0 or later.
- Body-fitted `.msh` or `.geo` mesh import: `Pkg.add("Gmsh")`, then
  `using Gmsh, KrakeNN`.
- Enzyme automatic differentiation for the CPU shape-sensitivity route:
  `Pkg.add("Enzyme")`, then `using Enzyme, KrakeNN`.
- ONNX network import: `Pkg.add("ProtoBuf")`, then `using ProtoBuf, KrakeNN`.
- Optimisation helpers: `Pkg.add("Optim")`, then `using Optim, KrakeNN`.
- LinearSolve integration: `Pkg.add("LinearSolve")`, then
  `using LinearSolve, KrakeNN`.
- PNG and GIF output: `Pkg.add("CairoMakie")`, then
  `using CairoMakie, KrakeNN`.

After adding an execution package, rerun the
[cavity check](#Check-the-installation) on the selected device.

## From source

For contributors, clone the release line and install its dependencies:

```bash
git clone --branch v0.8.0 https://github.com/lauguimel/KrakeNN.jl
cd KrakeNN.jl
julia --project -e 'using Pkg; Pkg.instantiate()'
```

To use the checkout from another Julia environment, run `Pkg.develop` there:

```julia
using Pkg
Pkg.develop(path="/path/to/KrakeNN.jl")
```

The documentation has its own environment. From the repository root:

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

For tests, follow [the test instructions](https://github.com/lauguimel/KrakeNN.jl/blob/v0.8.0/AGENTS.md#3-running-the-test-suite)
and [Contributing](https://github.com/lauguimel/KrakeNN.jl/blob/v0.8.0/CONTRIBUTING.md).
The default `Pkg.test()` forces array bounds checking and skips the Enzyme
tiers unless `KRAKEN_SKIP_AD` is set explicitly. Run those tiers with
`--check-bounds=auto`, one Enzyme file at a time on Linux x86-64.

Run the [cavity check](#Check-the-installation) from the activated checkout.

## Check the installation

Both tabs run the same small lid-driven cavity, with a moving top wall and
stationary walls elsewhere. They check that the velocity remains finite and
print the selected execution device. The values in the files use lattice units,
the solver's grid and time-step units. This check is short; it does not establish
that a steady flow has converged.

For GPU execution, load CUDA and check `CUDA.functional()` first. Select
`CUDABackend()` in Julia or `Backend cuda` in the `.krk` file. A requested CUDA
device that is unavailable raises an error.

:::tabs
== Julia
```julia
using KrakeNN, KernelAbstractions
backend = CPU()
# For an NVIDIA GPU, replace the previous line with:
# using CUDA
# @assert CUDA.functional()
# backend = CUDABackend()
config = LBMConfig(D2Q9(); Nx=16, Ny=16, ν=0.1, u_lid=0.1, max_steps=5)
result = run_cavity_2d(config; backend=backend)
@assert all(isfinite, result.ux) && all(isfinite, result.uy)
println("backend: ", typeof(backend))
println("max |ux|: ", maximum(abs, result.ux))
```
== .krk
Save as `cavity-check.krk`:

```krk
Simulation cavity D2Q9
Backend cpu
Domain L = 1.0 x 1.0 N = 16 x 16
Physics nu = 0.1
Boundary north velocity(ux = 0.1, uy = 0)
Boundary south wall
Boundary east wall
Boundary west wall
Run 5 steps
```

Run from the same directory in Julia:

```julia
using KrakeNN
# For Backend cuda, load CUDA before running this block.
setup = load_kraken("cavity-check.krk")
result = run_simulation(setup)
@assert all(isfinite, result.ux) && all(isfinite, result.uy)
println("backend: ", setup.backend)
println("max |ux|: ", maximum(abs, result.ux))
```
:::

Reference: [drivers](api/drivers.md), [backend selection](krk/directives.md#Backend).
Next: [Getting started](getting_started.md) explains how to describe and inspect a case.
