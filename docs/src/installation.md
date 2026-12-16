# Installation

## Prerequisites

### Julia

Install Julia via [juliaup](https://github.com/JuliaLang/juliaup) (recommended):

```bash
# macOS / Linux
curl -fsSL https://install.julialang.org | sh

# Windows
winget install julia -s msstore
```

KrakeNN requires **Julia 1.11** or later.

## Installing KrakeNN

KrakeNN is not yet registered in the General registry. Install it directly
from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/lauguimel/KrakeNN.jl", rev="v0.8.0")
```

Or from the Pkg REPL (press `]`):

```
pkg> add https://github.com/lauguimel/KrakeNN.jl#v0.8.0
```

For a development checkout (clone + activate):

```julia
using Pkg
Pkg.activate("/path/to/KrakeNN")
Pkg.instantiate()
```

## GPU Setup

### CUDA (NVIDIA GPUs)

CUDA is optional. Add it to the active environment (`] add CUDA`) and load it:

```julia
using Pkg
Pkg.add("CUDA")
using CUDA, KrakeNN
```

CUDA.jl will automatically download the appropriate CUDA toolkit. Requires compute capability ≥ 7.5.

Verify CUDA is available:

```julia
using CUDA
CUDA.versioninfo()
```

## Body-fitted meshes

Gmsh is optional. To import `.msh` or `.geo` meshes, add it to the active
environment (`] add Gmsh`) and load it before importing the mesh:

```julia
using Pkg
Pkg.add("Gmsh")
using Gmsh, KrakeNN
```

## Known issues

!!! warning "Julia 1.12 or later on AVX-512 CPUs (#143)"
    On x86-64 CPUs with AVX-512, Julia 1.12 or later with the native CPU target
    can silently return wrong adjoint gradients. Start Julia with
    `julia -C x86-64-v3 --project` as a workaround. KrakeNN warns at load time
    when this CPU feature is present and the CPU target is unset or `native`.
    See [issue #143](https://github.com/lauguimel/KrakeNN.jl/issues/143).

## Verifying Installation

```julia
using KrakeNN

# Run a tiny lid-driven cavity as a smoke test (CPU)
config = LBMConfig(D2Q9(); Nx=32, Ny=32, ν=0.1, u_lid=0.1, max_steps=100)
result = run_cavity_2d(config)
println("max |ux| = ", maximum(abs.(result.ux)))
```

Real output from this exact snippet (CPU, Julia 1.12):

```
max |ux| = 0.1000000000000001
```

If the cavity simulation completes without errors and prints a value close
to the lid speed (`0.1`), KrakeNN is correctly installed.

To check that the GPU backend actually loads on your machine, run `using CUDA;
CUDA.functional()` (see above) — there
is no `available_backends()` helper in KrakeNN itself. To run a `.krk` case
on that backend, either pass it explicitly
(`run_simulation(setup; backend=CUDABackend())`), or add a `Backend cuda` line to
the `.krk` file itself (see [Directives](krk/directives.md), section
"Backend"). A non-functional GPU backend raises a clear error naming it
rather than silently running on CPU.

From here, head to [Getting started](getting_started.md) for your first real
simulation, or to the [`.krk` overview](krk/overview.md) to describe a run
declaratively.
