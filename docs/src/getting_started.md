# Getting started

This page installs KrakeNN and runs a first flow, the classic 2D lid-driven
cavity, from a `.krk` case file. It then points to the first fit: learning a
flow parameter from flow data.

KrakeNN computes flows and, for a steady flow, the gradient of a measured
quantity with respect to the flow parameters (the viscosity law, the driving force, a wall
speed, a body shape), so that the parameters can be fitted to data. Running a
plain flow first checks the install and shows how a case is described. The
walkthrough uses the lattice Boltzmann method, because it is the solver a `.krk`
file drives; the fits mostly use the steady finite-volume solver, from Julia.

## 1. Install KrakeNN

From a Julia REPL (Julia 1.11 or later):

```julia
using Pkg
Pkg.add(url="https://github.com/lauguimel/KrakeNN.jl", rev="v0.8.0")
```

Or, if you have cloned the repository and want a development checkout:

```julia
using Pkg
Pkg.activate("/path/to/KrakeNN")
Pkg.instantiate()
```

See [Installation](installation.md) for GPU setup (CUDA on NVIDIA GPUs).

## 2. Your first simulation

KrakeNN uses a small DSL called `.krk` to describe cases. The
repository ships with a ready-to-run lid-driven cavity at
`examples/cavity.krk`. Load it, inspect the parsed setup, then run it:

```julia
using KrakeNN

# Parse the .krk file into a SimulationSetup
setup = load_kraken("examples/cavity.krk")

# Inspect what we are about to run
println("Case: ", setup.name)
println("Lattice: ", setup.lattice,
        "  grid: ", setup.domain.Nx, "×", setup.domain.Ny,
        "  steps: ", setup.max_steps)

# Run on CPU (default). On an NVIDIA GPU, pass the CUDA backend (below).
result = run_simulation("examples/cavity.krk"; max_steps=100)

# A quick diagnostic: peak speed in the cavity
using Statistics
umag = sqrt.(result.ux .^ 2 .+ result.uy .^ 2)
println("max |u| = ", maximum(umag), "   mean |u| = ", mean(umag))
```

If this prints a non-zero maximum speed without errors, your install is
working.

To run on a GPU instead, pass the backend explicitly:

```julia
using CUDA
run_simulation("examples/cavity.krk"; backend=CUDABackend(), max_steps=100)
```

## 3. Visualize the result

You have two options.

### Option A — ParaView via VTK

The short check above stops before the file writes a snapshot. For a full run,
use an NVIDIA GPU and remove `max_steps=100`. The `Output` block writes VTK
snapshots to `output/`; after the run finishes, open the latest `.vti` / `.vtr` file
in [ParaView](https://www.paraview.org). Good first fields to look at
are velocity magnitude and pressure.

![Cavity centerline profiles](assets/figures/cavity_centerlines.png)

The figure above compares KrakeNN's centerline velocity profiles
against the reference data of [Ghia et al. (1982)](@cite ghia1982high).

## 4. What just happened?

Under the hood, this case ran with KrakeNN's Lattice Boltzmann method. At
every time step the solver does three things, in order:

1. **Collision** — at each lattice node, the distribution functions
   relax toward a local equilibrium. The simplest flavor is BGK, and
   that is what the cavity example uses. See
   [BGK collision](theory/03_bgk_collision.md).
2. **Streaming** — post-collision populations are shifted to their
   neighbor nodes along the lattice directions. See
   [Streaming](theory/04_streaming.md).
3. **Boundary conditions** — at walls and inlets, populations are
   reconstructed to enforce no-slip, prescribed velocity, or outflow.
   The cavity uses Zou–He on the moving lid and bounce-back on the
   three static walls. See
   [Boundary conditions](theory/05_boundary_conditions.md).

The macroscopic velocity and density you printed above are moments of
the distribution functions, computed each step from the local
populations.

## 5. Where to go next

- Fit a flow parameter: [What can be learned from a flow](users/learn-from-a-flow.md)
  lists the parameters, and [How a fit works](users/how-a-fit-works.md) walks
  through the loop (solve, compare with data, gradient, update) in Julia.
- Put a network in place of a law of the flow, such as the viscosity:
  [Networks as laws](users/networks-as-laws.md).
- New to LBM? Read the [Concepts index](concepts_index.md) — it maps
  every theory page to the examples that use it.
- Want a single-phase validation benchmark?
  [Lid-driven cavity 2D](examples/04_cavity_2d.md),
  [Taylor–Green vortex](examples/03_taylor_green_2d.md), or
  [Flow past a cylinder](examples/06_cylinder_2d.md).
- Interested in thermal / buoyant flows?
  [Heat conduction](examples/07_heat_conduction.md),
  [Rayleigh–Bénard convection](examples/08_rayleigh_benard.md).
- Want to write your own case? Every example in the tutorial corpus is
  built from a `.krk` file, and the DSL is documented inline in the
  example pages.
