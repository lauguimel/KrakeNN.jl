```@raw html
---
layout: home
---
```

```@raw html
<div class="kraken-hero">
  <video class="kraken-hero-video" autoplay loop muted playsinline poster="./assets/showcases/hidden_obstacles.gif">
    <source src="./assets/showcases/hidden_obstacles.mp4" type="video/mp4"/>
    <img src="./assets/showcases/hidden_obstacles.gif" alt="Three hidden cylinders found from the flow they leave behind"/>
  </video>
  <p class="kraken-hero-caption">Three hidden cylinders are found from the flow they leave behind: their centres and radii are fitted with the discrete adjoint of the steady finite-volume solver.</p>
</div>

<div class="kraken-intro">
  <p class="kraken-tagline"><span class="kraken-name">KrakeNN</span> — a differentiable flow framework in Julia</p>
  <div class="kraken-actions">
    <a class="kraken-btn kraken-btn-brand" href="./getting_started">Get started</a>
    <a class="kraken-btn" href="./users/learn-from-a-flow">Learn from a flow</a>
    <a class="kraken-btn" href="./capabilities">Capabilities</a>
  </div>
</div>

<div class="kraken-strip">
  <a class="kraken-tile" href="./examples/04_cavity_2d">
    <img src="./assets/figures/cavity_3d_umag.png" alt="Velocity magnitude in a 3D lid-driven cavity" loading="lazy"/>
    <span>3D flows</span>
  </a>
  <a class="kraken-tile" href="./users/benchmarks/thermal-natural-convection">
    <img src="./users/benchmarks/thermal-natural-convection-field.png" alt="Temperature and streamlines in a differentially heated cavity" loading="lazy"/>
    <span>Thermal convection</span>
  </a>
  <a class="kraken-tile" href="./users/benchmarks/ve-constitutive-models">
    <img src="./users/benchmarks/ve-constitutive-models-crossslot.png" alt="Polymer stretch in a cross-slot for four viscoelastic models" loading="lazy"/>
    <span>Viscoelastic</span>
  </a>
  <a class="kraken-tile" href="./users/benchmarks/electroconvection">
    <img src="./users/benchmarks/electroconvection-growth-rate.png" alt="Growth rate of electroconvection against the electric Rayleigh number" loading="lazy"/>
    <span>Electrohydrodynamics</span>
  </a>
  <a class="kraken-tile" href="./examples/06_cylinder_2d">
    <img src="./assets/showcases/vonkarman_re200_clean_frame.png" alt="Vortex street behind a cylinder" loading="lazy"/>
    <span>Obstacles and geometry</span>
  </a>
  <a class="kraken-tile" href="./users/networks-as-laws">
    <img src="./assets/showcases/piv_fit_3d.gif" alt="A network viscosity law fitted to velocity data of a 3D duct flow" loading="lazy"/>
    <span>Network laws</span>
  </a>
</div>
```

## How the framework works

KrakeNN computes a flow on a grid, on CPU or GPU. An ingredient of the equations (the
viscosity law, a driving force, a wall speed, the shape of a body) can be left free.
The solver then returns how a measured quantity changes with each free parameter, so
that the parameters can be fitted to measurements. Where a law is unknown, a small
neural network can take its place.

```@raw html
<div align="center">
  <img src="./assets/figures/fit-loop.svg" alt="Fit loop: flow parameters, steady flow solve, predicted data, misfit with measured data, adjoint gradient, optimiser step back to the parameters" width="100%"/>
</div>
```

The loop step by step: [How a fit works](users/how-a-fit-works.md). What can be left
free, and with which solver: [What can be learned from a flow](users/learn-from-a-flow.md).

## What KrakeNN does

| Capability | In short |
|---|---|
| Hardware | CPU and NVIDIA GPU from one kernel source; Apple GPU for lattice Boltzmann, without a test in the suite |
| Lattice Boltzmann | 2D and 3D, time-dependent and steady flows, axisymmetric |
| Finite volumes | steady 2D and 3D flows, solved by Newton's method |
| Gradients | adjoint gradients of steady flows with respect to laws, forces, wall speeds and shapes |
| Fluids | Newtonian, generalised-Newtonian, viscoelastic |
| Thermal | heat transport coupled to the flow, temperature-dependent viscosity |
| Electrohydrodynamics | charge transport and electric field coupled to the flow |
| Networks as laws | a neural network in place of the viscosity formula, or read from an ONNX file |

Each row in detail, with the test behind it: [Capabilities](capabilities.md).

## Quick start

### A first gradient

A network viscosity law in a channel driven by a body force, the steady flow, and the
gradient of the mean velocity with respect to every network weight. Taken from
[Networks as laws](users/networks-as-laws.md), which links the tests behind it.

:::tabs

== Julia

```julia
using KrakeNN, Random

net   = DenseNet(1, (8, 8); activation=:tanh, output=:exp, scale=(5.0,))  # ν = exp(NN(γ̇))
theta = law_init(net; rng=MersenneTwister(3))

Ny = 16
p = fv_steady_problem(4, Ny; h=1/Ny, bc=(W=:periodic, E=:periodic, S=:wall, N=:wall),
                      source=(x, y) -> (1.0, 0.0, 0.0),
                      viscosity=FVLawViscosity(net, theta; eps=1e-3))
s = fv_newton_solver(p)
U = zeros(fv_nunknowns(p))
fv_newton!(s, U; atol=1e-13, rtol=0.0, maxit=30)          # steady flow

nc  = 4 * Ny
map = FVLawParameters(length(theta))
obj = FVLinearFunctional([fv_index(p.grid, i, j, 1) for i in 1:4 for j in 1:Ny],
                         fill(1 / nc, nc))                 # mean streamwise velocity
g = fv_steady_gradient(s, U, theta, obj; params=map, ws=fv_adjoint_workspace(s, map))
g.grad                                                     # one entry per weight
```

== .krk

Not expressible in `.krk`: the case file has no keyword for a finite-volume law, a
network or a gradient request.

:::

### A flow from a case file

The lattice Boltzmann cases can also be written as a `.krk` text file and run from a
shell. A lid-driven cavity at Re = 100 on a 128×128 grid:

:::tabs

== Julia

```julia
using KrakeNN

N = 128
ν = 0.1 * N / 100  # ν = u_lid · N / Re
config = LBMConfig(D2Q9(); Nx=N, Ny=N, ν=ν, u_lid=0.1, max_steps=30000)
result = run_cavity_2d(config)
```

== .krk

```krk
# cavity.krk — lid-driven cavity at Re = 100
Simulation cavity D2Q9
Domain     L = 1.0 x 1.0   N = 128 x 128
Physics    nu = 0.128
Boundary   north velocity(ux = 0.1, uy = 0)
Boundary   south wall
Boundary   east  wall
Boundary   west  wall
Run        30000 steps
```

```bash
krk cavity.krk
```

:::

## Citing KrakeNN

If you use KrakeNN in your research, please cite it. The repository ships a
[`CITATION.cff`](https://github.com/lauguimel/KrakeNN.jl/blob/main/CITATION.cff),
so GitHub's **"Cite this repository"** button (top-right of the
[repository](https://github.com/lauguimel/KrakeNN.jl)) gives a ready-made entry.

```bibtex
@software{kraken_jl,
  author  = {Maitrejean, Guillaume and Zhao, Jiachen and Sauret, Emilie},
  title   = {{KrakeNN}},
  year    = {2026},
  version = {0.6.0},
  doi     = {10.5281/zenodo.22747126},
  url     = {https://github.com/lauguimel/KrakeNN.jl}
}
```

Each release is archived on Zenodo under two DOIs. Use
[`10.5281/zenodo.22747126`](https://doi.org/10.5281/zenodo.22747126) — the one
above — to cite the software in general: it always resolves to the most recent
archived release. Use the version-specific DOI instead when the exact code
matters for reproducibility; for `v0.6.0` that is
[`10.5281/zenodo.23957288`](https://doi.org/10.5281/zenodo.23957288), and each
Zenodo record lists its own.
