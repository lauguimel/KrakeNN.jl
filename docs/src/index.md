```@raw html
---
layout: home

hero:
  name: "KrakeNN"
  text: "Flow parameters, learned from the flow"
  tagline: "A GPU fluid-mechanics framework that returns the exact gradient of a steady flow with respect to its parameters (the constitutive law, the driving force, the wall or inlet speed, the wall slip, the shape of an immersed body), so that they can be learned from the flow itself. Where a law is unknown, a network can stand in for it."
  image:
    src: /logo.png
    alt: KrakeNN
  actions:
    - theme: brand
      text: Get started
      link: /getting_started
    - theme: alt
      text: What can be learned
      link: /users/learn-from-a-flow
    - theme: alt
      text: Networks as laws
      link: /users/networks-as-laws
    - theme: alt
      text: Cite
      link: /#Citing-KrakeNN

features:
  - title: Gradients of steady flows
    details: One adjoint solve on the converged flow gives the derivative of a misfit with respect to every free parameter. Each gradient is checked against finite differences in the tests.
    link: /users/learn-from-a-flow
  - title: Every flow parameter, not only the law
    details: The same gradient reaches the constitutive law, the driving force, a wall or inlet speed, the wall slip and the shape of an immersed body. A law whose form is unknown, such as the viscosity of a fluid or the sliding of ice on its bed, can be a small network.
    link: /users/learn-from-a-flow
  - title: Solvers on CPU and GPU
    details: Steady finite volumes (Newton) in 2D and 3D, lattice Boltzmann in 2D and 3D, from one kernel source for CPU, CUDA and Apple Metal.
    link: /capabilities
---
```

```@raw html
<div class="kraken-showcase">
  <img src="./assets/showcases/piv_fit_3d.gif" alt="A neural-network viscosity law fitted to PIV of a 3D duct flow with KrakeNN"/>
  <p class="kraken-showcase-caption">A network viscosity law recovered from synthetic particle-image velocimetry of a 3D duct flow: a steady finite-volume solve and an adjoint gradient at every iteration, on GPU. <a href="./examples/nn_piv_viscosity_3d">The case in detail</a>.</p>
</div>

<div class="kraken-cards">
  <a class="kraken-card" href="./users/learn-from-a-flow">
    <div class="kraken-card-media"><img src="./assets/cards/hidden_obstacles.webp" alt="Three cylinders whose positions and sizes were fitted from the flow" loading="lazy"/></div>
    <div class="kraken-card-body">
      <h3>Shapes found from the flow</h3>
      <p>The centres and radii of three hidden cylinders are fitted to the velocity field they leave behind, with the adjoint gradient of the steady solver.</p>
    </div>
  </a>
  <a class="kraken-card" href="./examples/06_cylinder_2d">
    <div class="kraken-card-media contain"><video autoplay loop muted playsinline preload="metadata" poster="./assets/cards/vortex_street_poster.jpg"><source src="./assets/cards/vortex_street.mp4" type="video/mp4"/></video></div>
    <div class="kraken-card-body">
      <h3>Unsteady flows</h3>
      <p>Lattice Boltzmann for time-dependent flows: the vortex street behind a cylinder at Reynolds number 200.</p>
    </div>
  </a>
  <a class="kraken-card" href="./examples/08_rayleigh_benard">
    <div class="kraken-card-media"><video autoplay loop muted playsinline preload="metadata" poster="./assets/cards/rayleigh_benard_poster.jpg"><source src="./assets/cards/rayleigh_benard.mp4" type="video/mp4"/></video></div>
    <div class="kraken-card-body">
      <h3>Heat and buoyancy</h3>
      <p>Temperature carried by the flow and driving it: Rayleigh–Bénard convection rolls forming from a fluid heated from below.</p>
    </div>
  </a>
  <a class="kraken-card" href="./users/benchmarks/thermal-natural-convection">
    <div class="kraken-card-media"><img src="./assets/cards/heated_cavity.webp" alt="Temperature and streamlines in a differentially heated cavity" loading="lazy"/></div>
    <div class="kraken-card-body">
      <h3>Checked against references</h3>
      <p>A cavity heated on one side: the heat flux matches the de Vahl Davis benchmark within 1 % and agrees with OpenFOAM.</p>
    </div>
  </a>
  <a class="kraken-card" href="./examples/04_cavity_2d">
    <div class="kraken-card-media"><video autoplay loop muted playsinline preload="metadata" poster="./assets/cards/lid_cavity_poster.jpg"><source src="./assets/cards/lid_cavity.mp4" type="video/mp4"/></video></div>
    <div class="kraken-card-body">
      <h3>Lid-driven cavity</h3>
      <p>The classic test of incompressible solvers, here at Reynolds number 1000 on a 256 × 256 grid.</p>
    </div>
  </a>
  <a class="kraken-card" href="./users/benchmarks/gpu-certification">
    <div class="kraken-card-media"><video autoplay loop muted playsinline preload="metadata" poster="./assets/cards/taylor_green_poster.jpg"><source src="./assets/cards/taylor_green.mp4" type="video/mp4"/></video></div>
    <div class="kraken-card-body">
      <h3>One code, CPU and GPU</h3>
      <p>The same kernels run on a laptop processor or an NVIDIA GPU; the decaying Taylor–Green vortices are the throughput test.</p>
    </div>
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
