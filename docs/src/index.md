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

---
```

```@raw html
<div class="kraken-showcase">
  <img src="./assets/showcases/piv_fit_3d.gif" alt="A neural-network viscosity law fitted to PIV of a 3D duct flow with KrakeNN"/>
  <p class="kraken-showcase-caption">A network viscosity law recovered from synthetic particle-image velocimetry of a 3D duct flow: a steady finite-volume solve and an adjoint gradient at every iteration, on GPU. <a href="./examples/nn_piv_viscosity_3d">The case in detail</a>.</p>
</div>

<div class="kraken-cards kraken-features">
  <a class="kraken-card text" href="./users/networks-as-laws">
    <div class="kraken-card-body">
      <h3>Flow parameters as neural networks</h3>
      <p>Where a law of the flow is unknown, a small network takes its place and is fitted to flow data.</p>
    </div>
  </a>
  <a class="kraken-card text" href="./users/learn-from-a-flow">
    <div class="kraken-card-body">
      <h3>Gradients of steady flows</h3>
      <p>One adjoint solve gives the derivative of a misfit with respect to every parameter, network weights included, checked against finite differences.</p>
    </div>
  </a>
  <a class="kraken-card text" href="./capabilities">
    <div class="kraken-card-body">
      <h3>Solvers on CPU and GPU</h3>
      <p>Steady finite volumes by Newton's method and time-dependent lattice Boltzmann, in 2D and 3D, on CPU and NVIDIA GPUs.</p>
    </div>
  </a>
</div>
```

## What is in this documentation

```@raw html
<div class="kraken-cards">
  <a class="kraken-card" href="./users/networks-as-laws">
    <div class="kraken-card-media"><video autoplay loop muted playsinline preload="metadata" poster="./assets/cards/network_law_poster.jpg"><source src="./assets/cards/network_law.mp4" type="video/mp4"/></video></div>
    <div class="kraken-card-body">
      <h3>Networks as laws</h3>
      <p>A small network in place of the viscosity formula: how it is built and how its weights get a gradient.</p>
    </div>
  </a>
  <a class="kraken-card" href="./users/learn-from-a-flow">
    <div class="kraken-card-media"><img src="./assets/cards/hidden_obstacles.webp" alt="Three cylinders whose positions and sizes were fitted from the flow" loading="lazy"/></div>
    <div class="kraken-card-body">
      <h3>Learning from a flow</h3>
      <p>What can be left free, with which solver, and how a fit runs. Here, three hidden cylinders found from the flow.</p>
    </div>
  </a>
  <a class="kraken-card" href="./examples/nn_piv_viscosity_3d">
    <div class="kraken-card-media"><img src="./assets/cards/nn_duct.webp" alt="Velocity on a plane of a 3D duct flow past a bar" loading="lazy"/></div>
    <div class="kraken-card-body">
      <h3>Neural-network-enhanced flows</h3>
      <p>Worked cases where a network is fitted inside a flow, starting with a viscosity law read from PIV of a 3D duct.</p>
    </div>
  </a>
  <a class="kraken-card" href="./examples/06_cylinder_2d">
    <div class="kraken-card-media contain"><video autoplay loop muted playsinline preload="metadata" poster="./assets/cards/vortex_street_poster.jpg"><source src="./assets/cards/vortex_street.mp4" type="video/mp4"/></video></div>
    <div class="kraken-card-body">
      <h3>Classical flows</h3>
      <p>Channels, cavities, the vortex street behind a cylinder and convection, in Julia and in .krk case files.</p>
    </div>
  </a>
  <a class="kraken-card" href="./users/incompressible-navier-stokes">
    <div class="kraken-card-media"><video autoplay loop muted playsinline preload="metadata" poster="./assets/cards/rayleigh_benard_poster.jpg"><source src="./assets/cards/rayleigh_benard.mp4" type="video/mp4"/></video></div>
    <div class="kraken-card-body">
      <h3>Methods</h3>
      <p>How the solvers work: finite volumes for steady flows, lattice Boltzmann for time-dependent ones, and how gradients are computed.</p>
    </div>
  </a>
  <a class="kraken-card" href="./users/benchmarks/validation-matrix">
    <div class="kraken-card-media"><img src="./assets/cards/heated_cavity.webp" alt="Temperature and streamlines in a differentially heated cavity" loading="lazy"/></div>
    <div class="kraken-card-body">
      <h3>Validation</h3>
      <p>Each solver compared with analytical solutions, published benchmarks and other codes. Here, a heated cavity against de Vahl Davis.</p>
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

Each row is a solver; each column is something its gradient can fit.

```@raw html
<table class="kraken-matrix">
  <thead><tr><th scope="col">Solver</th><th scope="col">Network law</th><th scope="col">Formula law</th><th scope="col">Force or wall speed</th><th scope="col">Body shape</th><th scope="col">GPU</th></tr></thead>
  <tbody>
  <tr><th scope="row">FV 2D<small>finite volumes, steady</small></th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_densenet_test.jl" title="Test: network weight gradient">○</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl" title="Test: law parameter gradient">○</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl" title="Test: lid speed and body force">○</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_shape.jl" title="Test: radius and position of an immersed annulus">○</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_newton_gpu.jl" title="Test: Newton solve on CUDA">○</a></td></tr>
  <tr><th scope="row">FV 3D<small>finite volumes, steady</small></th><td><a class="yes" href="./examples/nn_piv_viscosity_3d" title="Network law fitted to PIV planes">✓</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl" title="Test: Carreau parameter gradient">○</a></td><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl" title="Test: side velocity and source">○</a></td><td class="no" aria-label="not available"></td><td><a class="yes" href="./examples/nn_piv_viscosity_3d" title="The PIV fit runs on GPU; no CPU–GPU comparison test yet">✓</a></td></tr>
  <tr><th scope="row">LBM 2D<small>lattice Boltzmann, time-dependent</small></th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm_law_test.jl" title="Test: network weight gradient">○</a></td><td><a class="yes" href="./users/benchmarks/gnf-adjoint-gradient#Example" title="Carreau–Yasuda parameter gradient">✓</a></td><td class="no" aria-label="not available"></td><td><a class="yes" href="./users/benchmarks/ad-shape-sensitivity#Julia-Example" title="Drag against cylinder radius">✓</a></td><td><a class="yes" href="./users/tutorials/cartesian-cavity#Running-it" title="A cavity run on GPU from a .krk file">✓</a></td></tr>
  <tr><th scope="row">LBM 3D<small>lattice Boltzmann, time-dependent</small></th><td><a class="test" href="https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm3d_law_test.jl" title="Test: network weight gradient">○</a></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td><td class="no" aria-label="not available"></td><td><a class="yes" href="./users/benchmarks/gnf3d-channel-convergence#GPU-results" title="3D channel run on GPU">✓</a></td></tr>
  </tbody>
</table>
<p class="kraken-matrix-legend">✓ opens a page where it runs · ○ opens the test that checks it (no page yet) · blank: not available. Every cell with its tests: <a href="./capabilities">Capabilities</a>.</p>
```

The 3D finite-volume solver runs on GPU but has no CPU–GPU comparison test yet. A
`.krk` case file drives the lattice Boltzmann solvers only; the rest is written in Julia.

## Quick start

### A first gradient

A channel between two walls, driven by a uniform body force, filled with a fluid
whose viscosity is given by a small neural network. The script computes the steady
flow, then the gradient of the mean velocity with respect to every weight of the
network. Taken from [Networks as laws](users/networks-as-laws.md), which links the
tests behind it.

:::tabs

== Julia

```julia
using KrakeNN, Random

# 1. The law: a network with one input (the shear rate γ̇), two hidden layers of
#    8 neurons, and an exponential output so that the viscosity stays positive.
law     = DenseNet(1, (8, 8); activation=:tanh, output=:exp, scale=(5.0,))
weights = law_init(law; rng=MersenneTwister(3))   # random initial weights

# 2. The flow: a 4 × 16 grid, periodic along the channel (W, E), walls at the
#    bottom and top (S, N), a body force of 1 along x.
Ny = 16
problem = fv_steady_problem(4, Ny; h=1/Ny,
              bc=(W=:periodic, E=:periodic, S=:wall, N=:wall),
              source=(x, y) -> (1.0, 0.0, 0.0),
              viscosity=FVLawViscosity(law, weights; eps=1e-3))
solver = fv_newton_solver(problem)
state  = zeros(fv_nunknowns(problem))             # velocities and pressure, all cells
fv_newton!(solver, state; atol=1e-13, rtol=0.0, maxit=30)   # steady flow

# 3. The quantity to differentiate: the mean of the x-velocity over all cells.
ncells    = 4 * Ny
unknowns  = FVLawParameters(length(weights))      # differentiate with respect to the weights
mean_ux   = FVLinearFunctional([fv_index(problem.grid, i, j, 1) for i in 1:4 for j in 1:Ny],
                               fill(1 / ncells, ncells))

# 4. The gradient: one adjoint solve on the converged flow.
g = fv_steady_gradient(solver, state, weights, mean_ux;
                       params=unknowns, ws=fv_adjoint_workspace(solver, unknowns))
g.grad                                            # one entry per network weight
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
