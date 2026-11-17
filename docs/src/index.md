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
      text: How a fit works
      link: /users/how-a-fit-works
    - theme: alt
      text: Networks as laws
      link: /users/networks-as-laws
    - theme: alt
      text: Cite
      link: /#citing-krakenn

features:
  - title: Gradients of steady flows
    details: One adjoint solve on the converged flow gives the derivative of a misfit with respect to every free parameter. Each gradient is checked against finite differences in the tests.
    link: /users/learn-from-a-flow
  - title: A network where the law is unknown
    details: A small network takes the place of the viscosity formula inside the solvers, and its weights get the same gradient. A network trained elsewhere can be read from an ONNX file.
    link: /users/networks-as-laws
  - title: Solvers on CPU and GPU
    details: Steady finite volumes (Newton) in 2D and 3D, lattice Boltzmann in 2D and 3D, from one kernel source for CPU, CUDA and Apple Metal.
    link: /capabilities
---
```

```@raw html
<div align="center">
  <img src="./assets/showcases/piv_fit_3d.gif" alt="A neural-network viscosity law fitted to PIV of a 3D duct flow with KrakeNN" width="100%"/>
  <br/><em>A network viscosity law fitted to synthetic particle-image velocimetry of a 3D duct flow: a steady finite-volume solve and an adjoint gradient at every iteration, on GPU.</em>
</div>
```

## Read the parameters from the flow

The usual way to model a flow is to measure its parameters apart (a viscosity curve in
a rheometer, a pressure drop, a wall speed) and to give them to a solver. KrakeNN works
the other way round: you give it the flow, measured or computed, and it finds the
parameters that reproduce it.

```@raw html
<div align="center">
  <img src="./assets/figures/fit-loop.svg" alt="Fit loop: flow parameters, steady flow solve, predicted data, misfit with measured data, adjoint gradient, optimiser step back to the parameters" width="100%"/>
</div>
```

KrakeNN solves the steady flow for the current parameters, compares it with the data,
and returns how the misfit changes with each parameter. An optimiser uses that gradient
to update the parameters, and the loop repeats. The parameters it can learn this way:

- the constitutive law: the parameters of a formula, or the weights of a network
  (finite volumes 2D and 3D, lattice Boltzmann 2D and 3D);
- the driving force (a uniform body force) and the viscosity in each cell
  (finite volumes 2D and 3D);
- the speed of a wall or an inlet: the amplitude of a fixed profile, not the profile
  itself (finite volumes 2D and 3D);
- the wall slip (finite volumes, 2D only, in development);
- the shape of an immersed body: a few parameters of a fixed family, such as a radius
  or a centre position (finite volumes 2D; cylinder radius in lattice Boltzmann 2D).

Every gradient is that of a steady flow. There is none for the outlet pressure, a free
inlet profile, the initial condition or thermal boundary values, and almost all of them
are requested from Julia rather than from a `.krk` case file. The full table, with the
function names, the tests and the limits of each row:
[What can be learned from a flow](users/learn-from-a-flow.md). The loop step by step:
[How a fit works](users/how-a-fit-works.md).

The example followed through these pages is the viscosity law, because it is the
ingredient a network can replace: see [Networks as laws](users/networks-as-laws.md).

## Quick start: a first gradient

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

## Quick start: a flow from a case file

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

## The solvers underneath

The fits above run on flow solvers that also compute flows without any fit: steady
finite volumes (Newton), and lattice Boltzmann for time-dependent and steady flows,
both in 2D and 3D. The cards show the lattice Boltzmann core.

```@raw html
<div class="kraken-caps">
  <a class="kraken-cap" href="/examples/04_cavity_2d">
    <span class="kraken-cap-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12.8 19.6A2 2 0 1 0 14 16H2"/><path d="M17.5 8a2.5 2.5 0 1 1 2 4H2"/><path d="M9.8 4.4A2 2 0 1 1 11 8H2"/></svg></span>
    <span class="kraken-cap-title">Newtonian flow</span>
    <span class="kraken-cap-sub">Incompressible 2D · 3D · axisymmetric — BGK &amp; MRT</span>
  </a>
  <a class="kraken-cap" href="/examples/08_rayleigh_benard">
    <span class="kraken-cap-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/></svg></span>
    <span class="kraken-cap-title">Thermal convection</span>
    <span class="kraken-cap-sub">Boussinesq natural convection, coupled DDF</span>
  </a>
  <a class="kraken-cap" href="/users/benchmarks/viscoelastic-cylinder">
    <span class="kraken-cap-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12q2.5 2 5 0t5 0 5 0 5 0"/><path d="M2 19q2.5 2 5 0t5 0 5 0 5 0"/><path d="M2 5q2.5 2 5 0t5 0 5 0 5 0"/></svg></span>
    <span class="kraken-cap-title">Viscoelastic</span>
    <span class="kraken-cap-sub">Oldroyd-B polymer stress, compared with RheoTool</span>
  </a>
  <a class="kraken-cap" href="/capabilities#5.-Geometry-and-obstacles">
    <span class="kraken-cap-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/></svg></span>
    <span class="kraken-cap-title">Complex geometry</span>
    <span class="kraken-cap-sub">STL import, voxelisation, interpolated bounce-back</span>
  </a>
  <a class="kraken-cap" href="/users/benchmarks/gpu-certification">
    <span class="kraken-cap-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20v2"/><path d="M12 2v2"/><path d="M17 20v2"/><path d="M17 2v2"/><path d="M2 12h2"/><path d="M2 17h2"/><path d="M2 7h2"/><path d="M20 12h2"/><path d="M20 17h2"/><path d="M20 7h2"/><path d="M7 20v2"/><path d="M7 2v2"/><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="8" y="8" width="8" height="8" rx="1"/></svg></span>
    <span class="kraken-cap-title">GPU-native</span>
    <span class="kraken-cap-sub">One kernel layer — CUDA · Apple Metal · CPU</span>
  </a>
  <a class="kraken-cap" href="/users/krk-reference">
    <span class="kraken-cap-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z"/><path d="M14 2v5a1 1 0 0 0 1 1h5"/><path d="M10 12.5 8 15l2 2.5"/><path d="m14 12.5 2 2.5-2 2.5"/></svg></span>
    <span class="kraken-cap-title">.krk language</span>
    <span class="kraken-cap-sub">Declarative cases, no Julia required</span>
  </a>
  <a class="kraken-cap" href="/users/benchmarks/validation-matrix">
    <span class="kraken-cap-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.85 8.62a4 4 0 0 1 4.78-4.77 4 4 0 0 1 6.74 0 4 4 0 0 1 4.78 4.78 4 4 0 0 1 0 6.74 4 4 0 0 1-4.77 4.78 4 4 0 0 1-6.75 0 4 4 0 0 1-4.78-4.77 4 4 0 0 1 0-6.76Z"/><path d="m9 12 2 2 4-4"/></svg></span>
    <span class="kraken-cap-title">Validation</span>
    <span class="kraken-cap-sub">Each benchmark with its reference and test</span>
  </a>
</div>
```

What each solver does, with a link to the test behind each claim:
[capabilities](capabilities.md). Shipped and planned pieces:
[architecture](architecture.md). Every literature comparison:
[validation matrix](users/benchmarks/validation-matrix.md).

## Showcase gallery

```@raw html
<div align="center">
  <img src="./assets/showcases/cavity_re1000.gif" alt="Lid-driven cavity at Re = 1000" width="32%"/>
  <img src="./assets/showcases/rayleigh_benard_ra1e5.gif" alt="Rayleigh–Bénard convection at Ra = 1e5" width="32%"/>
  <img src="./assets/showcases/taylor_green_decay.gif" alt="Taylor–Green vortex decay" width="32%"/>
  <br/>
  <em>Left: lid-driven cavity at Re = 1000 (primary vortex + corner eddies).
  Centre: Rayleigh–Bénard convection cells at Ra = 1e5.
  Right: Taylor–Green vortex decay.</em>
</div>
```

These three animations come from the lattice Boltzmann drivers; reproduce them from
the [examples](examples/04_cavity_2d.md) and the
[validation matrix](users/benchmarks/validation-matrix.md).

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
