# Networks as constitutive laws

A small neural network can take the place of a formula inside a KrakeNN solver. The
solver then returns the gradient of a measured quantity with respect to every weight
of the network, which is what fitting the network to flow data needs. A network
trained elsewhere (PyTorch) can be loaded from an ONNX file.

This page uses the viscosity law, the term every solver accepts. The other terms a
network can fill, and their status, are listed in
[The network slot](../methods/network-slot.md#Which-terms-can-be-a-network).

How it works: every law, classical or neural, is an `AbstractScalarLaw`, a function of
a few inputs (the shear rate first) whose parameters sit in a flat vector `theta`,
outside the law object. An adapter puts the law into a solver, which evaluates it in
every cell and, for the gradient, asks the law how its value changes with `theta`.

What you need: Julia and KrakeNN; ProtoBuf.jl for ONNX files; a GPU is optional.
Status: in development.

## Put a network in the solver

Two adapters connect a law to a solver:

- `FVLawViscosity(law, theta, fields)` for the steady finite-volume solver. The law
  inputs are the shear rate, then prescribed cell fields or the temperature
  (`FVStateTemperature()`, see [Thermal coupling](fv-thermal.md)).
- `LBMLawViscosity(law, theta)` for the 2D and 3D lattice Boltzmann solvers, with one
  input, the shear rate.

The same network and weights in both solvers, on a periodic channel driven by a body
force:

```julia
using KrakeNN, Random

net   = DenseNet(1, (8, 8); activation=:tanh, output=:exp, scale=(5.0,))  # ν = exp(NN(γ̇))
theta = law_init(net; rng=MersenneTwister(3))

# Steady finite volume, Newton: periodic channel driven by a body force
Ny = 16
p = fv_steady_problem(4, Ny; h=1/Ny, bc=(W=:periodic, E=:periodic, S=:wall, N=:wall),
                      source=(x, y) -> (1.0, 0.0, 0.0),
                      viscosity=FVLawViscosity(net, theta; eps=1e-3))
s = fv_newton_solver(p)
U = zeros(fv_nunknowns(p))
fv_newton!(s, U; atol=1e-13, rtol=0.0, maxit=30)

# Lattice Boltzmann D2Q9, same law object and weights (diffusive scaling dt = dx²)
closure = LBMLawViscosity(net, theta; eps=1e-3, gamma_scale=Float64(Ny)^2)
r = run_gnf_periodic_steady(; is_solid=falses(4, Ny), closure, Fx=1.0/Ny^3,
                            tol=1e-12, check_every=20, fused=true)
```

The 3D lattice Boltzmann step takes the same `LBMLawViscosity`
(`run_gnf_channel_3d`). On CUDA, build the finite-volume solver with
`fv_newton_solver(p; to=CuArray, linsolve=CUDABackendTag())` after loading `CUDA` and
`CUDSS`; the lattice Boltzmann drivers take `backend=CUDABackend()`.

## Get the gradient of every weight

One adjoint solve gives the gradient with respect to all the weights, whatever their
number: `fv_steady_gradient` for finite volumes, `gnf_steady_law_gradient` (2D) and
`gnf3d_steady_law_gradient` (3D) for lattice Boltzmann. Continuing the sketch, with the
mean streamwise velocity as the measured quantity:

```julia
nc  = 4 * Ny
map = FVLawParameters(length(theta))
obj = FVLinearFunctional([fv_index(p.grid, i, j, 1) for i in 1:4 for j in 1:Ny],
                         fill(1 / nc, nc))
g_fv = fv_steady_gradient(s, U, theta, obj; params=map, ws=fv_adjoint_workspace(s, map))
g_fv.grad                       # length law_nparams(net) = 97

gu    = (fill(Float64(Ny) / nc, 4, Ny), zeros(4, Ny))   # ∂J/∂u_lat
g_lbm = gnf_steady_law_gradient(r.f, r.tau, gu; is_solid=falses(4, Ny), closure,
                                Fx=1.0/Ny^3)
g_lbm.grad
```

The loop that uses this gradient to fit the weights: [How a fit works](how-a-fit-works.md).

## Choose the network

- `DenseNet`: a general feed-forward network with one output, compact enough to run
  inside the GPU kernels.
- `LearnedViscosity`: a network built so that the viscosity stays positive and the
  stress always increases with the shear rate, which keeps the steady problem
  well posed.
- `ClassicalLaw(PowerLaw(...))`, `ClassicalLaw(CarreauYasuda(...))`: the usual formulas
  in the same slot.

Their keywords, the construction of `LearnedViscosity` and the docstrings:
[Network laws API](../api/network-laws.md).

## Load a network from ONNX

`load_onnx_law(path)` reads a feed-forward network exported from PyTorch and returns
`(law, theta)`, a `DenseNet` ready for either adapter:

```julia
using Pkg; Pkg.add("ProtoBuf")    # once
using KrakeNN, ProtoBuf

law, theta = load_onnx_law("viscosity.onnx")       # e.g. from torch.onnx.export
visc = FVLawViscosity(law, theta, (field1, field2); eps=1e-3)   # 3-input network
```

The operators it accepts are listed in the
[Network laws API](../api/network-laws.md#Load-a-network-from-ONNX).

## Limits

- The adapters on this page give the viscosity; problems are steady; gradient checks
  use Float64.
- The lattice Boltzmann solvers take one law input, the shear rate.
- A `.krk` case file cannot select a network or an ONNX file; networks are handed to
  the solver from Julia.
- A `LearnedViscosity` cannot go through an ONNX file: keep its constructor call and
  `theta`.
- A network loaded from ONNX is tested in the finite-volume solver only.
- KrakeNN returns gradients; it does not ship a training loop for network weights.

::: details How this is tested

- Same network in both solvers:
  [`lbm_law_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm_law_test.jl) (one `DenseNet` in D2Q9 and in FV;
  the velocity gap between the two solvers decreases at second order with the grid)
  and [`lbm3d_law_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm3d_law_test.jl) (same in D3Q19). The
  geometry shared by these comparisons is a plane channel.
- Weight gradient, FV:
  [`incns_fv_densenet_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_densenet_test.jl) compares the
  pullback contraction with a parameter-dual reference and with central finite
  differences, with and without an immersed circle.
- Weight gradient, FV with energy:
  [`incns_fv_thermal_adjoint_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_thermal_adjoint_test.jl)
  differentiates a temperature-dependent `LearnedViscosity` (inputs shear rate and
  temperature) with viscous heating on, against duals and full re-solve finite
  differences. A `DenseNet` with a temperature input goes through the same slot but is
  not tested there.
- Weight gradient, LBM 2D and 3D: parts (c) of `lbm_law_test.jl` and
  `lbm3d_law_test.jl` compare the adjoint gradient with central finite differences;
  parts (d) compare it with the FV gradient of the same law (the gap decreases at
  second order). The 3D adjoint covers halfway bounce-back on voxel solids in a
  body-force-driven periodic box; see
  [GNF adjoint gradient](benchmarks/gnf-adjoint-gradient.md).
- CUDA parity: [`nn_law_gpu.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/nn_law_gpu.jl) (FV) and
  [`nn_law_lbm_gpu.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/nn_law_lbm_gpu.jl) (LBM 2D). They skip
  themselves without a GPU; CI has no GPU runner.
- ONNX: [`onnx_law_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/platform/onnx_law_test.jl) loads two networks exported
  from PyTorch by
  [`make_mlp.py`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/fixtures/onnx/make_mlp.py)
  (2 → 16 → 16 → 1 with tanh; 3 → 32 → 32 → 1 with softplus, input normalisation and
  `Exp` output; random initial weights, not trained) and checks that the loaded law
  reproduces the PyTorch outputs within 1e-6 on 20 points each (error relative to
  `max(|y|, 1)`). It also checks that `MatMul`+`Add` and `Gemm` encodings agree, that
  unsupported operators are named, and that a loaded 3-input network runs in an FV
  Newton solve whose weight gradient matches the parameter-dual reference. It runs in
  the full CI job only (Julia 1.11 and 1.12, as a separate step), not in the quick job,
  and on its own with `KRAKEN_ONLY=platform/onnx_law_test.jl`. One recorded GPU-node
  run: 24 of 24 checks passed on an H100 node, largest relative error against PyTorch
  1.1e-7. A flow computed with the loaded network is not compared with the same flow
  computed with the native PyTorch network.

:::

See also: [What can be learned from a flow](learn-from-a-flow.md) ·
[Capabilities](../capabilities.md).
