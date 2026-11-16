# Networks as constitutive laws

KrakeNN is "ready for networks" in three precise senses:

1. a network can stand in place of a formula inside the solver, as the viscosity law;
2. the solver returns the exact gradient of an objective with respect to all the network
   weights, which is what training needs;
3. a network trained elsewhere (PyTorch) can be imported from an ONNX file.

Each section below gives a minimal sketch built from the functions and keywords in
`src/`. The sketches are taken from the tests linked in each section, which are the
reference for working code.

Scope, common to the three: the law is a scalar viscosity law, steady problems only,
Float64 for the gradient checks. Networks are handed to the solver from Julia; a `.krk`
case file cannot select a network or an ONNX file (the `.krk` parser in `src/io/krk/`
has no keyword for them). These features are on `dev/platform` and are listed under
*Unreleased* in the CHANGELOG (after v0.6.0).

## 1. A network in place of a formula

Every law, classical or neural, is an `AbstractScalarLaw`: a type with a fixed number of
inputs (`law_ninputs`), a flat parameter vector of fixed length (`law_nparams`), a value
`law_value(law, x::Tuple, theta)` and a parameter pullback
`law_pullback!(gtheta, law, x, theta, s)`. The parameters live outside the law object,
so the same object serves every parameter value. Concrete laws:

- `DenseNet(nin, hidden; activation=:tanh, output=:identity, shift, scale,
  max_hidden_layers=4, max_width=64)`: a feed-forward network with scalar output.
  Hidden activations are `:tanh`, `:relu`, `:sigmoid`, `:softplus` or `:identity`; the
  output transform is `:identity`, `:exp` or `:softplus`. The widths and activations are
  type parameters, so the law is an isbits value and its forward and reverse passes run
  inside the GPU kernels without heap allocation. `max_hidden_layers` and `max_width`
  are guards against kernel compile-time blow-up and can be raised explicitly. Its
  pullback is a handwritten reverse pass.
- `TinyMLP` and `LearnedViscosity` (a smaller network type with tanh hidden layers, and
  a viscosity law built around it, explained in the next subsection), and
  `ClassicalLaw(PowerLaw(...))` / `ClassicalLaw(CarreauYasuda(...))`, which put the
  existing formulas in the same slot.

### How `LearnedViscosity` is built

`LearnedViscosity(mlp::TinyMLP; nu_ref=1.0, monotone=true, epsilon=1e-3)` turns a
`TinyMLP` into a viscosity law with inputs `(γ̇, fields...)`, where the fields are
other cell quantities such as temperature. Three choices shape it.

**The shear rate enters through its logarithm.** In one flow the shear rate commonly
spans several decades, for example from 0.01 s⁻¹ near a channel centreline to
1000 s⁻¹ at the wall. Fed γ̇ itself, a network sees inputs that differ by a factor
10⁵ and spends its resolution on the largest values. Fed log γ̇, it sees values about
11 apart, spread evenly over the decades. The first input is then normalised as
`(log γ̇ - mlp.shift[1]) / mlp.scale[1]`; the other inputs are normalised but not
logged. The law needs γ̇ > 0.

**The output is an exponential.** The viscosity is

```math
\nu = \nu_{\mathrm{ref}}\, e^{F},
```

so it is positive for any value of the weights; `nu_ref` sets its unit. With
`monotone=false`, `F` is the network output and nothing else is imposed.

**In monotone mode (the default), the stress increases with the shear rate.** The law
is then written for the shear stress τ = ν γ̇ rather than for ν:

```math
\log\frac{\tau}{\nu_{\mathrm{ref}}} = (\varepsilon + \mathrm{softplus}(a))\,u_1 + g(z) + h(u_1, z),
\qquad \nu = \frac{\tau}{\dot\gamma},
```

where `u₁` is the normalised log γ̇, `z` the other normalised inputs, and
softplus(a) = log(1 + eᵃ) ≥ 0. The three terms:

- a straight line in `u₁` whose slope is at least ε (`epsilon`, fixed) and whose excess
  over ε is trained through the scalar `a`;
- `g(z)`, a network of the other inputs only, which shifts the level of the stress
  (absent when the shear rate is the only input);
- `h(u₁, z)`, the `mlp` network with every weight on the path from `u₁` to the output
  kept positive (each is stored raw and passed through softplus). With increasing
  activations (tanh), `h` cannot decrease when `u₁` grows.

The sum therefore increases strictly with `u₁`, hence with γ̇ (the constructor requires
`mlp.scale[1] > 0`). In other words, the local power-law index
n = d log τ / d log γ̇ stays positive at every shear rate and every value of the
weights.

Why impose it: a law whose stress decreases when the shear rate increases (n < 0) is
not a stable fluid. The steady problem can then have several solutions or none, and
the Newton solver can fail to converge. The viscosity itself may still decrease with
γ̇: shear-thinning means 0 < n < 1, which the construction allows.

The flat parameter vector is `[h, g, a]` in that order, of length
`law_nparams(law)`. `law_init` starts the law close to ν = ν_ref·exp(u₁ − log γ̇): with
`shift = 0` and `scale = 1`, that is a Newtonian fluid of viscosity `nu_ref`.

**Files.** A trained `LearnedViscosity` is a constructor call plus the vector
`theta`; keeping both is enough to rebuild it. It cannot go through an ONNX file: the
ONNX reader (section 3) builds a `DenseNet`, and has neither a logarithm operator nor
a way to state the positive-weight constraint. This is a deliberate limit for now; a
KrakeNN-specific file format for constrained laws may be added if a use needs it.

Two adapters connect a law to a solver:

- `FVLawViscosity(law, theta, fields=(); eps=1e-3)` for the steady finite-volume Newton
  solver. The law inputs are `(γ̇, fields...)`: the shear rate, then prescribed cell
  fields or `FVStateTemperature()`, which reads the temperature unknown when the energy
  equation is active (see [Thermal coupling](fv-thermal.md)).
- `LBMLawViscosity(law, theta; eps=1e-3, nu_scale=1, gamma_scale=1)` for the 2D and 3D
  lattice Boltzmann generalised-Newtonian steps. It takes one input, the shear rate;
  `nu_scale` and `gamma_scale` convert the law, written in its own units, to lattice
  units.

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

The 3D D3Q19 step takes the same `LBMLawViscosity` (`run_gnf_channel_3d`, and
`run_gnf3d_periodic_steady` for the state used by the adjoint). On CUDA, load
`CUDA` and `CUDSS` and build the FV solver with
`fv_newton_solver(p; to=CuArray, linsolve=CUDABackendTag())`; the LBM drivers take
`backend=CUDABackend()`.

Tests:
[`test/analytical/lbm_law_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm_law_test.jl)
(one `DenseNet` in D2Q9 and in FV; velocity gap between the two solvers decreases at
second order with the grid),
[`test/analytical/lbm3d_law_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/lbm3d_law_test.jl)
(same in D3Q19), and the CUDA parity tests
[`test/analytical/nn_law_gpu.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/nn_law_gpu.jl)
(FV) and
[`test/analytical/nn_law_lbm_gpu.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/nn_law_lbm_gpu.jl)
(LBM 2D). The CUDA tests skip themselves without a GPU; CI has no GPU runner. The
geometry shared by the LBM-versus-FV tests is a plane channel.

## 2. The exact gradient with respect to the weights

Each solver has its own steady adjoint entry point. All three return the gradient of an
objective with respect to every entry of `theta`, from one adjoint solve whatever the
number of weights; the law enters only through `law_pullback!`.

| Solver | Entry point | Adjoint |
|---|---|---|
| FV Newton 2D | `fv_steady_gradient(s, U, theta, obj; params=FVLawParameters(n), ws)` | one transposed solve with the Newton factors, refactorised once at the converged state (symbolic analysis reused) |
| LBM D2Q9 | `gnf_steady_law_gradient(f, tau, gu; is_solid, closure, Fx)` | steady fixed-point adjoint, matrix-free (`solver=:kstep` default, or `:gmres`) |
| LBM D3Q19 | `gnf3d_steady_law_gradient(f, tau, gu; is_solid, closure, F)` | same, on the state of `run_gnf3d_periodic_steady` |

Continuing the sketch above (objective: mean streamwise velocity):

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

What is checked:

- FV:
  [`test/analytical/incns_fv_densenet_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_densenet_test.jl)
  compares the pullback contraction with a parameter-dual reference and with central
  finite differences, with and without an immersed circle.
- FV with energy:
  [`test/analytical/incns_fv_thermal_adjoint_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_thermal_adjoint_test.jl)
  differentiates a temperature-dependent network law (`LearnedViscosity`, inputs shear
  rate and temperature) with viscous heating on, against duals and full re-solve finite
  differences. A `DenseNet` with a temperature input goes through the same slot but is
  not tested there.
- LBM 2D and 3D: parts (c) of `lbm_law_test.jl` and `lbm3d_law_test.jl` compare the
  adjoint gradient with central finite differences; parts (d) compare it with the FV
  gradient of the same law (the gap decreases at second order). The 3D adjoint covers
  halfway bounce-back on voxel solids in a body-force-driven periodic box; see
  [GNF adjoint gradient](benchmarks/gnf-adjoint-gradient.md).

KrakeNN returns gradients; it does not ship a training loop for network weights.

## 3. A network trained elsewhere: ONNX

`load_onnx_law(path; kw...)` reads an ONNX file and returns `(law::DenseNet, theta)`,
ready for `FVLawViscosity` or, for a one-input network, `LBMLawViscosity`.

The reader is a package extension (`ext/KrakeNNONNXExt.jl`) that loads only when
ProtoBuf.jl, a weak dependency, is loaded:

```julia
using Pkg; Pkg.add("ProtoBuf")    # once
using KrakeNN, ProtoBuf

law, theta = load_onnx_law("viscosity.onnx")       # e.g. from torch.onnx.export
visc = FVLawViscosity(law, theta, (field1, field2); eps=1e-3)   # 3-input network
```

What the reader accepts:

- a linear chain of `Gemm` layers (attributes `alpha`, `beta`, `transB`; `transA = 0`),
  or `MatMul` followed by `Add`;
- between layers, `Tanh`, `Relu`, `Sigmoid` or `Softplus`;
- at the input, `Sub` then `Div` by constants (normalisation `(x - shift)/scale`);
- at the output, nothing, `Exp` or `Softplus`; the output width must be 1;
- one non-constant graph input.

Any other operator is an error that names it. The keywords `max_hidden_layers` and
`max_width` are forwarded to `DenseNet`. Weights are read at their stored precision: a
Float32 export gives Float32-rounded values.

The test,
[`test/platform/onnx_law_test.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/platform/onnx_law_test.jl),
loads two networks exported from PyTorch by
[`test/fixtures/onnx/make_mlp.py`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/fixtures/onnx/make_mlp.py)
(2 → 16 → 16 → 1 with tanh; 3 → 32 → 32 → 1 with softplus, input normalisation and `Exp`
output; random initial weights, not trained) and checks that the loaded law reproduces
the PyTorch outputs within 1e-6 on 20 points each (error relative to `max(|y|, 1)`).
It also checks that `MatMul`+`Add` and `Gemm` encodings agree, that unsupported
operators are named, and that a loaded 3-input network runs in an FV Newton solve whose
weight gradient matches the parameter-dual reference.

Limits:

- this test is not run by CI: it sits in the automatic-differentiation tier, which both
  CI jobs skip (`KRAKEN_SKIP_AD=true`), and it is not one of the files the full job runs
  separately. It can be run on its own with
  `KRAKEN_ONLY=platform/onnx_law_test.jl` (locally or through a manual CI dispatch).
  One recorded run: 24 of 24 checks passed on an H100 node (2026-11-14), largest
  relative error against PyTorch 1.1e-7;
- it covers the FV path only; a loaded network in the LBM slot is not tested;
- a flow computed with the loaded network is not compared with the same flow computed
  with the native PyTorch network;
- a `.krk` case file cannot select an ONNX file.

See also the capability matrix at the top of [Capabilities](../capabilities.md).
