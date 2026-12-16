# Network laws API

The functions and keywords behind [Networks as laws](../users/networks-as-laws.md):
the law interface, the network types, the adapters that put a law in a solver, the
gradient entry points and the ONNX reader.

## The law interface

Every law, classical or neural, is an `AbstractScalarLaw`: a type with a fixed number
of inputs (`law_ninputs`), a flat parameter vector of fixed length (`law_nparams`), a
value `law_value(law, x::Tuple, theta)` and a parameter pullback
`law_pullback!(gtheta, law, x, theta, s)`. The parameters live outside the law object,
so the same object serves every parameter value. `law_init(law; rng)` returns an
initial parameter vector.

## `DenseNet`

`DenseNet(nin, hidden; activation=:tanh, output=:identity, shift, scale,
max_hidden_layers=4, max_width=64)` is a feed-forward network with scalar output.

- Hidden activations: `:tanh`, `:relu`, `:sigmoid`, `:softplus` or `:identity`.
- Output transform: `:identity`, `:exp` or `:softplus`.
- `shift`, `scale`: input normalisation `(x - shift) / scale`.
- The widths and activations are type parameters, so the law is an isbits value and its
  forward and reverse passes run inside the GPU kernels without heap allocation.
- `max_hidden_layers` and `max_width` are guards against kernel compile-time blow-up
  and can be raised explicitly.
- Its pullback is a handwritten reverse pass.

`ClassicalLaw(PowerLaw(...))` and `ClassicalLaw(CarreauYasuda(...))` put the existing
formulas in the same slot.

## `TinyMLP` and `LearnedViscosity`

`TinyMLP` is a smaller network type with tanh hidden layers.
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
ONNX reader (below) builds a `DenseNet`, and has neither a logarithm operator nor
a way to state the positive-weight constraint.

## Adapters

- `FVLawViscosity(law, theta, fields=(); eps=1e-3)` for the steady finite-volume Newton
  solver. The law inputs are `(γ̇, fields...)`: the shear rate, then prescribed cell
  fields or `FVStateTemperature()`, which reads the temperature unknown when the energy
  equation is active (see [Thermal coupling](../users/fv-thermal.md)).
- `LBMLawViscosity(law, theta; eps=1e-3, nu_scale=1, gamma_scale=1)` for the 2D and 3D
  lattice Boltzmann generalised-Newtonian steps. It takes one input, the shear rate;
  `nu_scale` and `gamma_scale` convert the law, written in its own units, to lattice
  units. The 3D step uses it in `run_gnf_channel_3d`, and in
  `run_gnf3d_periodic_steady` for the state used by the adjoint.

## Gradient entry points

Each returns the gradient with respect to every entry of `theta` from one adjoint
solve; the law enters only through `law_pullback!`.

- FV Newton 2D: `fv_steady_gradient(s, U, theta, obj; params=FVLawParameters(n), ws)`.
  One transposed solve with the Newton factors, refactorised once at the converged
  state (symbolic analysis reused).
- LBM D2Q9: `gnf_steady_law_gradient(f, tau, gu; is_solid, closure, Fx)`. Steady
  fixed-point adjoint, matrix-free (`solver=:kstep` default, or `:gmres`).
- LBM D3Q19: `gnf3d_steady_law_gradient(f, tau, gu; is_solid, closure, F)`. The same,
  on the state of `run_gnf3d_periodic_steady`.

## Load a network from ONNX

`load_onnx_law(path; kw...)` reads an ONNX file and returns `(law::DenseNet, theta)`,
ready for `FVLawViscosity` or, for a one-input network, `LBMLawViscosity`. The reader is
a package extension (`ext/KrakeNNONNXExt.jl`) that loads only when ProtoBuf.jl, a weak
dependency, is loaded.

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

## Docstrings

```@docs
AbstractScalarLaw
ClassicalLaw
DenseNet
TinyMLP
LearnedViscosity
law_init
law_nparams
law_ninputs
law_value
FVLawViscosity
FVLawParameters
FVStateTemperature
FVStateScalar
FVGrid2D
fv_pressure_pins!
FVNewtonianViscosity
FVImmersedBoundary2D
FVEnergy
FVSlipWalls
fv_steady_problem
fv_adapt
FVSteadyProblem2D
LBMLawViscosity
load_onnx_law
gnf_steady_law_gradient
gnf3d_steady_law_gradient
FVGNFViscosity
law_pullback!
gnf_law_gradient
gnf3d_linearise
gnf3d_adjoint_solve
gnf3d_law_gradient
gnf3d_cell_update
FVCircleWall
FVImmersedClosure
FVImmersedSection3D
FVPolygonSection2D
FVProfileWall
FVSlipLaw
fv_flow_force
fv_force_secant
fv_immersed_boundary
fv_immersed_mean_velocity
fv_immersed_polygon
fv_immersed_section_3d
fv_immersed_wall_heat
fv_immersed_walls
```
