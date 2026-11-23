# The network slot

**What it is for.** A term of the equations can be a formula or a neural network. The
viscosity law is the term every solver accepts. This page lists the terms, shows where
the viscosity law enters each solver and how its parameters get a gradient. How to build and train a network is on
[Networks as laws](../users/networks-as-laws.md).

```@raw html
<div align="center">
  <img src="../assets/figures/methods/law-slot.svg" alt="A law nu = f(shear rate, T; theta), formula or network, gives the viscosity at every FV face or LBM node; the solver computes the steady flow; the adjoint returns one cotangent per face or node, which law_pullback! turns into the gradient for every weight." width="100%"/>
</div>
```

## One interface for every law

Every law, classical or neural, is an `AbstractScalarLaw`. The solver only calls two
functions:

- `law_value(law, x, θ)`: the viscosity for the local inputs `x` (the shear rate, and
  the temperature when asked) and the parameters `θ`;
- `law_pullback!(gθ, law, x, θ, s)`: adds `s · ∂value/∂θ` to `gθ`. Networks have a
  hand-written reverse pass; small formulas use dual numbers.

The parameters `θ` live in a flat vector outside the law, so one law object serves every
parameter value. Available laws: `ClassicalLaw` (formulas such as Carreau–Yasuda),
`DenseNet`, `TinyMLP`, `LearnedViscosity`, and networks read from an ONNX file with
`load_onnx_law` (after `using ProtoBuf`).

## Which terms can be a network

| Term | Solver |
|---|---|
| Viscosity | FV 2D and 3D, LBM 2D and 3D |
| Viscous heating (the viscosity network again) | FV 2D, with temperature |
| Second normal stress coefficient | FV 3D |
| Relaxation term of a viscoelastic fluid | FV 3D |

All four are in development; the last two are tested but not yet merged into the
shared code.

Other terms of the finite-volume solver:

- **Any input built from the parameters.** The FV gradient runs the residual kernel on
  dual numbers ([Gradients](gradients.md)), so any problem input written as a function
  of `θ` gets a gradient. `FVProblemMap(f, n)` takes such a function `f(problem, θ)`:
  a network giving a body-force field or a wall-velocity profile fits there. No test
  does this with a network yet.
- **Wall slip.** The shipped slip law is a formula (`FVNavierSlip`). The slip-law
  interface (`FVSlipLaw`) accepts a law written by the user; no network slip law is
  shipped.

The lattice Boltzmann solvers take a network for the viscosity only.

## Where the viscosity law enters

- **Finite volumes**: `FVLawViscosity(law, θ, fields)` sets the viscosity at every
  cell face, from the face shear rate plus optional inputs: fixed maps given per cell
  (a concentration, say) or the temperature (`FVStateTemperature()`). 2D and 3D. See [Cells and residual](fv-concepts.md).
- **Lattice Boltzmann**: `LBMLawViscosity(law, θ)` sets the viscosity at every node
  from the local strain rate, for one-input laws. 2D and 3D. With the same law, `θ` and
  regularisation, both solvers evaluate the same function of the shear rate.

## How the weights get a gradient

The [adjoint](gradients.md) returns how the misfit depends on the viscosity at each face
(FV) or node (LBM): one number `s` per location. The gradient for the weights is the sum
over locations of `law_pullback!` with that `s`. One adjoint solve plus one pass of
pullbacks gives the gradient for every weight, whatever the network size. In the FV
solver this is `law_gradient = :contraction`, the default.

## Limits

- A law returns one scalar. In the LBM solver the only network term is the viscosity,
  with one input, the shear rate.
- Steady flows only for gradients.
- A `.krk` file cannot select a network; laws are set from Julia.

Worked case: [Viscosity law from PIV (3D duct)](../examples/nn_piv_viscosity_3d.md).

```@raw html
<details><summary>How this is tested</summary>
```

`test/analytical/incns_fv_law_test.jl`, `test/analytical/incns_fv_law_contraction_test.jl`,
`test/analytical/incns_fv_densenet_test.jl` (FV), `test/analytical/lbm_law_test.jl`,
`test/analytical/lbm3d_law_test.jl` (LBM), `test/analytical/nn_law_gpu.jl` (GPU).

```@raw html
</details>
```
