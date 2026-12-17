# Steady Shape Sensitivity (AD)

This page checks two shape derivatives of a steady lattice Boltzmann flow: the drag of a
confined cylinder with respect to its radius, `dCd/dR`, and the hot-wall Nusselt number
of a heated cavity with respect to the wall position, `dNu/dL`. How to compute them:
[Drag and heat-transfer sensitivity to a shape](../../examples/shape_sensitivity.md).

**Reference**: central finite differences of KrakeNN's own converged forward solve, and
the analytic Poiseuille law `Q ∝ H³` for the geometry chain.

**Setup**:

- Cylinder: D2Q9 TRT with interpolated bounce-back walls, 48×16 nodes, parabolic inlet,
  pressure outlet.
- Cavity: D2Q9 coupled Boussinesq flow and temperature, N = 16, Ra = 1e3, Pr = 0.71.
- CPU Float64 only, Enzyme for the one-step reverse products.
- Values from `test/ad/test_ad_sensitivity.jl`.

| Check | Quantity | Agreement | Test gate |
|---|---|---|---|
| Confined cylinder | dCd/dR vs central FD | 3.0e-3 | < 1e-2 |
| Convection cavity | dNu/dL vs central FD | 2.0e-3 | < 2e-2 |
| Conduction cavity | geometry chain vs analytic | 7.3e-15 | analytic anchor |
| Coupled one-step product | VJP vs finite differences | 5.7e-11 | relative |

**Verdict**: both derivatives agree with finite differences of the converged flow to a
few parts in a thousand, inside their gates. They are derivatives of the CPU
differentiable copy of the operator, checked against the production kernels.

A viscoelastic variant (polymer drag) is on
[Shape sensitivity, viscoelastic](ad-shape-sensitivity-viscoelastic.md).

## Julia Example

The Julia and `.krk` code is on [Drag and heat-transfer sensitivity to a shape](../../examples/shape_sensitivity.md).

::: details How this is tested

**What is differentiated.** The result is a derivative of KrakeNN's own discrete
operator at a residual-converged steady state, not a transient tape. The forward solve
converges `f* = G(f*, R)`; the adjoint solves `(I - dG/df)^T λ = dJ/df` with one-step
reverse-mode vector-Jacobian products (VJP). Each VJP re-linearises the same LBM step at
`f*`, so memory does not grow with the number of forward steps. Richardson iteration is
tried first; GMRES on the same matrix-free operator when the contraction is too slow.

**Shape chain.** The radius enters through the cut-link geometry, `R -> q_wall(R) -> {G, J}`,
with the Boolean `is_solid` mask fixed inside one smooth cut-set interval. KrakeNN does
not differentiate the ray–circle precompute; it contracts Enzyme cotangents with the
analytic `dq_wall_dR_cylinder`:

```text
dCd/dR = <dCd/dq_wall, dq_wall/dR> - Cd/R + <d(lambda^T G)/dq_wall, dq_wall/dR>
```

`-Cd/R` is the direct derivative of the drag normalisation `D = 2R`. Read the gradient
as the smooth-piece derivative: if `R` changes the set of cut links, `Cd(R)` can kink.

**CPU differentiable path, GPU production.** Enzyme is a weak dependency: `using Enzyme`
activates `ext/KrakeNNADExt.jl`, which supplies the reverse passes; without it the API
raises a clear error. The AD steps in `src/ad/` are unfused plain-Julia copies of the
production operators (TRT/interpolated bounce-back plus MEI drag; the coupled Boussinesq
step plus hot-wall Nusselt sum). Permanent anti-drift checks compare the inline drag with
`compute_drag_libb_mei_2d`, the inline steady state with `run_cylinder_libb_2d`, the
inline Nusselt value with the thermal driver formula, and the AD Boussinesq step field
by field over 200 steps with the production fused cavity kernel
(`test/analytical/thermal_adiabatic_walls.jl`).

**Cylinder ladder** (testset `C3 cylinder radius sensitivity` and its predecessors):

| Rung | Check | Gate |
|---|---|---|
| C0 | one-step VJP against dense finite-difference Jacobian transpose | Enzyme VJP matches the discrete step |
| C1 | steady fixed-point adjoint on a Poiseuille/body-force case | adjoint solve and finite-difference derivative agree |
| C2 | geometry chain on planar Poiseuille flow rate | analytic anchor `Q ∝ H³` |
| C3 | confined-cylinder `dCd/dR` | central FD agreement `3.0e-3` (gate `< 1e-2`) |

RheoTool can compute a drag value for its own finite-volume operator but cannot
differentiate KrakeNN's cut-link operator with respect to `R`; the references are
therefore `Q ∝ H³` and finite differences of KrakeNN's forward solve.

**Thermal ladder** (testset `AD thermal (Nusselt)`). The forward solve converges the
coupled fixed point on `w = (f, g)` (flow and thermal distributions):
`w* = G(w*, L)`, `(I - dG/dw)^T λ = dNu/dw`. The coupling blocks are buoyancy `dG_f/dg`
(temperature drives the Guo body force) and advection `dG_g/df` (velocity drives the
thermal equilibrium); the adjoint is one coupled GMRES problem with a mass-gauge
augmentation for the singular `rho = 1` mode. With `q_hot` fixed, the east-wall cut
distance is implied by `L` and reaches both the flow bounce-back and the thermal
Dirichlet terms; `terms` splits the gradient into explicit Nusselt wall geometry,
implicit flow-wall and implicit thermal-wall geometry.

| Rung | Check | Gate |
|---|---|---|
| TC0 | coupled VJP on the stacked `(f, g)` state | relative agreement `5.7e-11` |
| TC1 | `dNu/dβ_g` adjoint check | finite-difference agreement `1.1e-5` |
| TC2 | conduction geometry chain | analytic `-alpha DeltaT/L^2` agreement `7.3e-15` |
| TC3 | convection cavity `dNu/dL` | central FD agreement `2.0e-3` (gate `< 2e-2`) |

The adiabatic walls of the AD step reflect the thermal populations specularly, as the
production kernels do; this halved `dNu/dL` at `N = 16` (6.93e-4, against 1.44e-3
before) while the finite-difference error stayed near 1.4e-6, so TC3 went from `1.0e-3`
to `2.0e-3`.

**Nusselt case, Julia and `.krk`:**

```julia
using KrakeNN
using Enzyme

result = steady_shape_sensitivity(;
    qoi=:nusselt, wrt=:wall_position,
    N=16, Ra=1e3, Pr=0.71, L=16.2, q_hot=0.5, q_cold=0.7,
    tol=1e-11, max_steps=450_000, gmres_tol=1e-10, adjoint_tol=1e-10,
    fd_check=true, fd_h=0.01,
)
result.gradient        # dNu/dL
result.terms           # explicit_qwall, flow_qwall, thermal_qwall pieces
```

```krk
Simulation sensitivity_cavity_nusselt D2Q9
Domain L = 1.0 x 1.0  N = 16 x 16

Define q_hot = 0.5
Define q_cold = 0.7
Define L = 16.2
Define tol = 1e-11
Define gmres_tol = 1e-10
Define adjoint_tol = 1e-10

Physics nu = 0.05 alpha = 0.07042253521126761 Pr = 0.71 Ra = 1e3
Module thermal

Boundary west  wall T = 1.0
Boundary east  wall T = 0.0
Boundary south wall
Boundary north wall

Run 450000 steps

Sensitivity { qoi = nusselt, wrt = wall_position }
```

**Caveats.**

- CPU Float64 only; `using Enzyme` is required before the call.
- Validated pairs: `qoi=:drag, wrt=:radius` and `qoi=:nusselt, wrt=:wall_position`.
- Avoid radius values where a cut link enters or leaves the mask when comparing with
  finite differences.
- The Nusselt path is the D2Q9 square differentially heated cavity; its `.krk` dispatch
  needs `Module thermal`, and `L` must keep the implied wall cut distances in `(0, 1]`.
- The example uses the small smoke geometry and `tol=1e-9`; the production default is
  `tol=1e-12`. `result.value` is an alias of `result.qoi_value`.
- Forward simulations run on the GPU production path; this page covers the separate
  differentiable path and its anti-drift checks.

:::
