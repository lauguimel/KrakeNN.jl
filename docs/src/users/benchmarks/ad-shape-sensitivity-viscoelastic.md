# Steady Shape Sensitivity — Viscoelastic (AD)

This page checks the derivative of the polymer drag on a confined Oldroyd-B cylinder
with respect to its radius, `d(Cd_polymer)/dR`. It extends the Newtonian
[shape sensitivity](ad-shape-sensitivity.md); how to call it is on
[Drag and heat-transfer sensitivity to a shape](../../examples/shape_sensitivity.md)
(same function, `qoi=:polymer_drag`).

**Reference**: central finite difference of KrakeNN's own converged forward solve, with
the geometry rebuilt at `R ± h` and the cut-link topology checked unchanged.

**Setup**:

- D2Q9 flow coupled to a log-conformation polymer stress, 32×32 nodes, R = 8.130.
- Wi = 0.5, β = 0.5, velocity inlet, pressure outlet.
- CPU Float64 only, Enzyme for the reverse products.
- Forward converged to `fwd_tol = 1e-13`.

| Check | Quantity | Agreement | Target |
|---|---|---|---|
| Confined cylinder | d(Cd_polymer)/dR vs central FD | 0.63 % | < 1 % |
| Same, forward at 1e-11 | d(Cd_polymer)/dR vs central FD | 53.3 % | (shows the tolerance trap) |

**Verdict**: the adjoint derivative agrees with finite differences to 0.63 % when the
forward is converged to 1e-13. The net derivative is a near cancellation of two large
terms, so a looser forward tolerance spoils the finite-difference reference. Validated
for Wi ≤ 1 and β ≥ 0.5.

::: details How this is tested

**What is differentiated.** A derivative of KrakeNN's own discrete log-conformation
operator at a residual-converged steady state, not a transient tape. The forward
converges the coupled fixed point on `w = (f, psi)` (D2Q9 distribution and
log-conformation tensor), `w* = G(w*, R)`; the adjoint solves the open-boundary system
`(I - dG/dw)^T λ = dJ/dw` with one-step reverse-mode vector-Jacobian products (VJP),
each re-linearising the coupled step at `w*` (memory independent of the number of
forward steps). The quantity `J = Fx_polymer` is differentiated with respect to the
`psi` block, since `tau_p = (nu_p/Wi)(C - I)` is recovered from the log-conformation at
the cut points.

**Shape chain.** `R -> { geom(R), q_wall(R) } -> { G, J }`, with `is_solid` fixed inside
one smooth cut-set interval: `dJ/dR = (∂J/∂R)|geom + λ^T (dG/dR)`. The explicit term is
the only finite difference in the gradient (central difference of the quantity over the
geometry at frozen `w*`). The state-response term contracts `λ` with the analytic
`dG/dR`, built from `d(geom)/dR` and `dq_wall/dR` through one forward JVP of the coupled
step. `dG/dR` must be exact because the net derivative is a catastrophic cancellation; a
finite-differenced `dG/dR` would inject truncation noise.

**CPU differentiable path.** The AD steps in `src/ad/ad_ve_*.jl` are unfused plain-Julia
copies of the production viscoelastic coupled step: pull-stream plus interpolated
bounce-back cut links plus TRT-Guo collision for `f`; the embedded finite-volume
log-conformation advection, constitutive substeps and polymer-force divergence for
`psi`; the west-velocity / east-pressure Zou–He rebuild. A permanent anti-drift check
compares the inline polymer drag with `compute_polymeric_drag_2d` on the same
`(tau, q_wall)` to machine zero. Enzyme is a weak dependency; `using Enzyme` activates
`ext/KrakeNNADExt.jl` (`dJ/dw`, coupled `dG^T v`, the `dG/dR` forward JVP).

**Ladder.**

| Rung | Check | Gate |
|---|---|---|
| Coupled step | one-step coupled VJP on the stacked `(f, psi)` state | Enzyme VJP matches the discrete step |
| Fixed point | steady fixed-point adjoint on the coupled map | adjoint solve and finite-difference derivative agree |
| Geometry contraction | per-channel `λ^T (dG/dR)` against frozen-solid finite difference | analytic geometry seed validated through the operator |
| Polymer drag | confined-cylinder `d(Cd_polymer)/dR` | central FD agreement `0.63%` |

The 0.63 % was re-measured after the TRT Guo forcing fix (0.42 % before). The tight
`fwd_tol=1e-13` is the default in `ad_ve_forward_solve` and in the API. A finite-volume
tool can give a polymer drag value but cannot differentiate KrakeNN's cut-link operator
with respect to `R`, so the reference is KrakeNN's own forward solve.

**Julia and `.krk`:**

```julia
using KrakeNN
using Enzyme

result = steady_shape_sensitivity(;
    qoi=:polymer_drag, wrt=:radius,
    Nx=32, Ny=32, radius=8.130, cx=16.350, cy=15.650,
    Wi=0.5, beta=0.5, nu_p=0.02, nu_s=0.08, Fx_body=2e-4,
    fwd_tol=1e-13, bc=:open, fd_check=false,
)
result.gradient        # d(Cd_polymer)/dR
result.terms           # explicit geometry + implicit state-response pieces
result.solver.gauge    # :ungauged for the open cylinder
```

`Wi` sets the relaxation time (`lambda = Wi`); the polymer stress prefactor is
`nu_p/Wi`; `nu_s` sets the TRT rates; `Fx_body` is the frozen driving force (inlet mean
by default). `examples/sensitivity_cylinder_polymer.krk` (needs `Module viscoelastic`,
D2Q9 and an `oldroyd_b` rheology block):

```krk
Simulation sensitivity_cylinder_polymer D2Q9
Domain L = 32 x 32  N = 32 x 32

Define R = 8.130
Define cx = 16.350
Define cy = 15.650
Define Wi = 0.5
Define beta = 0.5
Define Fx_body = 2e-4
Define samples = 16

Physics R = R Wi = Wi beta = beta cx = cx cy = cy Fx_body = Fx_body samples = samples
Rheology oldroyd_b { nu_s = 0.08 nu_p = 0.02 lambda = Wi }
Module viscoelastic

Obstacle cylinder wall(radius = R) { (x - cx)^2 + (y - cy)^2 <= R^2 }
Boundary west  velocity(ux = Fx_body, uy = 0)
Boundary east  pressure(rho = 1.0)
Boundary south wall
Boundary north wall

Run 60000 steps

Sensitivity { qoi = polymer_drag, wrt = radius }
```

Run with `run_simulation("examples/sensitivity_cylinder_polymer.krk")` after
`using Enzyme`.

**Caveats.**

- CPU Float64 only; forward simulations use the GPU production path.
- Validated pair `qoi=:polymer_drag, wrt=:radius`; any other pair throws `ArgumentError`.
- The forward must reach `fwd_tol=1e-13`; a looser floor silently spoils the
  finite-difference check (53.3 % at `1e-11`) even when the adjoint is correct.
- Smooth-piece derivative: avoid radii where a cut link or cut cell enters or leaves the
  mask when comparing with finite differences.
- The open inlet/outlet pins the `rho = 1` mass mode, so the adjoint is solved ungauged
  (`solver.gauge == :ungauged`); the mass-gauged path is for closed or periodic cases.
- Validated envelope `Wi ≤ 1`, `β ≥ 0.5`.

:::
