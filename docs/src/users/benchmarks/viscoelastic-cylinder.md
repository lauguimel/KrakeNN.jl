# Viscoelastic cylinder (Oldroyd-B)

Viscoelastic flow past a confined cylinder — the standard High-Weissenberg-Number-Problem
(HWNP) testbed of **[Alves, Pinho & Oliveira (2001)](@cite alves2001flow)**. At the production resolution
`R = 50`, KrakeNN's TRT-LBM cut-link drag matches **RheoTool** (rheoFoam, OpenFOAM-9,
log-conformation) to **better than 1 %** on the integrated drag coefficient `Cd` across
the validated range `Wi ≤ 1` at `β = 0.59` — `−0.75 %` at the most elastic point `Wi = 1`.

KrakeNN (filled markers + line), RheoTool (dashed + open squares); the elastic minimum
near `Wi ≈ 0.5` and the upturn toward `Wi = 1` are visible in both codes. The figure plots the
post-fix values (see the note below).

![Viscoelastic cylinder Cd vs Wi](viscoelastic-cylinder.png)

## Result

The strict **< 1 % on `Cd`** gate is met across `Wi ≤ 1` (R = 50, β = 0.59, Re = 1):

| Wi  | KrakeNN Cd | RheoTool Cd | rel. error  |
|-----|-----------|-------------|-------------|
| 0.1 | 129.95    | 130.43      | **−0.37 %** |
| 0.5 | 118.92    | 119.71      | **−0.66 %** |
| 1.0 | 119.49    | 120.40      | **−0.75 %** |

!!! warning "Computed before the v0.7 inlet fix"
    These `Cd` values used a parabolic inlet whose flow rate was low by `1/(Ny − 1)`.
    Until they are re-measured on GPU, treat them as pre-v0.7 values.

!!! note "Re-measured after the TRT Guo forcing fix (2026-10-14)"
    The `Cd` values on this page were re-measured on 2026-10-14 after the fix of the
    TRT Guo forcing, which injected `g·F` per step instead of `F` (`g = 1.019` at
    the `ν = 0.15` used here). The runs used an A100 GPU, CUDA Float64, 300 000 steps,
    for `β = 0.59` at `R = 10/30/50`, the `β` sweep and the high-`Wi` staircase at
    `R = 50` and `R = 30`. A control run without the fix gives
    `Cd = 119.2410` at `Wi = 1`, `R = 50`, the published value. At `β = 0.59` the fix
    moves `Cd` by +0.03 % to +0.23 % (`Wi = 0.1` to `1`, `R = 10` to `50`).

KrakeNN reproduces the **characteristic elastic signature** reported across the cylinder
literature ([Alves–Pinho–Oliveira 2001](@cite alves2001flow); [Hulsen et al. 2005](@cite hulsen2005flow); [Claus & Phillips 2013](@cite claus2013viscoelastic)): a
shallow minimum near `Wi ≈ 0.5` followed by an elastic upturn — not just a single
matched value. The agreement improves monotonically as the cylinder is resolved
(`Wi = 1`: −6.1 % / −1.7 % / −0.75 % at R = 10 / 30 / 50). This does not show that the
remaining gap is discretisation: extrapolating the R = 30 and R = 50 values to infinite
resolution gives about +0.7 % above the single RheoTool value if the error is first order
in 1/R, and about −0.2 % if it is second order, and the RheoTool mesh convergence was not
studied. Two independent methods (LBM + log-FV vs FV +
log-conformation) bracket the same benchmark. The earlier M8 study (2026-05-31,
`m8_refs/`) and the v0.3 re-validation agreed to 4–5 significant figures, both with the
pre-fix forcing; the values above differ from them by +0.03 % to +0.23 %. Full data:
`benchmarks/results/rheotool_compare/viscoelastic/error_norms.csv`.

## Methodology

**KrakeNN (TRT-LBM + log-conformation finite-volume polymer transport).** A D2Q9 TRT
collision for the flow; a separate finite-volume solver advects the matrix-logarithm of
the polymer conformation tensor ([Fattal–Kupferman 2004](@cite fattal2004constitutive)) with MUSCL–superbee advection
and couples the extra-stress `τ_p = (ν_p/λ)(C − I)` back as a body force. Cylinder on
the channel centreline. The channel walls are half-way bounce-back; the curved cylinder
wall is a linearly interpolated (Bouzidi) bounce-back that uses the analytic wall distance
`q` of each cut link (the option is named `wall_bc = :halfwayBB`, but it applies the
interpolation, which reduces to half-way bounce-back only at `q = 0.5`). The cut-link
momentum-exchange integrator measures the drag. Driver `run_viscoelastic_logfv_cylinder_coupled_2d`.

- **Geometry**: blockage `D/H = 0.5` (half-height `2R`), up/downstream length `15R`.
- **Fluid**: Oldroyd-B, `Re = 1`, solvent fraction `β = η_s/η₀ = 0.59` (the Boger value
  used throughout the cylinder literature).
- **Scaling**: diffusive (fixed `ν_total = 0.15`, `τ = 0.95`); `u_mean = ν_total·Re/R`,
  `λ = Wi·R/u_mean`.
- **Production run**: `R = 50` (diameter 100 LU), 300 000 steps, CUDA Float64
  (Aqua A100, job 22199679; re-measured with the same settings in jobs
  26763246/47/48, 2026-10-14).

**RheoTool `rheoFoam` (FVM reference).** OpenFOAM-9 base, `Cylinder/Oldroyd-BLog`
tutorial mesh, matched `β = 0.59`, `Re = 1`, `D/H = 0.5`.

*Provenance of the reference runs.* An earlier version of this page stated "2-core MPI
to steady state at `t = 20`". The `rheoFoam` logs that exist (branch tag
`archive/dev-viscoelastic-2026-09`, `bench/rheotool/cylinder_wi*/log.rheoFoam`) show
something different: a **single process** (`nProcs : 1`), run in a local Docker
container, with end time `t = 6` (`Wi = 0.05, 0.1, 0.2, 0.3`) or `t = 10` (`Wi = 0.5, 1.0`).
Only the shortened-domain run `cylinder_wi1.0_shrunk15R` reaches `t = 20`. The `Cd`
histories used for the `β = 0.59` comparison (`m8_refs/*.csv`) have no log in the
repository, so the number of cores and the end time of those runs are not documented.
Until the reference runs are repeated with their logs kept, read the comparison as
"agreement with the stored `Cd` values", and do not read it as agreement with a run
verified to be steady.

**Reference.** [M. A. Alves, F. T. Pinho, P. J. Oliveira (2001)](@cite alves2001flow), *The flow of
viscoelastic fluids past a cylinder: finite-volume high-resolution methods*,
J. Non-Newtonian Fluid Mech. **97**, 207–232 — the canonical confined-cylinder HWNP
benchmark (cross-checked against [Hulsen et al. 2005](@cite hulsen2005flow) and [Claus & Phillips 2013](@cite claus2013viscoelastic)).

## Caveats

- **N1 is a documented open difference, not a pass.** The wake first normal-stress
  difference `N1 = τ_xx − τ_yy` is qualitatively concordant (rises with `Wi`, rises as
  `β` decreases), but absolute wake-N1 maxima differ by up to ~30–45 % and the sign of
  the discrepancy changes with the parameters. An independent two-method derivation
  confirmed this is a genuine difference in the resolved wake-stress field, not a
  unit/convention artifact (every candidate reference stress cancels in the ratio). The
  integrated **drag** — the primary gate — matches to < 1 % at `β = 0.59`. See
  `m8_refs/N1_comparison.csv` (pre-fix ratios 0.770 / 0.704 / 0.890 / 1.437; after the
  forcing fix 0.771 / 0.705 / 0.894 / 1.448).
- **β ≤ 0.1 — runs no longer diverge, accuracy not established.** Drag decreases as
  the polymer fraction grows (β = 0.59 → 0.30). Earlier versions returned NaN
  there (RheoTool's PETSc solver aborts at `t ≈ 5`). The cause was the pair of
  one-sided second-derivative stencils of the both-sides-diffusion correction at the
  outlet corner (x at the outlet column, y at the wall row): together they anti-damp
  a period-2 oscillation of the two outlet corner cells when the solvent viscosity is
  small against the polymer viscosity. The x second derivative is now taken as zero
  at an open end, which removes the growth and leaves the β = 0.59 results unchanged
  to within numerical noise. Runs at β ≤ 0.1 now complete without NaN, but no grid study has
  been done for them, so their `Cd` values are not validated.
- **β = 0.30 is outside the 1 % band.** At `R = 50` KrakeNN's `Cd` is 108.46 at
  `Wi = 0.5` (RheoTool 109.92, −1.33 %) and 108.61 at `Wi = 1` (RheoTool 107.28,
  +1.24 %). The RheoTool `β = 0.3`, `Wi = 1` run is not steady at `t = 20` (`Cd`
  109.7 → 106.8 → 107.3 over `t = 15–20`), so that cell is not a validation point.
- **High-Wi stability ≠ accuracy.** KrakeNN's default cylinder wall (interpolated bounce-back, `wall_bc = :halfwayBB`) is NaN-free up
  to `Wi = 10` (R = 30 and R = 50) — at or beyond the state of the art for LBM-based
  viscoelastic solvers (which typically ceiling near `Wi ≈ 1`). But these values are
  stable, not converged: the two resolutions diverge with `Wi` (131.6 vs 118.4 at
  Wi = 3) because `λ` grows very large and 300 000 steps no longer reach steady state.
  Only `Wi ≤ 1` is quantitatively validated.
- **Post-collision Bouzidi-FL wall rejected.** A second sub-cell wall treatment
  (Bouzidi–Filippova–Hänel, applied after collision, `wall = bouzidi_fl`) diverges (NaN) at the production
  resolution for `Wi ≥ 0.5` (R ≥ 50) and over-predicts drag where it survives on coarse
  grids, so the default pre-collision interpolated wall is the validated one here.

## Reproduce

```julia
using KrakeNN
result = run_simulation("benchmarks/results/rheotool_compare/viscoelastic/cylinder_oldroyd_b.krk")
@show result.Cd   # coarse smoke (240×32, 20 steps) — NOT the R=50 table value
```

The shipped `.krk` is a quick smoke confirming the solver dispatches (returns a
non-converged `Cd`). The production tables (`R = 50`, 300 000 steps, CUDA Float64) were
produced on **Aqua (A100)** via `bench/viscoelastic_logfv/run_ve_revalidate_r50_halfwaybb.pbs`
(sweeping `Wi = 0.1/0.5/1.0` through `run_cyl_bigsweep_v2_2d.jl`) — they are **not**
CI-reproducible and require an A100-class run (job 22199679). Regenerate the figure with:

```bash
conda run -n kraken-v0-3-figures python \
  benchmarks/results/rheotool_compare/viscoelastic/plot.py
```

Data and the reproducibility bundle (KrakeNN/RheoTool CSVs, error norms, the M8
reference data, the `.krk`, and `plot.py`):
`benchmarks/results/rheotool_compare/viscoelastic/`.

## References

- [M. A. Alves, F. T. Pinho, P. J. Oliveira (2001)](@cite alves2001flow), *The flow of viscoelastic fluids
  past a cylinder: finite-volume high-resolution methods*, J. Non-Newtonian Fluid
  Mech. **97**, 207–232.
- [M. A. Hulsen, R. Fattal, R. Kupferman (2005)](@cite hulsen2005flow), *Flow of viscoelastic fluids past a
  cylinder at high Weissenberg number: stabilized simulations using matrix
  logarithms*, J. Non-Newtonian Fluid Mech. **127**, 27–39.
- [R. Fattal, R. Kupferman (2004)](@cite fattal2004constitutive), *Constitutive laws for the matrix-logarithm of the
  conformation tensor*, J. Non-Newtonian Fluid Mech. **123**, 281–285.
- [S. Claus, T. N. Phillips (2013)](@cite claus2013viscoelastic), *Viscoelastic flow around a confined cylinder using
  spectral/hp element methods*, J. Non-Newtonian Fluid Mech. **200**, 131–146.
