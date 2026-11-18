# Viscoelastic cylinder (Oldroyd-B)

This page checks the drag on a cylinder in a channel, for an Oldroyd-B fluid, against
the RheoTool solver. The case itself is set up in the
[viscoelastic cylinder example](../tutorials/viscoelastic-cylinder.md).

**Reference**: RheoTool `rheoFoam` (finite volumes, log-conformation) on its
`Cylinder/Oldroyd-BLog` mesh; benchmark geometry of [alves2001flow](@cite).

**Setup**:
- Cylinder radius `R = 50` cells, blockage `D/H = 0.5`, `15R` upstream and downstream.
- `Re = 1`, solvent fraction `β = 0.59`, `Wi = 0.1` to `1`.
- Lattice Boltzmann flow (TRT collision) coupled to a finite-volume log-conformation
  polymer solver; interpolated bounce-back on the cylinder.
- 300 000 steps, CUDA Float64, one A100 GPU.

![Viscoelastic cylinder Cd vs Wi](viscoelastic-cylinder.png)

KrakeNN: filled markers and line. RheoTool: dashed line and open squares.

| Wi  | KrakeNN Cd | RheoTool Cd | Difference |
|-----|-----------|-------------|-------------|
| 0.1 | 129.95    | 130.43      | −0.37 %     |
| 0.5 | 118.92    | 119.71      | −0.66 %     |
| 1.0 | 119.49    | 120.40      | −0.75 %     |

**Verdict**: the drag agrees with RheoTool to within 1 % for `Wi ≤ 1` at `β = 0.59`,
and the curve shows the minimum near `Wi ≈ 0.5` and the rise after it, as in
[alves2001flow](@cite), [hulsen2005flow](@cite) and [claus2013viscoelastic](@cite).
Larger `Wi`, other `β` and the wake stress `N1` are not validated (details below).

::: details How this is tested

**Inlet.** These `Cd` values used a parabolic inlet whose flow rate was low by
`1/(Ny − 1)`; the inlet has been corrected since. Until the values are measured again
on GPU, read them as values from before that correction.

**Forcing correction.** The values were measured after a correction of the TRT body
force, which injected `g·F` per step instead of `F` (`g = 1.019` at the `ν = 0.15` used
here). A control run without the correction gives `Cd = 119.2410` at `Wi = 1`,
`R = 50`. At `β = 0.59` the correction moves `Cd` by +0.03 % to +0.23 % (`Wi = 0.1` to
`1`, `R = 10` to `50`).

**Resolution.** The agreement improves as the cylinder is resolved (`Wi = 1`: −6.1 % /
−1.7 % / −0.75 % at `R = 10 / 30 / 50`). This does not show that the remaining gap is
discretisation: extrapolating `R = 30` and `R = 50` gives about +0.7 % above the
RheoTool value if the error is first order in `1/R`, and about −0.2 % if it is second
order; the RheoTool mesh convergence was not studied.

**KrakeNN method.** A D2Q9 TRT (two-relaxation-time) collision for the flow; a separate
finite-volume solver advects the matrix logarithm of the conformation tensor
([fattal2004constitutive](@cite)) with MUSCL–superbee advection and returns the polymer
stress `τ_p = (ν_p/λ)(C − I)` as a body force. Channel walls: half-way bounce-back.
Cylinder wall: linearly interpolated (Bouzidi) bounce-back with the analytic wall
distance of each cut link (option `wall_bc = :halfwayBB`, which reduces to half-way
bounce-back only when the wall sits half-way between nodes). Drag: momentum exchange
on the cut links. Driver `run_viscoelastic_logfv_cylinder_coupled_2d`. Diffusive
scaling: `ν_total = 0.15`, `τ = 0.95`, `u_mean = ν_total·Re/R`, `λ = Wi·R/u_mean`.

**Reference runs.** RheoTool `rheoFoam`, OpenFOAM-9 base, matched `β`, `Re` and `D/H`.
The stored `rheoFoam` logs show a single process, end time `t = 6` (`Wi = 0.05` to
`0.3`) or `t = 10` (`Wi = 0.5, 1.0`); only a shortened-domain `Wi = 1` run reaches
`t = 20`. The `Cd` histories used for `β = 0.59` (`m8_refs/*.csv`) have no log, so
their core count and end time are not documented. Read the comparison as agreement
with the stored `Cd` values, not with a run verified to be steady.

**Solvent fraction.** At `β = 0.30`, `R = 50`: `Cd = 108.46` at `Wi = 0.5` (RheoTool
109.92, −1.33 %) and 108.61 at `Wi = 1` (RheoTool 107.28, +1.24 %), outside the 1 %
band. The RheoTool `β = 0.3`, `Wi = 1` run is not steady at `t = 20` (`Cd` 109.7 →
106.8 → 107.3 over `t = 15–20`), so that cell is not a validation point. At `β ≤ 0.1`
RheoTool aborts near `t ≈ 5`. KrakeNN used to return NaN there: two one-sided
second-derivative stencils at the outlet corner anti-damped a period-2 oscillation
when the solvent viscosity is small. The streamwise second derivative is now zero at
an open end; `β = 0.59` results are unchanged within numerical noise. Runs at
`β ≤ 0.1` now finish, but no grid study exists, so their `Cd` is not validated.

**High Wi.** Runs stay finite up to `Wi = 10` at `R = 30` and `R = 50`, but the two
resolutions diverge as `Wi` grows (131.6 vs 118.4 at `Wi = 3`): `λ` becomes large and
300 000 steps no longer reach a steady state. Only `Wi ≤ 1` is validated.

**Wake stress `N1`.** `N1 = τ_xx − τ_yy` in the wake follows RheoTool qualitatively (it
grows with `Wi` and as `β` decreases), but the wake maxima differ by up to about
30–45 %, with a sign that changes with the parameters. A two-method derivation shows
it is a real difference in the resolved wake stress, not a units convention. Ratios in
`m8_refs/N1_comparison.csv`: 0.770 / 0.704 / 0.890 / 1.437 before the forcing
correction, 0.771 / 0.705 / 0.894 / 1.448 after.

**Rejected wall.** A Bouzidi–Filippova–Hänel wall applied after collision
(`wall = bouzidi_fl`) diverges at `R ≥ 50` for `Wi ≥ 0.5` and over-predicts drag on
coarse grids; the default interpolated wall applied before collision is the one
validated here.

**Reproduce.** The coarse smoke (240×32, `R = 8`, 20 steps) checks that the solver
runs; it does not give the table values:

```julia
using KrakeNN
result = run_simulation("benchmarks/results/rheotool_compare/viscoelastic/cylinder_oldroyd_b.krk")
@show result.Cd
```

The table (`R = 50`, 300 000 steps, CUDA Float64) needs an A100-class GPU:
`bench/viscoelastic_logfv/run_ve_revalidate_r50_halfwaybb.pbs` sweeps `Wi = 0.1/0.5/1.0`
through `run_cyl_bigsweep_v2_2d.jl`. It is not run in CI. Figure:

```bash
conda run -n kraken-v0-3-figures python \
  benchmarks/results/rheotool_compare/viscoelastic/plot.py
```

Data, error norms, reference data, the `.krk` and `plot.py`:
`benchmarks/results/rheotool_compare/viscoelastic/` (`error_norms.csv`).
:::
