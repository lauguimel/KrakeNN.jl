# Viscoelastic Poiseuille — FVFD log-conformation (3D)

This page checks the 3D finite-volume transport of the polymer conformation against the
exact Oldroyd-B channel profile, and compares it with the lattice Boltzmann transport on
the same case.

**Reference**: the exact shear conformation `C_xy = λ·γ̇(y)`, built from the velocity
shear measured in the run, so a smeared `C_xy` cannot pass by self-consistency.

**Setup**:

- Planar channel driven by a body force, periodic in `x` and `z`, no-slip walls in `y`.
- Oldroyd-B fluid, solvent fraction `β = 0.5`, wall Weissenberg number `Wi_wall = 0.5`
  held fixed across resolutions.
- Conformation advected as its matrix logarithm `log C`
  ([Fattal–Kupferman 2004](@cite fattal2004constitutive)) by a finite-volume scheme;
  `N_y = 32, 64, 128` cells across the gap.
- GPU H100, CUDA Float64.

![FVFD-3D viscoelastic Poiseuille convergence](ve3d-poiseuille-convergence.png)

Left: near-wall shear-conformation error against `N_y`. The finite-volume path (filled
blue) stays at round-off; the lattice Boltzmann path (dashed red) sits at a flat 25.9 %.
Right: peak velocity over the analytic parabola.

| `N_y` | near-wall `\|C_xy − C_xy^ref\|` | `u_peak / u_parabola` | NaN-free |
|-------|--------------------------------|-----------------------|----------|
| 32    | 3.9 × 10⁻¹⁵                     | 0.99914               | ✓        |
| 64    | 8.3 × 10⁻⁹                      | 0.99979               | ✓        |
| 128   | 1.9 × 10⁻⁷                      | 1.00009               | ✓        |

**Verdict**: the finite-volume transport reproduces the near-wall conformation within
4 × 10⁻⁷ relative and the peak velocity within 0.09 %. The lattice Boltzmann conformation
transport on the identical `N_y = 32` case is 25.9 % off near the wall and overshoots the
peak velocity by about 13 %: its error comes from a numerical diffusion term and does not
shrink with refinement.

::: details How this is tested

### Why the lattice Boltzmann transport over-diffuses

The lattice Boltzmann convection–diffusion solver for the conformation tensor carries a
numerical diffusivity

```math
\kappa = c_s^2\,(\tau^{+} - \tfrac{1}{2}) = \tfrac{1}{6}
```

(at `τ⁺ = 1`), which adds a term `κ·∂²C/∂y²` to the conformation transport. Where `C(y)`
is curved, strongest at the wall, this term smears the profile, flattens the near-wall
conformation and feeds a too-large polymer stress back into the momentum equation (hence
the velocity overshoot). The finite-volume log-conformation path has no such term: it
advects `Ψ = log C` with a flux-limited MUSCL–superbee scheme and reconstructs `C = exp Ψ`,
which keeps `C` positive-definite and the near-wall curvature sharp.

### Methodology

**KrakeNN (FVFD log-conformation, 3D).** Planar Poiseuille driven by a constant body force
`Fx`, periodic in `x`/`z`, no-slip walls in `y`. The conformation is advected as `log C` by
a finite-volume solver (MUSCL–superbee, adaptive sub-stepping) and the extra stress
`τ_p = (ν_p/λ)(C − I)` couples back to the momentum solver. Driver
`run_viscoelastic_fvfd_poiseuille_3d`.

- **Fluid**: Oldroyd-B, `β = ν_s/ν_total = 0.5`, `ν_total = 0.1`.
- **Forcing**: `Fx = 1.5 × 10⁻⁵`; `Wi_wall = λ·γ̇_wall = 0.5` (`λ` recomputed per `N_y`).
- **Mesh**: `N_x × N_y × N_z = 6 × {32,64,128} × 6`, 40 000 steps to steady state.
- **Run**: GPU H100, CUDA Float64.

The finite-volume near-wall shear conformation error is at most 1.9 × 10⁻⁷ in absolute
value (3.9 × 10⁻⁷ relative) over the three resolutions. The peak velocity is within
0.086 %, 0.021 % and 0.0095 % of the analytic parabola at `N_y = 32, 64, 128`.

**Lattice Boltzmann reference.** The same physics solved with the diffusive lattice
Boltzmann conformation transport (`run_conformation_poiseuille_libb_3d`, `τ⁺ = 1`). Its
25.9 % near-wall error and `u_ratio ≈ 1.13` come from the test
`test/test_fvfd_poiseuille_payoff_3d.jl` at `N_y = 32`; the error ratio between the two
paths is about 10⁻¹⁴.

### Caveats

- This is a consistency check, not a comparison with another code. The comparison of the
  Oldroyd-B solver with RheoTool is on the [Viscoelastic cylinder](viscoelastic-cylinder.md)
  page.
- The 25.9 % of the lattice Boltzmann path is measured at `N_y = 32` only. It is a model
  term, not a truncation term, so it is drawn as a flat band rather than swept.

### Reproduce

The test runs the finite-volume Poiseuille driver against the lattice Boltzmann path at
`N_y = 32` on CPU, Float64:

```julia
# from the repo root
import Pkg; Pkg.test("KrakeNN"; test_args=["test_fvfd_poiseuille_payoff_3d.jl"])
```

The Oldroyd-B `.krk` presets (sphere, extensional, cylinder) are in
`benchmarks/krk/viscoelastic/`.

The GPU table (`N_y = 32/64/128`, CUDA Float64) was produced on an H100 with
`KRAKEN_VE3D_BACKEND=cuda`; it is not run in CI. Data and figure script:
`benchmarks/results/repro/ve3d/` (data: `ve3d_poiseuille_sweep.csv`). Regenerate the
figure with:

```bash
conda run -n kraken-v0-3-figures python \
  benchmarks/results/repro/ve3d/plot_ve3d_poiseuille_sweep.py
```

### References

- [R. Fattal, R. Kupferman (2004)](@cite fattal2004constitutive), *Constitutive laws for
  the matrix-logarithm of the conformation tensor*, J. Non-Newtonian Fluid Mech. **123**,
  281–285.
:::
