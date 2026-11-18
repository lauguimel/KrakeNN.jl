# Thermal natural convection

This page checks the heat flux through the hot wall of a square cavity heated on one
side and cooled on the other, computed by the thermal lattice Boltzmann solver, against
a published benchmark; it also records the onset check of Rayleigh–Bénard convection.

**Reference**: [de Vahl Davis](@cite devahldavis1983), hot-wall Nusselt number `Nu₀` at Pr = 0.71.

**Setup**:

- Square cavity, hot left wall (`T = 1`), cold right wall (`T = 0`), insulated top and
  bottom, all walls no-slip; gravity downward.
- Double-distribution lattice Boltzmann: one D2Q9 set of populations (9 velocities per
  node) for the flow, a second one for the temperature, coupled by a Boussinesq force.
- Rayleigh numbers 10³, 10⁴, 10⁵; driver `run_natural_convection_2d`.
- Cross-check: OpenFOAM `buoyantBoussinesqSimpleFoam` at Ra = 10³ and 10⁵.

![Nusselt number against Rayleigh number: de Vahl Davis (black markers), KrakeNN lattice Boltzmann (blue squares), OpenFOAM (orange triangles); the OpenFOAM point at Ra = 10⁴ is left out because it is not converged.](thermal-natural-convection-nu.png)

| Ra | Nu, KrakeNN | Nu₀, de Vahl Davis | Error |
|---|---|---|---|
| 10³ | 1.126 | 1.117 | +0.79 % |
| 10⁴ | 2.259 | 2.238 | +0.93 % |
| 10⁵ | 4.544 | 4.509 | +0.79 % |

These rows were measured before the thermal walls moved half a spacing outward and
before the insulated walls changed to a specular rule (v0.7). Re-run on CPU after
both changes, at N = 64: Nu = 1.1175 (+0.05 %) at Ra = 10³ and 2.2432 (+0.23 %) at
Ra = 10⁴. The larger meshes have not been re-run.

![Nusselt error against mesh size at Ra = 10⁵: the error falls monotonically and crosses 1 % near N = 384.](thermal-natural-convection-convergence.png)

**Verdict**: within 1 % of de Vahl Davis at every Rayleigh number, mid-plane velocity
extrema within 1 % too. The mesh needed grows with Ra (the thermal boundary layer
thins as Ra^(1/4)), and Ra = 10³ must run in Float64.

## Onset of convection

Rayleigh–Bénard convection (hot bottom, cold top, periodic sides; the
[Rayleigh–Bénard example](../../examples/08_rayleigh_benard.md)) is checked only for
its onset: below the critical `Ra ≈ 1708` the layer stays still, above it rolls
appear. No Nusselt number is compared with a reference for this case.

| Ra | Expected | Checked |
|---|---|---|
| 1000 | still layer, linear T | small vertical velocity |
| 5000 | convection rolls | vertical velocity ≥ 5× the Ra = 1000 one |

::: details How this is tested

**The case, step by step.** Fluid near the hot wall expands, rises, crosses the top,
cools at the cold wall and sinks: one convection cell. The Boussinesq force is
`F = β g (T − T₀)` (the code applies no density factor). The driver
`run_natural_convection_2d` is chosen automatically when the `thermal` module is
active.

![Differentially heated cavity boundary conditions: hot Dirichlet west wall (T = 1), cold Dirichlet east wall (T = 0), adiabatic north and south walls (∂ₙT = 0), all no-slip; gravity downward.](../tutorials/thermal-natural-convection-bc.svg)

**The `.krk` file.** `Module thermal` activates the temperature; hot and cold walls are
`wall` boundaries with a `T = ...` value, insulated walls are walls without `T`
(zero gradient by default). `Pr` and `Ra` in `Physics` set the regime; the driver
derives the thermal diffusivity and the Boussinesq force from them. Grammar: the
[KRK reference](../krk-reference.md).

```krk
# Differentially-heated square cavity (natural convection), Pr = 0.71
Simulation natural_convection D2Q9
Domain L = 1.0 x 1.0  N = 192 x 192
Physics nu = 0.02 Pr = 0.71 Ra = 1e3

Module thermal

Boundary west  wall T = 1.0     # hot
Boundary east  wall T = 0.0     # cold
Boundary south wall             # adiabatic (no T → zero-gradient)
Boundary north wall             # adiabatic

Run 270000 steps
Output vtk every 30000 [rho, ux, uy, T]
```

```julia
using KrakeNN
run_simulation("natural_convection.krk")
```

The run writes `output/*.vtr` snapshots carrying `T` with the velocity; colour by `T`
in ParaView to see the plume and the cell.

**Resolution and precision per Rayleigh number** (settings of the main table):

| Ra | Mesh | Backend | Steps to steady |
|---|---|---|---|
| 10³ | 192² | CPU F64 | 270 000 |
| 10⁴ | 320² | GPU F32 | 500 000 |
| 10⁵ | 384² | GPU F32 | 2 160 000 |

At Ra = 10³ the buoyancy force `β g ∝ 1/N³ ≈ 10⁻⁹` in grid units falls below the
Float32 resolution for `N ≥ 320` and the cell collapses toward conduction: use CPU
Float64 at low Ra and GPU Float32 for Ra ≥ 10⁴. Where both precisions work
(Ra = 10⁴ and 10⁵ at N = 128), Float32 on GPU and Float64 on CPU agree on Nu to
0.07–0.09 %. Full data: `benchmarks/results/repro/thermal/kraken_natconv_results.csv`.

**OpenFOAM cross-check.** It gives −0.56 % (Ra = 10³) and −0.60 % (Ra = 10⁵) against de
Vahl Davis. Setup: v2512, steady SIMPLE, laminar; Ra set by fixing `ν = 10⁻³`,
`α = ν/Pr`, `β ΔT = 1` and varying `g`; Nu from `snGrad(T)` on the hot patch; meshes
128² (Ra = 10³) and 192² (Ra = 10⁵). At Ra = 10⁴ it is not converged in the
iteration budget (Nu ≈ 1.55 after 6000 iterations, still drifting; about 15–20 k are
needed); it is flagged `_UNCONVERGED` in the CSV and left out of the plot.

**Wall position.** The hot and cold walls use the half-way anti-bounce-back rule: each
wall sits half a spacing outside the first (last) node, where the no-slip wall of the
flow sits, so the cavity width is `H = N` for flow, temperature and Rayleigh number.
`Nu` is the hot-wall average of the second-order one-sided gradient
`∂T/∂n = (−8 T_w + 9 T_1 − T_2) / (3 Δx)` over all rows `1 … N`. The insulated walls
reflect the thermal populations specularly: no heat flux through the wall, flux along
it kept (see the [thermal theory page](../../theory/08_thermal_ddf.md)).

Re-measured on CPU Float64 with `run_natural_convection_2d`, `ν = 0.05`, `Pr = 0.71`, run
to a steady `Nu`: at `N = 64`, 30 000 steps at Ra = 10³ and 60 000 at Ra = 10⁴ (doubling
the steps moves `Nu` by `2 × 10⁻⁶` and less than `10⁻⁷`); pure conduction at `N = 32`,
40 000 steps; `N = 96` rows 70 000 and 135 000 steps without a step-doubling check. The
middle column predates v0.7 (`Nu` over rows `2 … N − 1`, diagonal populations bounced
back at the insulated walls).

| Case | N | On-node walls | Half-way, before v0.7 | v0.7 | Reference |
|---|---|---|---|---|---|
| Ra = 0 | 32 | 1.0351 | 1.0000049 | 1 (`Nu − 1 = 1.2 × 10⁻¹²`) | 1 |
| Ra = 10³ | 64 | 1.1423 (+2.26 %) | 1.1185 (+0.13 %) | 1.1175 (+0.05 %) | 1.117 |
| Ra = 10⁴ | 64 | 2.3585 (+5.39 %) | 2.2535 (+0.69 %) | 2.2432 (+0.23 %) | 2.238 |
| Ra = 10³ | 96 | not measured | 1.1183 (+0.12 %) | 1.1177 (+0.06 %) | 1.117 |
| Ra = 10⁴ | 96 | not measured | 2.2509 (+0.58 %) | 2.2440 (+0.27 %) | 2.238 |

With the walls on the nodes, the thermal cavity was one spacing narrower than the flow
cavity, an error of order `1/N` on `Nu`; moving the walls removes it. The v0.7 change
lowers `Nu` by 0.09 % (Ra = 10³) and 0.46 % (Ra = 10⁴) at `N = 64`. At Ra = 10³ the
hot-wall `Nu` on `N = 16, 32, 64` (1.11379, 1.11677, 1.11753) converges with an observed
order of 1.97. In pure conduction the linear profile holds on every row and `Nu = 1` to
round-off: largest deviation `6.9 × 10⁻¹⁴` at `N = 16`, `2.5 × 10⁻¹³` at `N = 32` in 2D,
`3.1 × 10⁻¹⁵` for the 3D box at `N = 12`. Before v0.7, bouncing the diagonal populations
back at the insulated walls bent the profile near them (row 1 off by `2 × 10⁻³` at
`N = 16`).

**Reference values.** de Vahl Davis, Table V: hot-wall `Nu₀ = 1.117 / 2.238 / 4.509` at
Ra = 10³ / 10⁴ / 10⁵ (his cavity average is 1.118 / 2.243 / 4.519). KrakeNN computes a
hot-wall mean, so this page compares with `Nu₀`.

**3D cubic cavity (preliminary).** The same method in 3D (D3Q19 flow and temperature,
driver `run_natural_convection_3d`), referenced to [Tric *et al.*](@cite tric2000first)
and [Fusegi *et al.*](@cite fusegi1991numerical). One exploratory run at 96³ (GPU F32),
made with the former on-node walls, gives Nu errors of +1.45 % / +3.36 % / +6.29 % at
Ra = 10³ / 10⁴ / 10⁵ against Tric
(`benchmarks/results/repro/thermal/kraken_natconv_3d_results.csv`). No mesh ladder or
precision cross-check is reproducible from the repository yet; reaching 2 % at
Ra = 10⁵ is expected to need N ≥ 128. The 3D driver runs and is smoke-tested only.

**Rayleigh–Bénard onset.** `run_rayleigh_benard_2d` on 64 × 16 nodes, Ra = 1000 for
10 000 steps and Ra = 5000 for 20 000 steps; the test asserts that the largest vertical
velocity at Ra = 5000 exceeds five times the one at Ra = 1000, and no NaN in either
temperature field. For a supercritical layer at Ra = 10⁴ the expected Nusselt number is
about 2.5; it is not computed or checked.

**Tests.**

- [`test/test_thermal.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/main/test/test_thermal.jl):
  testset "Natural convection cavity" (N = 64, Ra = 10³, 30 000 steps, Nu within 0.5 % of
  1.118), "Rayleigh-Bénard onset", pure conduction in the cavity drivers.
- [`test/analytical/thermal_adiabatic_walls.jl`](https://github.com/lauguimel/KrakeNN.jl/blob/main/test/analytical/thermal_adiabatic_walls.jl):
  specular insulated walls, conduction to round-off, the order 1.97 above.

**Reproduce.**

```julia
using KrakeNN
run_simulation("examples/natural_convection.krk")      # differentially heated cavity
run_simulation("examples/rayleigh_benard.krk")          # Rayleigh–Bénard, qualitative
run_simulation("examples/natural_convection_3d.krk")    # cubic 3D cavity
```

The presets set `ν`, `Pr`, `Ra`, the thermal module and the walls; set the backend and
resolution from the table above to reproduce a given row. Plots:
`bench/scratch/plot_thermal_natconv.jl` (CairoMakie, `--project=docs`).

References: [de Vahl Davis](@cite devahldavis1983), [Tric *et al.*](@cite tric2000first),
[Fusegi *et al.*](@cite fusegi1991numerical).
:::
