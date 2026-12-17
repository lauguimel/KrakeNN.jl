# Lid-Driven Cavity (Cartesian)

Centreline velocities of the 2D lid-driven cavity at Re = 100, 400 and 1000, compared
with the published reference and with OpenFOAM.

**Reference**: [Ghia, Ghia & Shin (1982)](@cite ghia1982high), Tables I (`u` along
x = 0.5) and II (`v` along y = 0.5); cross-check with OpenFOAM `icoFoam`.

**Setup**:

- Lattice Boltzmann, D2Q9, BGK collision; lid speed 0.1 (lattice units), ``\nu = u_\text{lid} N / \text{Re}``.
- Moving lid: Zou–He velocity condition; the three other walls: half-way bounce-back.
- Grids 128² (Re = 100) and 256² (Re = 400, 1000); run until the centreline changes by
  less than 1e-5 of its maximum.
- The case itself: [Lid-driven cavity example](../../examples/04_cavity_2d.md).

KrakeNN (solid), icoFoam (dashed), Ghia (markers); `u(y)` left, `v(x)` right.

![Cavity Re=100](cartesian-cavity-re100.png)

![Cavity Re=400](cartesian-cavity-re400.png)

![Cavity Re=1000](cartesian-cavity-re1000.png)

| Re   | KrakeNN rel-L2, u-centreline | icoFoam rel-L2 | Gate |
|------|------------------------------|----------------|------|
| 100  | 0.47 %                       | 0.49 %         | < 1 % |
| 400  | 0.41 %                       | 0.23 %         | < 1 % |
| 1000 | 1.05 %                       | 0.46 %         | < 1 % |

**Verdict**: within 1 % of Ghia at Re = 100 and 400; at Re = 1000 the error is
0.05 point above the gate, the resolution limit of D2Q9 at 256². OpenFOAM clears the
gate at every Re, which checks the reference and the comparison pipeline.

::: details How this is tested

**Why Re = 1000 is just above the gate.** A Couette test (exact linear solution, same
mix of boundary conditions) is exact to machine zero, so the collision order is not the
error (TRT gives the same result as BGK here): the residual is grid resolution.

**Wall-aware coordinates.** The moving lid is a Zou–He condition imposed *on* the node
row, while the other three walls are half-way bounce-back half a cell *outside* the last
node, so the cavity height along the lid axis is `H = (N − 0.5) Δ`. Profiles are mapped
with `axis_node_coords(N; lo=:bb, hi=:onnode)`. Hand-coding `yc = (j − 0.5)/N` misplaces
the lid by half a cell and adds a first-order error of 2–3 %.

**KrakeNN (LBM, D2Q9 BGK).** Diffusive scaling with `u_lid = 0.1`, `ν = u_lid · N / Re`
(0.128, 0.064, 0.0256), iterated to `max|Δu_centreline| / max|u| < 1e-5`; the runs need
about 25 500, 120 000 and 500 000 steps at Re = 100, 400, 1000. Backend GPU Float32; the
Re = 1000 case re-run on CPU Float64 matched to < 0.01 %, so the residual is resolution,
not single precision. The `.krk` file of the Re = 100 run is `examples/cavity.krk`.

**OpenFOAM `icoFoam` (finite-volume cross-check).** v2412 (local Docker), transient
solver to steady state on a uniform 128² `blockMesh`, `L = 1`, `U_lid = 1`, `ν = 1/Re`.

**Data.** `benchmarks/results/rheotool_compare/newtonian/error_norms.csv` (`L2_rel` and
`L2_absRMS` for every entry), with both solvers' CSVs, the `.krk`, and `plot.py`.

**Ghia data at Re = 100** (Table I and II of the reference), as used by the example:

```julia
y_ghia  = [0.0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813,
           0.4531, 0.5, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609,
           0.9688, 0.9766, 1.0]
ux_ghia = [0.0, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150,
          -0.15662, -0.21090, -0.20581, -0.13641, 0.00332, 0.23151,
           0.68717, 0.73722, 0.78871, 0.84123, 1.0]
x_ghia  = [0.0, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266,
           0.2344, 0.5, 0.8047, 0.8594, 0.9063, 0.9453, 0.9531,
           0.9609, 0.9688, 1.0]
uy_ghia = [0.0, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507,
           0.17527, 0.05454, -0.24533, -0.22445, -0.16914, -0.10313,
          -0.08864, -0.07391, -0.05906, 0.0]
```

![Centreline profiles at Re = 100, N = 128, against Ghia et al. (1982).](../../examples/cavity_centerlines.svg)

**Caveats.**

- *v-profile at Re = 400.* The relative L2/L∞ of the v-centreline vs Ghia is large
  (~15 % / ~33 %) for both KrakeNN and icoFoam, and the two codes agree with each other
  to 0.68 %. This is an interpolation effect onto Ghia's sparse 17-point table across the
  steep v-extremum near x ≈ 0.8–0.9; the full-resolution profiles overlay the markers.
- *Mesh mismatch.* KrakeNN ran Re = 400/1000 at 256² while icoFoam used 128², so that
  column is a secondary consistency check; each code is compared with Ghia on its own
  (Re = 100 used 128² for both).
- *Stability at higher Re.* ``\omega = 1/(3\nu + 0.5)`` must stay below 2, so the grid
  must grow with Re at fixed lid speed.

**3D cubic cavity (D3Q19).** Reference: [Ku, Hirsh & Taylor (1987)](@cite kuhirshtaylor1987),
centreline profiles; `.krk` file `cavity_3d.krk` (64³, ``\nu = 0.064``, 20 000 steps).
With the D3Q19 top-lid Zou–He condition (the four wall-parallel diagonal populations
included; omitting them gave a lid overshoot of about 1.5×), the 64³ mid-plane matches
the 2D Ghia profile at L2 ≈ 2.1 % (abs-RMS). This is the difference between a confined 3D
mid-plane and the strictly 2D reference; a 3D gate needs a 3D reference (e.g. Yang &
Camp, 1999). The side walls slow the flow, so the 3D mid-plane profile has the same
S-shape as in 2D with smaller magnitudes, and weak spanwise secondary flows appear. BGK
is unstable for under-resolved near-limit relaxation (e.g. 16³ at ω ≈ 1.9); use a finer
grid or a lower ω. The example page's 24³ run (``\nu = 0.024``, 30 000 steps) is a coarse
demonstration grid only; about 30 s on one NVIDIA H100 at 64³.

![3D cavity, mid-plane velocity magnitude at N = 24.](../../examples/cavity_3d_umag.svg)

Memory of a D3Q19 Float64 grid (19 populations per node):

| ``N``  | Nodes      | Memory   | Use               |
|--------|------------|----------|-------------------|
| 24     | 13 824     | ~4 MB    | smoke test        |
| 64     | 262 144    | ~76 MB   | quantitative, CPU |
| 128    | 2 097 152  | ~608 MB  | GPU               |
| 256    | 16 777 216 | ~4.9 GB  | high Re, GPU      |

:::
