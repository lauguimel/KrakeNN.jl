# Sphere from an STL file (3D)

A uniform stream flows past a sphere read from an STL file (a triangulated surface);
the page shows how to bring any surface into a 3D case and read its drag.

![Sphere-drag boundary conditions, shown on the 3D duct mid-plane. The west boundary is a uniform velocity inlet and the east boundary a constant-pressure outlet; the north and south duct walls are no-slip; the sphere is an immersed STL obstacle with interpolated bounce-back.](sphere-drag-3d-bc.svg)

## The case

- Geometry: a duct of 120 × 60 × 60 cells and a sphere of radius 8 cells, read from
  `examples/geometry_stl/sphere_drag.stl` and turned into solid cells on the grid.
- Wall on the sphere: interpolated bounce-back (`wall=libb`), which uses the distance
  from each node to the true surface, so a curved wall is resolved below one cell.
- Boundaries: uniform velocity inlet (west), constant-pressure outlet (east), no-slip
  duct walls.
- Flow: `Re = 20`, with `ν = u_in · 2R / Re = 0.032` for `u_in = 0.04` (lattice units).
- Solver: 3D lattice Boltzmann on the D3Q19 lattice (19 particle velocities per node).

## Run it

:::tabs
== Julia
```julia
using KrakeNN, CUDA

result = run_simulation("examples/geometry_stl/sphere_stl_3d_drag.krk";
                        backend = CUDABackend())
@show result.Cd
```
== .krk
```krk
Simulation mgeo7_sphere_drag D3Q19

Domain L = 120 x 60 x 60  N = 120 x 60 x 60
Physics nu = 0.032

Obstacle sph wall=libb stl(file = "examples/geometry_stl/sphere_drag.stl")

Boundary west  velocity(ux = 0.04, uy = 0)
Boundary east  pressure(rho = 1.0)
Boundary south wall
Boundary north wall

Run 10000 steps
```
:::

A 3D drag run is GPU work; on CPU the same file is a quick check that it parses and
that the surface is placed on the grid. The `Obstacle ... stl(...)` line also takes
`scale`, `translate = [x, y, z]` and `z_slice`. To give the geometry in millimetres and
a Reynolds number instead of lattice values, add a `Units` block and write
`Physics nu = auto`; the bundled `sphere_stl_3d_mm.krk` does this:

```krk
Units { length = mm  L_ref = 0.2  R_LU = 4  Re = 1.0  scaling = acoustic }
Physics nu = auto
Obstacle sph wall=libb stl(file = "examples/geometry_stl/sphere.stl")
Boundary west velocity(ux = u_LU, uy = 0)
```

Both blocks are described in the [`.krk` reference](../krk-reference.md). Other STL
cases (2D cylinder cross-sections, raw and physical-unit twins) are in
`examples/geometry_stl/`.

## What comes out

The drag coefficient `C_d = 2 F_x / (u_in² A)`, with `A` the frontal area of the
solid, measured by momentum exchange on the cut links of the surface. In a duct the
walls add drag, so `C_d` falls as the duct widens. The blockage sweep, its
extrapolation to an unbounded stream and the comparison with the Clift correlation
are on the [sphere drag validation page](../benchmarks/sphere-drag-3d.md).

## Keep in mind

- The drag depends on the duct width and on the sphere resolution; this file is
  neither wide nor fine enough for a free-stream value.
- The STL surface is placed on cell centres; compare it with the analytic sphere
  (`run_sphere_libb_3d`) only at matched placement.

Method → [From 2D to 3D](../../theory/06_from_2d_to_3d.md) · Validation → [Sphere drag 3D](../benchmarks/sphere-drag-3d.md) · API → [Geometry](../../api/geometry.md)
