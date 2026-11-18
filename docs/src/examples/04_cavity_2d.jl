# # Lid-driven cavity
#
# ```@raw html
# <DownloadMenu :files="[{label:'cavity.krk',href:'/downloads/cavity/cavity.krk'},{label:'cavity.csv',href:'/downloads/cavity/cavity.csv'},{label:'cavity.py',href:'/downloads/cavity/cavity.py'}]" />
# ```
#
# A closed square box of fluid whose top wall slides: the lid drags the fluid into one
# large vortex. It is the usual first test of a flow solver, here in 2D and 3D.
#
# ![Velocity magnitude in the 2D cavity at Re = 100: fast flow under the lid, a quiet vortex core.](cavity_umag.svg)
#
# ## The case
#
# - A unit square, 128 × 128 nodes. The top wall moves at ``u_\text{lid} = 0.1``
#   (lattice units); the three other walls are fixed.
# - One parameter, the Reynolds number ``\text{Re} = u_\text{lid} N / \nu``. The viscosity is
#   chosen from it: ``\nu = u_\text{lid} N / \text{Re}``.
# - The lid is a velocity condition imposed on the top node row (Zou–He); the fixed walls
#   use half-way bounce-back, half a cell outside the last node.
# - Solver: lattice Boltzmann, D2Q9 in 2D (9 particle velocities per node), D3Q19 in 3D
#   (19 velocities).
#
# ![Boundary conditions: moving lid on top, no-slip walls on the three other sides.](../users/tutorials/cartesian-cavity-bc.svg)
#
# ## Run it
#
# :::tabs
# == Julia
# ```julia
# using KrakeNN
#
# N, Re, u_lid = 128, 100, 0.1
# ν = u_lid * N / Re                       # 0.128
# config = LBMConfig(D2Q9(); Nx=N, Ny=N, ν=ν, u_lid=u_lid,
#                    max_steps=60000, output_interval=10000)
# ρ, ux, uy, _ = run_cavity_2d(config)
#
# # 3D: same call with D3Q19() and Nz, then run_cavity_3d(config)
# ```
# == .krk
# ```krk
# Simulation cavity D2Q9
# Domain  L = 1.0 x 1.0  N = 128 x 128
# Physics nu = 0.128
#
# Boundary north velocity(ux = 0.1, uy = 0)
# Boundary south wall
# Boundary east  wall
# Boundary west  wall
#
# Run 60000 steps
# Output vtk every 10000 [rho, ux, uy]
# ```
# `run_simulation("cavity.krk")` writes `output/cavity_*.vtr` for ParaView. Add
# `Backend cuda` to the file to run on an NVIDIA GPU.
# == .krk (3D)
# ```krk
# Simulation cavity_3d D3Q19
# Domain L = 1.0 x 1.0 x 1.0  N = 64 x 64 x 64
# Physics nu = 0.064
#
# Boundary top    velocity(ux = 0.1, uy = 0, uz = 0)
# Boundary bottom wall
# Boundary north  wall
# Boundary south  wall
# Boundary east   wall
# Boundary west   wall
#
# Run 20000 steps
# Output vtk every 5000 [rho, ux, uy, uz]
# ```
# :::
#
# To change the Reynolds number, keep ``u_\text{lid} = 0.1`` and recompute ``\nu``:
#
# | Re   | N    | ν (lattice units) |
# |------|------|-------------------|
# | 100  | 128² | 0.128             |
# | 400  | 256² | 0.064             |
# | 1000 | 256² | 0.0256            |
#
# ## What comes out
#
# One primary vortex fills the cavity, centred above and right of the middle at
# Re = 100; it moves toward the centre as Re grows, and corner vortices appear by
# Re = 1000. In 3D the mid-plane looks like the 2D flow, slowed by the side walls.
# The centreline velocities are compared with [Ghia et al. (1982)](@cite ghia1982high)
# and OpenFOAM on [Lid-driven cavity validation](../users/benchmarks/cartesian-cavity.md).
#
# ## Keep in mind
#
# - The lid sits on a node row and the other walls half a cell outside, so the cavity
#   height along the lid axis is ``(N - 0.5)\,\Delta x``. Compare profiles with
#   `axis_node_coords(N; lo=:bb, hi=:onnode)`, not ``(j - 0.5)/N``.
# - Higher Re needs a finer grid: the viscosity must stay well above zero for the
#   collision to be stable.
# - A 3D grid of ``N^3`` nodes holds 19 numbers per node; beyond about 64³ use a GPU.
#
# Method → [Boundary conditions](../theory/05_boundary_conditions.md), [From 2D to 3D](../theory/06_from_2d_to_3d.md) · Validation → [Lid-driven cavity](../users/benchmarks/cartesian-cavity.md) · API → [Drivers](../api/drivers.md), [`.krk` reference](../users/krk-reference.md)
