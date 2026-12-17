# # Flow past a cylinder (2D)
#
# ```@raw html
# <DownloadMenu :files="[{label:'cylinder.krk',href:'/downloads/cylinder/cylinder.krk'},{label:'cylinder.csv',href:'/downloads/cylinder/cylinder.csv'},{label:'cylinder.py',href:'/downloads/cylinder/cylinder.py'}]" />
# ```
#
# Fluid enters a channel, flows around a circular cylinder and leaves at the far end;
# the example shows how to set an inlet, an outlet and a solid body, and how to read
# the drag force on that body.
#
# ![Velocity magnitude around a cylinder at Re = 20: a stagnation point upstream, faster flow above and below the cylinder, and a closed symmetric wake downstream.](cylinder_umag.png)
#
# ## The case
#
# - Domain: a channel of 400 × 100 grid nodes; the cylinder has a radius of 10 nodes
#   and sits at (80, 50).
# - Inlet (west): a prescribed velocity `u_in = 0.04`, set with the Zou–He rule (a
#   boundary rule that fixes the velocity on the boundary nodes).
# - Outlet (east): a prescribed density `ρ = 1`, which lets the fluid leave freely.
# - Reynolds number `Re = u_in D / ν = 20` (D the diameter): the flow is steady,
#   with two recirculation bubbles behind the cylinder and no vortex shedding.
# - Solver: lattice Boltzmann, 2D. The drag is summed over the links between fluid
#   and solid nodes (momentum exchange) and averaged over the last 2000 steps.
#
# ## Run it
#
# :::tabs
# == Julia
# ```julia
# using KrakeNN
#
# Re, radius, u_in = 20, 10, 0.04
# ν = u_in * 2radius / Re                    # ν = 0.04
#
# result = run_cylinder_2d(; Nx = 400, Ny = 100, radius = radius, u_in = u_in, ν = ν,
#                            max_steps = 40_000, avg_window = 2000)
# result.Cd                                   # drag coefficient
# umag = sqrt.(result.ux .^ 2 .+ result.uy .^ 2)
# ```
# == .krk
# ```krk
# Simulation cylinder D2Q9
# Domain  L = 10.0 x 2.5  N = 200 x 50
#
# Define U = 0.05
# Define H = 2.5
# Define cx = 2.5
# Define cy = 1.25
# Define R = 0.5
#
# Physics nu = 0.05
#
# Obstacle cylinder { (x - cx)^2 + (y - cy)^2 <= R^2 }
#
# Boundary west  velocity(ux = 4*U*y*(H - y)/H^2, uy = 0)
# Boundary east  pressure(rho = 1.0)
# Boundary south wall
# Boundary north wall
#
# Run 20000 steps
# Output vtk every 1000 [rho, ux, uy]
# Diagnostics every 100 [step, drag, lift]
# ```
# :::
#
# The `.krk` file is the bundled `cylinder.krk` (download menu above). It describes
# the same geometry with its own resolution, a parabolic inlet profile and walls on
# the top and bottom, so its numbers differ from the Julia call. The obstacle is any
# inequality in `x` and `y`; replace it to put another shape in the channel.
#
# ## What comes out
#
# `result.Cd` is the drag coefficient `C_d = F_x / (½ ρ u_in² D)`, and the velocity
# fields `result.ux`, `result.uy` give the picture above. The comparison of `C_d`
# with the [Schäfer & Turek](@cite schafer1996benchmark) benchmark, and why the
# resolution matters, is on [Cylinder at Re = 20](../users/benchmarks/cylinder-2d.md).
#
# ## Keep in mind
#
# - The cylinder is drawn on the grid as a staircase of solid nodes; 10 nodes per
#   radius is coarse and limits how close `C_d` gets to the reference.
# - Above Re ≈ 47 the wake starts shedding vortices; the drag then oscillates and
#   must be averaged over whole periods.
# - The inlet speed is kept small (0.04 in grid units) so that compressibility
#   effects of the method stay negligible.
#
# Method → [Boundary conditions](../theory/05_boundary_conditions.md) ·
# Validation → [Cylinder at Re = 20](../users/benchmarks/cylinder-2d.md) ·
# API → [`run_cylinder_2d`](../api/drivers.md)
