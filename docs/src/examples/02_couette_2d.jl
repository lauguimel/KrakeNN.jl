# # Couette Flow (2D)
#
# ```@raw html
# <DownloadMenu :files="[{label:'couette.krk',href:'/downloads/couette/couette.krk'},{label:'couette.csv',href:'/downloads/couette/couette.csv'},{label:'couette.py',href:'/downloads/couette/couette.py'}]" />
# ```
#
# This page checks that the 2D lattice Boltzmann solver reproduces the linear velocity
# profile between a moving and a fixed wall to round-off, which tests the on-node
# moving-wall boundary condition.
#
# **Reference**: the analytical linear profile
# ``u_x(y) = u_w \left(1 - y/H\right)``, with ``y`` measured from the moving bottom wall.
#
# **Setup**:
#
# - Bottom wall moving at ``u_w = 0.05``, top wall fixed, periodic along ``x``; no body force.
# - Both walls use the Zou–He condition [Zou & He (1997)](@cite zou1997pressure), which
#   imposes the wall velocity on the boundary node itself
#   ([boundary conditions](../theory/05_boundary_conditions.md)).
# - D2Q9 lattice (2D, 9 velocities per node), BGK collision, ``\nu = 0.1``.
# - ``N_y = 16, 32, 64, 128``, run long enough for the start-up transient to decay.
#
# ![Velocity magnitude field for the converged Couette flow.  The linear profile appears as smooth horizontal bands: maximum at the moving bottom wall and decreasing to zero at the stationary top wall, uniform along the periodic streamwise direction.](couette_umag.svg)
#
# ![Couette flow velocity profile at Ny = 32.  Blue line: analytical linear profile ux(y) = u_wall (1 - y/H).  Orange dots: KrakeNN simulation.  The numerical solution is indistinguishable from the analytical line because the D2Q9 equilibrium exactly reproduces linear velocity profiles.  The velocity equals u_wall = 0.05 at the bottom and zero at the top.](couette_profile.svg)
#
# | Quantity | Resolutions | Result |
# |---|---|---|
# | Relative ``L_2`` velocity error | ``N_y = 16`` to ``128`` | ``10^{-14}`` to ``10^{-12}`` |
#
# **Verdict**: the error stays at the floating-point floor at every resolution. A linear
# profile is an exact steady state of the D2Q9 equilibrium, so there is no truncation
# error to converge away; any wall-condition error would show directly.
#
# ::: details How this is tested
#
# ### Why the error is round-off only
#
# The D2Q9 equilibrium is quadratic in velocity:
#
# ```math
# f_i^{\text{eq}} = w_i \rho \left[1 + \frac{\mathbf{e}_i \cdot \mathbf{u}}{c_s^2}
#   + \frac{(\mathbf{e}_i \cdot \mathbf{u})^2}{2 c_s^4}
#   - \frac{\mathbf{u} \cdot \mathbf{u}}{2 c_s^2}\right]
# ```
#
# A linear profile ``u_x(y) = a + by`` substituted in it is left invariant by the BGK
# collision: the non-equilibrium part of the distribution is zero. So the numerical
# profile matches the analytical one to round-off at any resolution, and the only
# requirement is enough time steps for the transient to decay. The relative error rises
# slightly with ``N_y`` as more nodes accumulate round-off.
#
# ### Zou–He wall condition
#
# At a boundary node, some populations point into the domain (known from streaming) and
# others are unknown. Zou–He uses the prescribed velocity, mass conservation and
# bounce-back of the non-equilibrium part to compute the unknown ones. Details:
# [boundary conditions](../theory/05_boundary_conditions.md).
#
# ### Parameters
#
# | Parameter | Symbol | Value |
# |-----------|--------|-------|
# | Lattice   | ---    | D2Q9  |
# | Domain    | ``N_x \times N_y`` | ``4 \times 32`` (periodic in ``x``) |
# | Viscosity | ``\nu`` | 0.1 (lattice units) |
# | Wall velocity | ``u_w`` | 0.05 (lattice units) |
# | Mach number | ``\text{Ma}`` | ``u_w \sqrt{3} \approx 0.087`` |
# | Collision | --- | BGK [BGK (1954)](@cite bgk1954) |
# | Bottom wall | --- | Moving wall, Zou--He BC, ``u_x = u_w`` |
# | Top wall | --- | Stationary wall, Zou--He BC, ``u_x = 0`` |
# | Time steps | --- | 20 000 |
#
# Because Zou–He is on-node, the wall velocity is imposed at ``j = 1`` and ``j = N_y``.
# The effective height is ``H = N_y - 1`` and node ``j`` sits at ``y = j - 1``. With
# half-way bounce-back (the Poiseuille case) the effective height is also ``N_y - 1``
# but with a half-node offset in ``y``.
#
# ![Couette flow geometry.  The bottom wall (red, j = 1) moves at velocity u_w in the x-direction.  The top wall (grey, j = Ny) is stationary.  Viscous diffusion transfers momentum upward, producing a linear velocity profile (blue arrows) that decreases from u_w at the bottom to zero at the top.  The domain is periodic in x.](couette_geometry.svg)
#
# ### Simulation file
#
# Download: [`couette.krk`](../assets/krk/couette.krk)
#
# ```krk
# # Couette flow: linear velocity profile
# # Validation: ux(y) = u_wall * y / Ly
#
# Simulation couette D2Q9
# Domain  L = 0.125 x 1.0  N = 4 x 32
#
# Define u_wall = 0.05
#
# Physics nu = 0.1
#
# Boundary x periodic
# Boundary south velocity(ux = u_wall, uy = 0)
# Boundary north wall
#
# Run 10000 steps
# Output vtk every 2000 [rho, ux, uy]
# ```
#
# `Boundary south velocity(ux = u_wall, uy = 0)` applies the Zou–He velocity condition
# at the bottom wall; `Boundary north wall` applies it with zero velocity. No body force
# is needed.
#
# ### Code

using KrakeNN

Ny     = 32
ν      = 0.1
u_wall = 0.05

ρ, ux, uy, config = run_couette_2d(; Nx=4, Ny=Ny, ν=ν, u_wall=u_wall, max_steps=20000)

# Velocity profile along a vertical line (the flow does not depend on ``x``):

H = Ny - 1
j_fluid = 1:Ny                                  # Zou-He pins the wall ON nodes
y_phys  = [j - 1 for j in j_fluid]              # on-node (Zou-He)
u_ana   = [u_wall * (1 - y / H) for y in y_phys]
u_num   = [ux[2, j] for j in j_fluid]

# ### Resolution sweep
#
# The number of time steps scales as ``\sim H^2 / \nu`` so that the transient has
# decayed at each resolution.

Ny_list = [16, 32, 64, 128]
errors  = Float64[]

for Ny_i in Ny_list
    H_i  = Ny_i - 1
    nsteps = max(10_000, ceil(Int, 3 * H_i^2 / ν))
    ρ_i, ux_i, _, _ = run_couette_2d(; Nx=4, Ny=Ny_i, ν=ν, u_wall=u_wall, max_steps=nsteps)
    jf   = 1:Ny_i
    u_a  = [u_wall * (1 - (j - 1) / H_i) for j in jf]
    u_n  = [ux_i[2, j] for j in jf]
    L2   = sqrt(sum((u_n .- u_a).^2) / sum(u_a.^2))
    push!(errors, L2)
end

# ![Convergence of the Couette flow simulation.  Log-log plot of relative L2 error vs grid resolution Ny.  Blue dots: KrakeNN results hovering between 1e-14 and 1e-12 at all resolutions.  Grey dashed line: Float64 machine epsilon for reference.  Unlike Poiseuille flow, there is no convergence trend because the error is pure floating-point roundoff, not truncation error.](couette_convergence.svg)
#
# The error sits at the floating-point floor (``\sim 10^{-14}``–``10^{-12}``) for all
# resolutions; a flat machine-epsilon line is drawn instead of a slope. This checks that
# the Zou–He condition is correct at both walls, that BGK collision preserves linear
# profiles, and that streaming adds no numerical diffusion for this flow.
#
# ### References
#
# - [BGK (1954)](@cite bgk1954) --- BGK collision operator
# - [Zou & He (1997)](@cite zou1997pressure) --- Zou--He boundary conditions for LBM
# - [Kruger *et al.* (2017)](@cite kruger2017lattice) --- The Lattice Boltzmann Method (textbook)
#
# :::
