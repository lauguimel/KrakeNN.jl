# # Poiseuille channel
#
# ```@raw html
# <DownloadMenu :files="[{label:'poiseuille.krk',href:'/downloads/poiseuille/poiseuille.krk'},{label:'poiseuille.csv',href:'/downloads/poiseuille/poiseuille.csv'},{label:'poiseuille.py',href:'/downloads/poiseuille/poiseuille.py'}]" />
# ```
#
# A fluid pushed by a uniform force between two flat walls settles into a parabolic
# velocity profile: the simplest viscous flow, and the first one to run.
#
# ![Velocity profile across the channel: KrakeNN (dots) on the analytical parabola (line).](poiseuille_profile.svg)
#
# ## The case
#
# - A channel 32 nodes high, periodic along the flow, so it behaves as infinitely long.
# - A uniform body force ``F_x`` drives the flow, in place of a pressure drop.
# - No-slip walls at the bottom and top, placed half a cell outside the last fluid node
#   (half-way bounce-back: a particle that hits the wall is sent back where it came from).
# - Solver: lattice Boltzmann on D2Q9 (a 2D lattice with 9 particle velocities per node),
#   viscosity ``\nu = 0.1`` in lattice units.
# - The exact answer is ``u_x(y) = \frac{F_x}{2\nu}\, y\,(H - y)``, with ``H`` the channel height.
#
# ## Run it
#
# :::tabs
# == Julia
# ```julia
# using KrakeNN
#
# Ny, ν, Fx = 32, 0.1, 1e-5
# ρ, ux, uy, config = run_poiseuille_2d(; Nx=4, Ny=Ny, ν=ν, Fx=Fx, max_steps=20000)
#
# # compare with the parabola; the wall sits at y = 0, node j at y = j - 0.5
# y     = [j - 0.5 for j in 1:Ny]
# u_ana = [Fx / (2ν) * yj * (Ny - yj) for yj in y]
# u_num = ux[2, :]
# ```
# == .krk
# ```krk
# Simulation poiseuille D2Q9
# Domain  L = 0.125 x 1.0  N = 4 x 32
# Physics nu = 0.1  Fx = 1e-5
#
# Boundary x periodic
# Boundary south wall
# Boundary north wall
#
# Run 10000 steps
# Output vtk every 2000 [rho, ux, uy]
# ```
# Run it with `run_simulation("poiseuille.krk")`.
# :::
#
# ## What comes out
#
# The simulated profile lies on the parabola at every node, and the error shrinks by a
# factor of four each time the grid is refined twice, as expected of a second-order
# method. The convergence study is on [Accuracy: mesh convergence](../benchmarks/accuracy.md).
#
# ## Keep in mind
#
# - The force replaces a pressure drop; an inlet and outlet would need velocity or
#   pressure boundaries instead of `x periodic`.
# - The flow must stay slow compared with the lattice speed of sound (``c_s = 1/\sqrt{3}``):
#   raise the force and the profile stops being a parabola.
# - Time to steady state grows with ``H^2/\nu``: a finer grid needs more steps.
#
# Method → [Body forces](../theory/07_body_forces.md) · Validation → [Accuracy](../benchmarks/accuracy.md) · API → [Drivers](../api/drivers.md)
