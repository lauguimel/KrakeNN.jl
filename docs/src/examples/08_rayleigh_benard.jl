# # Rayleigh–Bénard convection (2D)
#
# ```@raw html
# <DownloadMenu :files="[{label:'rayleigh_benard.krk',href:'/downloads/rayleigh_benard/rayleigh_benard.krk'},{label:'rayleigh_benard.csv',href:'/downloads/rayleigh_benard/rayleigh_benard.csv'},{label:'rayleigh_benard.py',href:'/downloads/rayleigh_benard/rayleigh_benard.py'}]" />
# ```
#
# A fluid layer heated from below and cooled from above starts to move on its own once
# buoyancy beats viscosity and heat diffusion; the example shows how to couple
# temperature to the flow and watch convection rolls form.
#
# ![Temperature field at steady state: hot plumes rise from the bottom wall, cold plumes sink from the top wall, between counter-rotating convection rolls.](rayleigh_benard_temperature.svg)
#
# ## The case
#
# - Domain: 128 × 64 grid nodes, periodic on the left and right.
# - Walls: hot bottom (`T = 1`) and cold top (`T = 0`), both no-slip.
# - Rayleigh number `Ra = g β ΔT H³ / (ν α) = 10⁴`, the ratio of buoyancy to viscous
#   and thermal damping; above `Ra ≈ 1708` the still, conducting layer is unstable.
#   Prandtl number `Pr = ν / α = 0.71` (air).
# - Buoyancy: the Boussinesq approximation (density changes only in the gravity
#   term), added to the flow as a body force.
# - Solver: lattice Boltzmann, 2D, with a second set of populations that carries the
#   temperature (double distribution).
#
# ## Run it
#
# :::tabs
# == Julia
# ```julia
# using KrakeNN
#
# ρ, ux, uy, Temp, config, Ra_out, Pr_out, ν, α = run_rayleigh_benard_2d(;
#     Nx = 128, Ny = 64, Ra = 10_000.0, Pr = 0.71,
#     T_hot = 1.0, T_cold = 0.0, max_steps = 50_000)
#
# umag  = @. sqrt(ux^2 + uy^2)                          # roll structure
# T_avg = [sum(Temp[:, j]) / size(Temp, 1) for j in 1:size(Temp, 2)]  # mean profile
# ```
# == .krk
# ```krk
# # Hot bottom, cold top, periodic side walls.
# # The Preset already sets ν, Pr, Ra. Override the Run length and Output here.
# Preset rayleigh_benard_2d
#
# Run 30000 steps
# Output vtk every 5000 [rho, ux, uy, T]
# ```
# :::
#
# The `.krk` file is the bundled `rayleigh_benard.krk` (download menu above); run it
# with `run_simulation("rayleigh_benard.krk")`. The preset fixes its own `Ra` and
# grid, so it is not the same run as the Julia call.
#
# ## What comes out
#
# Pairs of counter-rotating rolls, about as wide as they are tall, carry hot fluid up
# and cold fluid down. The horizontally averaged temperature `T_avg` departs from the
# straight conduction line: thin layers with steep gradients at the walls and a
# well-mixed core. The onset check below and above `Ra ≈ 1708`, and the quantitative
# heated-cavity benchmark of the same thermal solver, are on
# [Thermal natural convection](../users/benchmarks/thermal-natural-convection.md#onset-of-convection).
#
# ![Velocity magnitude showing the convection roll structure.](rayleigh_benard_velocity.svg)
#
# ## Keep in mind
#
# - This case is checked only qualitatively (convection appears above onset); no
#   Nusselt number is compared with a reference for it.
# - The number and position of rolls depend on the domain width and on the initial
#   perturbation.
# - At low `Ra` the buoyancy force in grid units is tiny; run in Float64 there.
#
# Method → [Thermal double distribution](../theory/08_thermal_ddf.md) ·
# Validation → [Thermal natural convection](../users/benchmarks/thermal-natural-convection.md) ·
# API → [`run_rayleigh_benard_2d`](../api/drivers.md)
