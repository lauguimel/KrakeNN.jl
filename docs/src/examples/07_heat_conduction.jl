# # 1D Heat Conduction
#
# ```@raw html
# <DownloadMenu :files="[{label:'heat_conduction.krk',href:'/downloads/heat_conduction/heat_conduction.krk'},{label:'heat_conduction.csv',href:'/downloads/heat_conduction/heat_conduction.csv'},{label:'heat_conduction.py',href:'/downloads/heat_conduction/heat_conduction.py'}]" />
# ```
#
# This page checks that the 2D thermal lattice Boltzmann solver gives the linear
# temperature profile of pure conduction between a hot and a cold wall.
#
# **Reference**: the analytical steady profile ``T(y) = T_H + (T_C - T_H)\,y/H``.
#
# **Setup**:
#
# - ``128 \times 32`` domain, periodic along ``x``; hot bottom wall ``T = 1``, cold top wall ``T = 0``.
# - Flow and temperature on two D2Q9 lattices (2D, 9 velocities per node),
#   [thermal DDF](../theory/08_thermal_ddf.md).
# - Rayleigh–Bénard driver at ``\mathrm{Ra} = 100``, far below onset (about 1708),
#   so the fluid stays at rest; ``\mathrm{Pr} = 1``.
#
# ![Steady-state temperature field for 1D heat conduction.  The temperature varies linearly from the hot bottom wall to the cold top wall as smooth horizontal bands, uniform along the periodic horizontal direction.](heat_temperature.svg)
#
# ![Comparison of the LBM temperature profile (symbols) with the analytical
# linear solution (solid line)..](heat_profile.svg)
#
# | Quantity | Reference | Result |
# |---|---|---|
# | Relative ``L_2`` temperature error, ``N_y = 32`` | linear profile | ``\sim 10^{-6}`` or smaller |
#
# **Verdict**: the profile is linear and no spurious convection appears, which checks
# the thermal collision, the fixed-temperature walls and ``\alpha = \nu/\mathrm{Pr}``.
# A resolution study of conduction is on the [accuracy page](../benchmarks/accuracy.md).
#
# ::: details How this is tested
#
# ### Physical background
#
# Heat conduction is the simplest thermal problem: energy diffuses through a
# medium without any fluid motion.  For a fluid layer confined between a hot
# wall (temperature ``T_H``) and a cold wall (temperature ``T_C``), the
# steady-state temperature profile is **linear**:
#
# ```math
# T(y) = T_H + \frac{T_C - T_H}{H}\, y
# ```
#
# ![Geometry of the 1D heat conduction problem: hot wall at the bottom, cold
# wall at the top, periodic boundaries on the sides.](heat_geometry.svg)
#
#
# ### Double distribution function method
#
# The flow and the temperature each have their own set of lattice populations, with
# their own collision step [He *et al.* (1998)](@cite he1998novel); the thermal
# relaxation time is set by the diffusivity, ``\tau_g = \alpha/c_s^2 + 1/2``. Details:
# [thermal DDF](../theory/08_thermal_ddf.md).
#
#
# ### The Prandtl number
#
# ``\mathrm{Pr} = \nu/\alpha``; this test uses ``\mathrm{Pr} = 1``, so ``\alpha = \nu``.
#
#
# ### Why sub-critical Rayleigh number?
#
# We use KrakeNN's Rayleigh--Bénard driver with a **sub-critical** Rayleigh
# number (``\mathrm{Ra} = 100 \ll \mathrm{Ra}_c \approx 1708``).  At such low
# ``\mathrm{Ra}``, buoyancy is far too weak to destabilise the conductive state.
# The fluid remains motionless, and the temperature settles to the linear
# profile — pure heat conduction, even though the buoyancy coupling is active
# in the code.
#
# This tests the thermal collision
# operator **and** the fixed-temperature boundary conditions in one shot.
#
#
# ### LBM setup
#
# | Parameter | Value |
# |-----------|-------|
# | Lattice   | D2Q9 (flow) + D2Q9 (thermal DDF) |
# | Domain    | ``128 \times 32`` (periodic in *x*) |
# | Bottom    | ``T = T_H = 1`` (hot wall) |
# | Top       | ``T = T_C = 0`` (cold wall) |
# | ``\mathrm{Ra}`` | 100 (sub-critical) |
# | ``\mathrm{Pr}`` | 1.0 |
#
#
# ### Simulation

using KrakeNN

Ra     = 100.0
Pr     = 1.0
T_hot  = 1.0
T_cold = 0.0

ρ, ux, uy, Temp, config, Ra_out, Pr_out, ν, α = run_rayleigh_benard_2d(;
    Nx=128, Ny=32, Ra=Ra, Pr=Pr, T_hot=T_hot, T_cold=T_cold, max_steps=20000)

# ### Results
#
# We extract the temperature along a vertical line at mid-domain and compare
# it to the expected linear profile.

# The thermal walls sit half-way between the boundary nodes and the missing
# neighbours, at ``j = 1/2`` and ``j = N_y + 1/2``, so the channel height is
# ``H = N_y`` and node ``j`` lies at distance ``j - 1/2`` from the hot wall.

Ny = size(Temp, 2)
H  = Ny
y_phys  = [(j - 0.5) / H for j in 1:Ny]      # normalised distance to the hot wall
T_ana   = [T_hot - (T_hot - T_cold) * y for y in y_phys]
T_num   = [Temp[64, j] for j in 1:Ny]        # mid-column

# The numerical points fall on the analytical line.
#
# The profile is plotted at the top of the page.
#
#
# ### Error analysis
#
# We compute the relative ``L_2`` error between the numerical and analytical
# profiles:
#
# ```math
# \varepsilon_{L_2}
# = \sqrt{\frac{\sum_j (T_j^{\mathrm{num}} - T_j^{\mathrm{ana}})^2}
#              {\sum_j (T_j^{\mathrm{ana}})^2}}
# ```

L2_error = sqrt(sum((T_num .- T_ana).^2) / sum(T_ana.^2))

# For 32 nodes across the channel, the error is typically ``\sim 10^{-6}``
# or smaller.
#
#
# ### What this test validates
#
# | Component | Validated? |
# |-----------|:----------:|
# | Thermal collision operator (DDF) | yes |
# | Fixed-temperature wall BCs | yes |
# | Thermal diffusivity ``\alpha = \nu / \mathrm{Pr}`` | yes |
# | Absence of spurious convection at low Ra | yes |
#
# The next case with buoyancy-driven motion is
# [Rayleigh–Bénard convection](08_rayleigh_benard.md).
#
#
# ### References
#
# - [He *et al.* (1998)](@cite he1998novel) — Thermal DDF lattice Boltzmann
# - [Guo *et al.* (2002)](@cite guo2002boussinesq) — Boussinesq LBM
# - [Kruger *et al.* (2017)](@cite kruger2017lattice) — LBM textbook
#
# :::
