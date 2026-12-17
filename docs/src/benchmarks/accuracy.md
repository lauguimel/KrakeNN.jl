# Accuracy: mesh convergence

How fast the error of the lattice Boltzmann solver falls when the grid is refined, on
four flows whose answer is known.

**Reference**: analytical solutions (Poiseuille channel, Taylor–Green vortex, heat
conduction) and the natural-convection cavity of [de Vahl Davis (1983)](@cite devahldavis1983).

**Setup**:

- 2D lattice D2Q9 (9 particle velocities per node), BGK collision (one relaxation time).
- Grids from 16 to 128 cells across; each run is taken to steady state (or to a fixed
  time for the Taylor–Green vortex).
- Error measured against the exact solution; the order is the slope on a log-log plot.
- Runs on CPU.

| Case | Quantity | Observed order | Expected |
|---|---|---|---|
| Poiseuille channel | relative L2 error, velocity | 2.00 | 2 |
| Taylor–Green vortex | relative L2 error, velocity | 2.00 | 2 |
| Heat conduction | maximum temperature error | 1, equals ``1/(2N)`` | 1 (wall placement) |
| Heated cavity, Ra = 10³ | Nusselt number at N = 64 | 2.17 % off | spot check only |

![Poiseuille convergence, log-log](../assets/figures/convergence_poiseuille.png)

![Taylor–Green convergence, log-log](../assets/figures/convergence_taylor_green.png)

**Verdict**: the flow solver converges at second order. The thermal wall condition is
first order: its error is exactly the half-cell wall offset. The converged
natural-convection result is on [Thermal natural convection](../users/benchmarks/thermal-natural-convection.md).

The cases themselves: [Poiseuille channel](../examples/01_poiseuille_2d.md),
[Taylor–Green vortex](../examples/03_taylor_green_2d.md),
[Heat conduction](../examples/07_heat_conduction.md).

::: details How this is tested

**1. Poiseuille channel.** Parabolic profile driven by a uniform body force ``F_x``
between two no-slip walls (half-way bounce-back):

```math
u_x(y) = \frac{F_x}{2\nu}\,y\,(H - y)
```

| ``N_y`` | ``L_2`` error | Order (local) |
|--------:|--------------:|--------------:|
|      16 |      1.5e-3   |       —       |
|      32 |      3.8e-4   |      2.0      |
|      64 |      9.5e-5   |      2.0      |
|     128 |      2.3e-5   |      2.0      |

Measured convergence order: 2.00 (least-squares fit over Ny = 16–128).
Reproduce: `julia --project benchmarks/convergence_poiseuille.jl`.

The case checks three ingredients at once: the body force (a wrong forcing scheme gives
the wrong flow rate or a non-parabolic profile), the wall position (a misplaced wall
shifts the profile) and the viscosity ``\nu = (1/\omega - 0.5)/3`` (an error changes the
amplitude of the parabola). The force enters through the forcing scheme of
[Guo et al. (2002)](@cite guo2002discrete). Because the solution is quadratic in ``y``
and the D2Q9 equilibrium is quadratic in velocity, the error is expected to fall as
``\mathcal{O}(\Delta x^2)`` [Qian et al. (1992)](@cite qian1992lattice),
[Krüger et al. (2017)](@cite kruger2017lattice).

Parameters of the example run: ``N_x \times N_y = 4 \times 32``, periodic in ``x``,
``\nu = 0.1``, ``F_x = 10^{-5}`` (lattice units), ``\omega = 1/(3\nu + 0.5) \approx 0.769``,
20 000 steps. The example page reports a relative ``L_2`` error of order
``4 \times 10^{-4}`` at ``N_y = 32`` and an observed order of 1.9999 once each grid is run
to steady state. The time to steady state scales as ``H^2/\nu``; with a fixed step
budget the fine grids stay transient and the slope is wrong. The convergence loop of the
example:

```julia
Ny_list = [16, 32, 64, 128]
errors  = Float64[]
for Ny_i in Ny_list
    nsteps = max(30_000, ceil(Int, 8 * Ny_i^2 / ν))   # diffusive time ∝ H²/ν
    ρ_i, ux_i, _, _ = run_poiseuille_2d(; Nx=4, Ny=Ny_i, ν=ν, Fx=Fx, max_steps=nsteps)
    u_a = [Fx / (2ν) * (j - 0.5) * (Ny_i - (j - 0.5)) for j in 1:Ny_i]
    u_n = [ux_i[2, j] for j in 1:Ny_i]
    push!(errors, sqrt(sum((u_n .- u_a).^2) / sum(u_a.^2)))
end
```

with ``E_{L_2} = \sqrt{\sum_j (u_j^{\text{num}} - u_j^{\text{ana}})^2 / \sum_j (u_j^{\text{ana}})^2}``.

**2. Taylor–Green vortex.** Doubly periodic vortex with analytical decay
``e^{-2\nu k^2 t}``, ``k = 2\pi/N``:

```math
u_x(x,y,t) = -u_0\,\cos(kx)\,\sin(ky)\,e^{-2\nu k^2 t}
```

| ``N`` | ``L_2`` error | Order (local) |
|------:|--------------:|--------------:|
|    16 |      2.5e-2   |       —       |
|    32 |      6.3e-3   |      2.0      |
|    64 |      1.6e-3   |      2.0      |
|   128 |      4.0e-4   |      2.0      |

Measured convergence order: 2.00.
Reproduce: `julia --project benchmarks/convergence_taylor_green.jl`.

**3. Heat conduction (half-way bounce-back limit).** Steady 1D conduction between two
isothermal walls with the double-distribution-function thermal model (a second set of
populations carries the temperature). The half-way bounce-back wall is offset by half a
lattice spacing, which gives ``L_\infty = 1/(2N)``: first order, the expected behaviour of
this wall condition. Higher-order thermal walls (e.g. anti-bounce-back) are not
implemented.

| ``N`` | ``L_\infty`` (measured) | ``1/(2N)`` (theory) |
|------:|------------------------:|--------------------:|
|    16 |               3.13e-2   |           3.13e-2   |
|    32 |               1.56e-2   |           1.56e-2   |
|    64 |               7.81e-3   |           7.81e-3   |
|   128 |               3.91e-3   |           3.91e-3   |

The measured error matches the bound to machine precision.
Reproduce: `julia --project benchmarks/convergence_thermal.jl`.

**4. Natural convection in a heated cavity.** Nusselt number of the differentially
heated square cavity at ``\text{Ra} = 10^3`` against
[de Vahl Davis (1983)](@cite devahldavis1983).

| ``N`` | ``\text{Nu}_{\text{KrakeNN}}`` | ``\text{Nu}_{\text{ref}}`` | Relative error |
|------:|------------------------------:|---------------------------:|---------------:|
|    64 |                         1.093 |                      1.117 |         2.17 % |

A coarse spot check at N = 64, consistent with published LBM results at this
resolution; the resolved case is on
[Thermal natural convection](../users/benchmarks/thermal-natural-convection.md).
Reproduce: `julia --project benchmarks/convergence_cavity.jl`.

:::
