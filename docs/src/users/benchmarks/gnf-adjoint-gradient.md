# GNF Adjoint Gradient (Steady)

This page checks the gradient of a velocity misfit with respect to the parameters of a
generalised-Newtonian viscosity law, computed by the steady lattice Boltzmann adjoint.
How to compute it: [Gradient of a viscosity law](../../examples/viscosity_law_gradient.md).

**Reference**: central finite differences of the misfit of the converged flow; on CPU,
also Enzyme reverse mode for the transposed product.

**Setup**:

- 2D channel periodic in `x`, walls at `y = 0` and `y = 4` (domain 8×4), a disk of
  radius 1.5 centred on each wall at `x = 4`; 32×16 nodes.
- Carreau–Yasuda law, θ = (ln η∞*, ln k*, n, a); Mach number 0.108, ν/ν0 between 0.390
  and 0.997.
- Misfit J = ½ Σ (value − target)² on both velocity components at every fluid node.
- CPU Float64 and one NVIDIA A100 in Float64.

| Parameter | Adjoint dJ/dθ | Difference to FD | Gate bound |
|---|---|---|---|
| ln η∞ | -3.836337e-01 | 1.11e-09 | 2.11e-02 |
| ln k  | 5.189978e+00 | 1.36e-10 | 2.60e-02 |
| n     | -4.119560e+01 | 7.06e-08 | 6.20e-02 |
| a     | -1.721468e-01 | 2.20e-09 | 2.09e-02 |

Differences are absolute, CPU, at the best finite-difference step (h = 1e-5 for all four).

**Verdict**: the adjoint gradient agrees with finite differences to 7e-8 or better on
CPU and on GPU, and the GPU operators match the CPU ones to round-off. Only this one
32×16 case and the Carreau–Yasuda law are covered at this level; network laws are
checked on a periodic channel.

## Example

The code that computes this gradient is on [Gradient of a viscosity law](../../examples/viscosity_law_gradient.md).

::: details How this is tested

**Method.** The state is `w = (f, τ)`: the nine populations and the relaxation time at
every node, one flat vector of length `10 Nx Ny`; one step is `w' = G(w)`. The step is
linearised at the converged fixed point `w*`: per fluid node, the 10×10 Jacobian block
of the collision, plus one column for the derivative with respect to the viscosity, is
computed with ForwardDiff on the host in Float64. The viscosity law enters through its
value and its slope in the strain-rate invariant at each node. The Jacobian-vector and
transposed products are KernelAbstractions kernels; the Krylov solve works on the
backend of the operator. Mass is conserved, so `I − Aᵀ` is singular on the active
components: the adjoint system is bordered with the mass vector to remove this mode.
Components that never exchange with the fluid (solid rest populations, solid–solid
links, `τ` at solid nodes) are left out of the active space. The gradient is assembled
as `dJ/dθ = Σ_c s_c ∂ν_c/∂θ`, with `∂ν_c/∂θ` from ForwardDiff on the law. Enzyme is not
used in the gradient computation, only in one cross-check test.

Solvers (`solver` keyword of `gnf_steady_adjoint` and `gnf_steady_gradient`):
`:kstep` (default, GMRES on the K-step system, `K = 1001`, odd, `restart = 50`,
`orth = :cgs2`), `:gmres` (GMRES on the gauge-bordered system), `:fixed_point`
(fixed-point iteration of the adjoint series).

**Example output** (the script of the example page, run once on CPU):
`r.converged = true`, `r.steps = 1880`, `res.J = 1.6009928087874041`,
`res.grad = [-0.38363374416914886, 5.189977557137756, -41.19559958659784, -0.17214679584589132]`,
`res.info.converged = true`. The force is the reference body force of the test case
times 0.3.

**CPU checks** (`test/ad/gnf_adjoint_test.jl`, `test/ad/gnf_adjoint_enzyme_test.jl`,
Float64; first file: 55 passed, 1 broken = the GPU parity testset, skipped without CUDA).

Adjoint vs central finite differences of J, full table (bordered-GMRES gradient at
tolerance 1e-8 on the third forward level; best of four relative steps 1e-2 … 1e-5):

| Parameter | Adjoint | Central FD | abs. difference | Gate bound |
|---|---|---|---|---|
| ln η∞ | -3.836337e-01 | -3.836337e-01 | 1.11e-09 | 2.11e-02 |
| ln k  | 5.189978e+00 | 5.189978e+00 | 1.36e-10 | 2.60e-02 |
| n     | -4.119560e+01 | -4.119560e+01 | 7.06e-08 | 6.20e-02 |
| a     | -1.721468e-01 | -1.721468e-01 | 2.20e-09 | 2.09e-02 |

The gate is `|adjoint − FD| ≤ atol + 1e-3 |FD|` with `atol = 1e-3 · ‖g‖ / √4`. It is far
looser than the measured agreement (largest difference 7.06e-08, smallest bound
2.09e-02). The best step is chosen per parameter after the fact, which favours the
comparison; for `n` the relative differences at h = 1e-2, 1e-3, 1e-4, 1e-5 are 1.8e-03,
1.8e-05, 1.8e-07, 1.7e-09.

- ∂J/∂w against central differences of J: worst relative error over three random
  directions 1.12e-10 (gate 1e-7).
- Jacobian-vector product against central differences of the real step (`gnf_step!`,
  five random directions): the error falls by about 100 per decade of h (direction 1:
  7.40e-02, 8.64e-04, 8.66e-06, 8.66e-08 at h = 1e-3 … 1e-6); at h = 1e-6 between
  5.82e-08 and 8.66e-08. Gate 1e-6 on the best step, plus an error ratio between the
  two largest steps within 30 to 300 (measured 82.1 to 90.5).
- Enzyme cross-check of the transposed product (viscosity contrast 50): relative
  differences 3.61e-16, 3.43e-16, 3.32e-16 for three random vectors (gate 1e-12).
- Transposed stream (exact permutation); mass gauge `max|Aᵀc − c|` = 9.66e-15;
  adjointness of the transposed and direct products, worst mismatch 3.19e-15 over 5
  pairs; the three solvers agree on the adjoint state (7.3e-14 for `:fixed_point`,
  1.0e-12 for `:kstep` with K = 101, against bordered GMRES at tolerance 1e-12).
- Forward levels: the test labels them `1e-10`, `1e-12`, `1e-14` and gates on the
  third. The log prints Newton distances 3.7e-10, 1.3e-10, 4.9e-11 and two-step
  estimates 8.9e-11, 1.0e-10, 4.9e-11, not 1e-12 and 1e-14; the test comment says the
  estimate saturates at the Float64 floor on this grid.

**GPU run** (`benchmarks/validation/gnf_adjoint/run_gnf_adjoint_gpu.jl` on
`CUDABackend()`, NVIDIA A100-SXM4-40GB, Float64, CUDA.jl 5.11.3; results in
`benchmarks/validation/gnf_adjoint/results/gnf_adjoint_gpu.csv` and `.log`, provenance
in the README there). The run exited 0 and all gated checks passed.

- Device vs CPU products: relative 1.2e-16 and 8.7e-17 (bound 1e-14); adjoint solution
  at tolerance 1e-10: 6.2e-14 (bound 1e-8).
- Gradient vs finite differences: 9.4e-10 (ln η∞), 3.7e-11 (ln k), 7.1e-08 (n),
  2.0e-09 (a), same loose gate and best-step choice as on CPU.
- GPU vs CPU gradient (no gate): 5.9e-13 to 9.1e-13 relative.
- Float32 operator products (no gate): tolerance 1e-5 reached, gradient within 1.5e-7
  to 1.7e-7 of Float64.
- Not shown: other sizes, other GPUs, repeats, timings; Float32 finite differences; the
  `:kstep` default on GPU (only bordered GMRES, `gnf_adjoint_solve`, was run). The
  script also takes `--a` (default 2.5), the grid, and a finite-difference step sweep.

**Network laws** (`test/analytical/lbm_law_test.jl`, CPU). `LBMLawViscosity` wraps any
one-input `AbstractScalarLaw` (`ClassicalLaw`, `DenseNet`; an ONNX-loaded `DenseNet` has
the same type, but no test runs one in this step). `gnf_steady_law_gradient` applies the
law's own pullback (`law_pullback!`, handwritten for `DenseNet`).

- `ClassicalLaw(CarreauYasuda)` with `eps = 0` reproduces the Carreau–Yasuda closure bit
  for bit (populations, `τ`, `ν`), split and fused kernels; its pullback equals the
  ForwardDiff route to round-off.
- A `DenseNet` 1 → 8 → 8 → 1 (tanh, exp output; ν varies by 25 %) in a periodic channel
  (H = 1, Ny = 16 and 32, `dt = dx²`) agrees with the finite-volume solver with the same
  law: relative L2 gap of `u` 8.5e-3 then 2.1e-3, mean velocity 9.3e-3 then 2.3e-3.
- Gradient of the mean velocity w.r.t. all 97 weights vs central differences: best
  relative error 6e-9 to 1.5e-8; LBM vs FV gradient gap 1.2e-2 (Ny = 16), 3.1e-3 (Ny = 32).
- One CPU thread, 256×128: `gnf_linearise` 0.05 s (Carreau–Yasuda), 0.12–0.13 s
  (`DenseNet`, 97 or 2209 parameters); pullback 0.005 s and 0.07 s. CUDA parity:
  `test/analytical/nn_law_lbm_gpu.jl` (skipped without a GPU); a recorded H100 run gives
  CPU/GPU gradient agreement 1.2e-14 on the 4×16 channel and 441 MLUPS for the fused
  forward step at 1024×512 (adjoint not run on GPU at that size).

**3D step.** `gnf3d_steady_law_gradient` gives the same gradient for the D3Q19 step
(`run_gnf_channel_3d`, TRT with Λ = 3/16, Guo forcing) with an `LBMLawViscosity` law; the
law receives I1 = γ̇²/2 with γ̇ = √(2 S:S). State per node (f_1..f_19, τ⁺), 20×21 blocks
by ForwardDiff (`gnf3d_linearise`), matrix-free products `gnf3d_jvp!`, `gnf3d_vjp!`.
`GNF3DStepOperator` and `GNFStepOperator` are both `AbstractGNFStepOperator`, so the 2D
solvers apply unchanged; the forward state comes from `run_gnf3d_periodic_steady`. Scope:
halfway bounce-back on voxel solids, body-force-driven periodic box; no Zou–He inlet, no
interpolated walls. Tests: `test/ad/gnf3d_adjoint_test.jl` and parts (c), (d) of
`test/analytical/lbm3d_law_test.jl`. CPU results: K-step and GMRES gradients agree to
5.8e-15; adjoint vs central differences 1.6e-8 and 5.3e-9 (N = 16); LBM vs FV gap 6.7e-3
(N = 16, 53 GMRES iterations) and 1.7e-3 (N = 32, 121), ratio 3.97. GPU parity
`test/analytical/gnf3d_adjoint_gpu.jl` passed 20/20 on an H100 slice (gaps ≤ 5.8e-15);
`benchmarks/lbm3d_law/cost_gnf3d_adjoint.jl` at 64³ on an H100 (`DenseNet` 1-8-8-1,
channel with a sphere): forward 20.7 s, K-step adjoint 17 iterations in 18.9 s, GMRES
adjoint 14,703 iterations in 323 s, 11.2 GB, K-step vs GMRES gap 1.1e-10 (logs in
`benchmarks/lbm3d_law/results/`).

**Calibration and cost scripts** (`benchmarks/validation/gnf_calibration/`, results not
published yet). `calibrate_carreau.jl` fits (ln η∞*, ln k*, n), a = 2 fixed, to
synthetic steady fields at three body forces, with the adjoint gradient and a small BFGS
written in the script: five fixed starts without noise, one start with Gaussian noise of
0.1 %, 1 % and 5 % of the reference velocity (ten seeds per level); it reports parameter
errors, residual, numbers of forward and adjoint solves. `cost_bench.jl` times one
forward solve and one adjoint gradient on grids 32×16 to 256×128 against the 2p forward
solves of a central finite-difference gradient (p = 4 at a = 2.5, p = 3 at the
calibration point). Commands and output columns: the README of each directory.

**Not yet verified.** The CPU/GPU parity testset is skipped without a CUDA device. Only
the 32×16 and 16×8 test grids are covered. Only `x`-periodic, body-force-driven flow.
The Enzyme cross-check runs in the `full` CI job (not on pull requests); locally with
`KRAKEN_ONLY=ad/gnf_adjoint_enzyme_test.jl`.

:::
