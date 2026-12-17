# Linear solvers and preconditioners

**What it is for.** Each [Newton](fv-newton.md) step solves one large sparse linear
system, `J ΔU = −R`, and the gradient solves one more with `Jᵀ`. This page says which
solver does it in 2D and in 3D, how to choose another, and what was tried and failed.

```@raw html
<div align="center">
  <img src="../assets/figures/methods/fv-linear-solvers.svg" alt="Decision tree: the linsolve keyword selects sparse LU on the CPU (default, 2D and 3D), cuDSS LU on the GPU, or GMRES with a preconditioner; with GMRES, precond = :auto picks ILU(0) in 2D, Vanka multigrid in 3D, LSC blocks in 3D with energy." width="100%"/>
</div>
```

## Why this system is hard

Order the unknowns as velocity, then pressure. The Jacobian has a block form

```math
J = \begin{pmatrix} A & G \\ D & C \end{pmatrix},
```

where `A` couples velocities (convection and viscosity), `G` is the pressure gradient,
`D` the divergence, and `C` a small block left by the Rhie–Chow face velocity. With `C`
nearly zero this is a **saddle-point** system: pressure has almost no equation of its
own, which simple iterative methods handle poorly.

## Direct factorisation (the default)

A direct solver writes `J` as a product of a lower and an upper triangular matrix
(*LU factorisation*); solving is then two cheap triangular sweeps. The pattern of `J`
never changes, so the analysis is done once and each Newton step only recomputes the
numbers. The same factors serve the [adjoint](gradients.md).

- `CPUBackendTag()` (default, 2D and 3D): sparse LU on the CPU (UMFPACK).
- `CUDABackendTag()`: sparse LU on an NVIDIA GPU with cuDSS (`using CUDA, CUDSS`,
  arrays moved with `to = CuArray`).

The price is memory: the factors fill in far beyond the non-zeros of `J`, and in 3D they
grow faster than the number of cells, to about 25 GB at 48³ cells.

## GMRES with a preconditioner (opt-in)

GMRES [Saad and Schultz (1986)](@cite saad1986gmres) is an iterative (*Krylov*) method:
it builds the solution from repeated products `J v` and keeps the combination with the
smallest residual. It stores `J` and a few vectors, no factors. A **preconditioner** is a
cheap approximate inverse of `J`, applied at each iteration; a good one keeps the
iteration count low as the grid grows. `KrylovBackendTag()` runs restarted GMRES on the
CPU or the GPU, to a loose tolerance in Newton steps (an *inexact Newton* method) and a
tight one in the adjoint.

| `precond =` | Approximates | Chosen by `:auto` for |
|---|---|---|
| `:ilu0` | whole `J`, incomplete LU | 2D |
| `:vanka` | `J` by multigrid, cell by cell | 3D |
| `:mg` with LSC blocks | `A` and `S` separately | 3D with energy |
| `:simple` | `A` and `S`, SIMPLE-style | never |

- **ILU(0)** (*incomplete LU*): an LU that keeps only the non-zero positions of `J`;
  the Rhie–Chow pressure entries keep it from breaking down.
- **Vanka multigrid** [Vanka (1986)](@cite vanka1986block): a multigrid cycle on the
  whole coupled system (*multigrid*: smooth the error on the fine grid, correct it on
  coarser grids), whose smoother solves a small saddle-point problem around each pressure
  cell. `:auto` uses damping 0.5 and constant interpolation between grids.
- **LSC blocks** [Elman et al. (2006)](@cite elman2006block): treat the velocity block
  `A` and the pressure *Schur complement* `S = C − D A⁻¹ G` (the pressure equation left
  after eliminating velocity) separately; `S` is approximated by least-squares
  commutators, and each block gets multigrid cycles.

```julia
s = fv_newton_solver(prob)                                    # sparse LU, CPU
s = fv_newton_solver(prob; to = CuArray, linsolve = CUDABackendTag())  # cuDSS, GPU
s = fv_newton_solver(prob; linsolve = KrylovBackendTag())     # GMRES, precond = :auto
```

## What we tried and why it fails

- **ILU(0) in 3D.** Correct, but the GMRES iteration count grows with the grid and hits
  the iteration cap at 32³ on the GPU. Dropping fill-in loses the long-range pressure
  coupling, and that loss grows with the grid.
- **Block SIMPLE, with or without multigrid.** Its pressure approximation
  `C − D diag(A)⁻¹ G` behaves like a Laplacian, while the true `S` behaves like a mass
  matrix in slow flow and is dominated by convection at moderate Reynolds number. The
  mismatch grows with the grid, so the iteration count roughly doubles at each
  refinement. Making the inner solves more exact made it worse.
- **Vanka multigrid, outside its tuning.** Damping 0.7 fails on a body-force duct;
  trilinear interpolation (the default of an explicit `precond = :vanka`) has not passed
  the 3D gates; it stops converging between Reynolds numbers of about 250 and 415 at 32³.
- **Direct solver in large 3D cases.** Memory, see above.
- **GMRES in 2D.** No test runs it yet; in 2D the direct solver is the tested path.
- **Float32.** The FV solvers run in Float64 only.

## Where it is in the code

`fv_newton_solver(prob; linsolve)` picks the branch; `KrylovBackendTag` holds the GMRES
and preconditioner options. Measurements: `benchmarks/fv3d/README.md` in the repository.

```@raw html
<details><summary>How this is tested</summary>
```

`test/analytical/incns_fv3d_krylov_test.jl` (GMRES and every preconditioner against the
direct solver, 3D, including the adjoint), `test/analytical/incns_fv3d_thermal_test.jl`
(3D with energy), `test/analytical/incns_fv_newton_gpu.jl` (cuDSS).

```@raw html
</details>
```
