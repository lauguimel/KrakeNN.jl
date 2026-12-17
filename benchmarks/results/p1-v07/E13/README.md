# E13 — complete 3D LBM adjoint cost

Status: ready (scaffolding only; Julia execution and parsing not verified).

Claim: compare the cost of the complete KrakeNN 3D network-law gradient with the
forward solve across grid sizes. The old “about one forward” result is not a gate.
`produce.jl` repeats the public stages of
`benchmarks/lbm3d_law/cost_gnf3d_adjoint.jl:54–111`, rather than including its
auto-running `main()` (`:125`). It adds persistent full-precision measurements,
including construction of the velocity objective's right-hand side and the
sensitivity assembly that the historical timer leaves outside its pullback
timer. The geometry and seeded network match `:35–52`.

One row per grid and adjoint solver contains every stage in seconds, the total,
dimensionless total/forward ratio, convergence flags, iterations and residual.
Nonconverged points remain in the data and are drawn separately. The figure
shows the dimensionless cost ratio; the paper and docs use the same CSV.
Any nonconverged solve marks the manifest failed and exits nonzero after export.

CUDA `CUDABackend()`, Float64, full H100 requested. Historical process wall time:
9m33.10s in `benchmarks/lbm3d_law/results/aqua_2026-11-10_cost_h100.txt`, as recorded
in EVIDENCE.md. Future wall time is unknown. The first-call scope is recorded in
the manifest; these are not assumed to be warmed steady-state timings.

Run from the repository root:
`julia --project=. benchmarks/results/p1-v07/E13/produce.jl`.
Then `python3 benchmarks/results/p1-v07/E13/plot.py`.
