# X8 — GNF natural-convection comparison

Status: ready (scaffolding only; Julia parsing/execution not verified).

Claim: compare the natural-convection Nusselt number against Turan et al.
(2011), DOI 10.1016/j.jnnfm.2011.06.003, and distinguish converged from failing
cases. The existing `run_turan_comparison` writes a temporary CSV; the wrapper
normalizes it into the single canonical CSV and records its return status.
A failed comparison still exports its data before returning a nonzero exit.
The plot shows dimensionless relative heat-transfer errors by grid and case,
with unconverged measurements marked separately; reference reading uncertainty
and provenance remain in CSV, not silently treated as exact analytical data.

Sources: `benchmarks/validation/natconv_gnf/run_turan_comparison.jl:16–29`
(six reference cases); `:80–130` (reusable exporter and stopping rules);
`:135–152` (guarded main). No guessed API/path. No input results are copied from
historical CSVs. `EVIDENCE_X8_GRIDS` overrides the default 64,128,256.

CUDA `CUDABackend()`, Float64, A100. Recorded run: about 20 min, per EVIDENCE.md
and `benchmarks/validation/natconv_gnf/results/turan_comparison.csv`.
Future wall time is unknown.

Run: `julia --project=. benchmarks/results/p1-v07/X8/produce.jl`.
Plot: `python3 benchmarks/results/p1-v07/X8/plot.py`.
