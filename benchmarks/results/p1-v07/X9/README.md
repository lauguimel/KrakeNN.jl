# X9 — FV3D flow, energy and adjoint outcomes

Status: ready (scaffolding only; Julia parsing/execution not verified).

Claim: populate the FV validation record with flow/energy manufactured-solution
checks, heated-duct checks and adjoint parity. Each existing script runs in an
isolated Julia child because it calls `exit()`. All TOML leaves are flattened
into one CSV (`benchmark,metric,index,value,value_type,status`), including failed
gates, skipped out-of-memory cases and reference limitations. `index` preserves
array nesting; `metric` preserves dictionary nesting. The figures show selected
dimensionless error measurements; a failed process is named in the title.
Full gate detail remains in the CSV. A missing result file is unexecuted,
never a passing check. The wrapper exports before returning an error.

Verified source paths/APIs: `benchmarks/fv3d/fv3d_common.jl:162–171` defines
`FV3D_OUT` and TOML output. `v0p_mms.jl:158–171`,
`v0p_energy_mms.jl:187–198`, `v4_heated_duct.jl:299–300` write then exit.
`i2_adjoint_measure.jl:215–230` supplies the adjoint check missing from the three
primary scripts in EVIDENCE.md. No guessed API/path. New entry point includes
these scripts through separate Julia processes; existing files are unchanged.

CUDA backend (`FV3D_BACKEND=cuda`; upstream CuArray/cuDSS), Float64, H100.
Wall time: unknown (EVIDENCE.md). Default grids and gates stay upstream-owned;
all explicit `FV3D_*` environment overrides are recorded in manifest. Temporary
upstream TOMLs are normalized and discarded; the CSV is authoritative. Each
child diagnostic log is retained as `<benchmark>.log` beside the manifest;
these logs are not additional canonical datasets. Nonzero child exits mark
the manifest failed before the wrapper exits nonzero.

Run: `julia --project=. benchmarks/results/p1-v07/X9/produce.jl`.
Plot: `python3 benchmarks/results/p1-v07/X9/plot.py`.
