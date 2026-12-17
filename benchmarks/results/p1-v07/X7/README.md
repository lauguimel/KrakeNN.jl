# X7 — electroconvection onset bracket

Status: ready (scaffolding only; Julia parsing/execution not verified).

Claim: determine the sign change of the electroconvection growth rate as the
dimensionless electric control T increases. The producer calls the existing
public `run_electroconvection_2d` and includes `benchmarks/ehd/tc_sweep.jl` for its
guarded helper definitions. It persists all speed histories and the late-window
logarithmic slope in one CSV, replacing the old hardcoded figure arrays.
The figure draws one fitted growth rate per control; it does not interpolate
or assert a critical value. Positive/negative values bound onset only when
the chosen history is long enough for the linear-growth interpretation.

Source: `benchmarks/ehd/tc_sweep.jl:71–96` defines the late-window estimator;
`:154–168` sets the default physical/numerical options; `:178–184` is the public
solver call; `:212–214` guards `main()`. No guessed API/path. These source
defaults are the prospective campaign settings, not recovered historical
inputs (the missing old raw sweep cannot be reconstructed).

CUDA `CUDABackend()`, Float64, H100. Wall time: unknown (EVIDENCE.md).
Environment overrides: `EVIDENCE_X7_GRID`, `EVIDENCE_X7_T`,
`EVIDENCE_X7_CYCLES`, `EVIDENCE_X7_GROWTH_WINDOW`; actual settings are in CSV
and stopping criteria in manifest.

Run: `julia --project=. benchmarks/results/p1-v07/X7/produce.jl`.
Plot: `python3 benchmarks/results/p1-v07/X7/plot.py`.
