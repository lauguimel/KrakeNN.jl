# v0.7 evidence campaign — P1-E2

This directory prepares the frozen E1–E14 and X1–X11 evidence list shared by
the KrakeNN software paper and documentation. It contains producers and
renderers, not new measured results. The coordinator runs it on the v0.7
release candidate on Aqua after the required integrations and exports exist.
No historical number is treated as a release measurement. The scope comes
from `kraken-research/kraken-jl-paper/EVIDENCE.md` (frozen 2026-11-16).

## Layout

```text
E1/README.md                      manual release-checked diagram
{E2..E14,X1..X11}/produce.jl       one numerical entry point per result
{E2..E14,X1..X11}/plot.py          one CSV -> paper.pdf and docs.svg
{E2..E14,X1..X11}/README.md        protocol, dependencies, source locations
common.jl                        CSV and provenance helpers
plot_common.py, tokens.toml       shared matplotlib vector rendering style
parse_all.jl                     syntax-only Julia check
pbs/                             CPU/A100/H100 jobs and private setup
CAMPAIGN.md                      archive preparation and exact run list
```

Each completed producer writes one canonical `data.csv` and `manifest.toml`.
Fields are flattened into the same CSV with coordinates and masks; row READMEs
document their columns. Temporary upstream output is not a second evidence
dataset. The default destination is this row's directory; set
`EVIDENCE_OUTPUT_ROOT=/absolute/new/output` to write `<output>/<id>/` instead.
Existing canonical data is protected against overwrite. A process that fails
after starting can leave a manifest with `status = "started"`; this is not a
successful result. Inspect exit status, numerical convergence fields and
manifest together. A completed export can legitimately contain failing cases.

## Index

“Ready” means the scaffold has an identified code path and export, not that
Julia parsing, numerical correctness or rendering has been verified. Every
producer still needs the Aqua checks below. A dependency marked “needs new
export” fails explicitly rather than copying old measurements.

| ID | Retained claim / measurement | Status |
|---|---|---|
| E1 | Shared implemented law interface and framework | diagram only |
| E2 | Spatial 3D LBM viscosity sensitivity around an obstacle | ready |
| E3 | Direct-cuDSS cavity convergence and factorisation reuse | ready |
| E4 | Coupled/segregated heated-flow temperature comparison | needs new export: release reference fields |
| E5 | Supported ONNX import errors, CPU FV solve and gradient | ready |
| E6 | Directional network-gradient finite-difference sweep | ready |
| E7 | LBM/FV network-gradient refinement | ready |
| E8 | Explicitly scoped CPU/GPU gradient checks | ready |
| E9 | Matched formula/network update and solve costs | ready |
| E10 | Classical-law channel accuracy under refinement | ready |
| E11 | LBM/FV channel-velocity refinement | ready |
| E12 | Grounded and floating glacier training misfits and fields | needs branch `feat/ssa-glacier-v07` merged; prepared inputs and three capped-run settings |
| E13 | Complete 3D LBM gradient cost / forward cost | ready; recheck after agreed performance integration |
| E14 | Throughput by dimension, precision, network and hardware | needs branch `perf/lbm3d-throughput` merged; throughput driver import |
| X1 | Classical-cavity reference errors | needs new export: converged cavity protocol |
| X2 | Confined STL-sphere drag comparison | ready |
| X3 | Thermal-LBM heat-transfer sweep and fields | needs new export: full thermal sweep protocol |
| X4 | FVFD viscoelastic near-wall refinement | ready |
| X5 | Constitutive shear, channel and extension responses | ready |
| X6 | Viscoelastic-cylinder drag versus RheoTool | ready |
| X7 | Electroconvection growth-rate onset bracket | ready |
| X8 | GNF natural-convection successes and failures | ready |
| X9 | FV3D flow, energy and adjoint evidence | ready |
| X10 | Synthetic calibration loss reduction and PIV showcase | needs new export: missing full showcase |
| X11 | Passed/failed/broken/skipped/unexecuted validation inventory | ready |

E7 and E11 compare 3D LBM against a 2D FV plane channel; they do not establish
agreement between two independently varying 3D flows. E8 reports the checks
actually performed, including separately tested FV terms and transposed solve.
E12 must retain floating-ice deterioration alongside grounded improvement.

## Manifest

`common.jl` records `id`, full `commit`, `commit_source`, `julia_version`,
`backend`, `gpu_name` (from CUDA), `gpu_memory_bytes`, `cuda_visible_devices`,
`mig_allocation`, `precision`, `date_utc`, `command`, `job_id` (`PBS_JOBID` or
`none`), `hostname`, `julia_project`, `environment_manifest_sha256`,
`script_sha256`, `stopping_criteria`, and `status`. On export it adds
`data_sha256`, `finished_utc` and `wall_seconds`, plus row-specific settings
and convergence information. The runtime project's `Manifest.toml` remains
in the job directory; retain it with the data and logs. Supply
`EVIDENCE_MIG_ALLOCATION` when a MIG slice is allocated; never infer full-card
timings from a slice.

In a checkout the commit is read by `git rev-parse HEAD` at run time. A
`git archive` contains no `.git`, so the archived execution reads `COMMIT`,
written with that command during preparation and checked against
`git get-tar-commit-id` by every job. The manifest states which route was
used; it never silently reads a surrounding repository. `script_sha256`
identifies the producer text independently of the source commit.

## Run one row

Use the archive/private-environment instructions in [CAMPAIGN.md](CAMPAIGN.md).
Inside an appropriate Aqua allocation, with `JOB_ROOT` and `JULIA_BIN` set:

```bash
export JULIA_CUDA_USE_COMPAT=false
export EVIDENCE_OUTPUT_ROOT="$JOB_ROOT/output"
"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$JOB_ROOT/src/benchmarks/results/p1-v07/E13/produce.jl"
python3 "$JOB_ROOT/src/benchmarks/results/p1-v07/E13/plot.py" --data "$JOB_ROOT/output/E13/data.csv" --output "$JOB_ROOT/output/E13"
```

Python requires 3.11+ (standard-library TOML reader) and matplotlib. No data
file other than the canonical CSV is read by the renderer; `tokens.toml` is
style configuration. The same figure is saved to both vector formats. The
campaign-local style exists because this checkout has no
`viz/style/tokens.toml`; colours, fonts and sizes are centralized here.

Before any computation, check all Julia files without executing them:

```bash
julia --startup-file=no benchmarks/results/p1-v07/parse_all.jl
```

This checks syntax only. It cannot establish that an API is available or that
a result converges. No Julia process, plot execution, package installation,
network access or job submission was used to prepare this scaffolding.
