# Aqua run list — coordinator only

Nothing in this document was submitted or run during P1-E2. Execute only after
the final v0.7 release candidate includes this campaign, glacier/performance
integrations, and the exports marked missing in the index. “Unknown” below
is a missing wall-time measurement, not a prediction. Allocate GPUs with
`CUDABackend()`; do not use a login node for numerical work.

## Prepare one immutable release archive

Use a clean coordinator checkout at the release commit, not this worktree's
current development HEAD. The entire tracked tree is archived: producers
reuse source, fixtures, reference data and benchmark scripts. Paths here are
coordinator-selected locations, not alleged existing folders.

On the machine holding the release checkout, set `RELEASE_TREE` to it and
`CAMPAIGN_ROOT` to a **new** absolute staging directory outside the checkout:

```bash
export RELEASE_TREE=/absolute/path/to/release-checkout
export CAMPAIGN_ROOT=/absolute/path/to/new/p1-v07-campaign
mkdir "$CAMPAIGN_ROOT"
git -C "$RELEASE_TREE" rev-parse HEAD > "$CAMPAIGN_ROOT/COMMIT"
git -C "$RELEASE_TREE" archive --format=tar --output="$CAMPAIGN_ROOT/release.tar" HEAD
git get-tar-commit-id < "$CAMPAIGN_ROOT/release.tar" > "$CAMPAIGN_ROOT/ARCHIVE_COMMIT"
cmp "$CAMPAIGN_ROOT/COMMIT" "$CAMPAIGN_ROOT/ARCHIVE_COMMIT"
mkdir "$CAMPAIGN_ROOT/staging"
tar -xf "$CAMPAIGN_ROOT/release.tar" -C "$CAMPAIGN_ROOT/staging"
```

Transfer this directory to a fresh Aqua location by the coordinator's normal
transfer procedure. On Aqua set `CAMPAIGN_ROOT` to that absolute location
and `JULIA_BIN` to an existing absolute Julia 1.11/1.12 binary, **not** the
juliaup launcher. No transfer or package installation is performed here.
The copied staging tree only supplies job launchers. Every job independently
verifies and extracts `release.tar` into `jobs/<PBS id>/src/`, builds its
environment under `jobs/<id>/env/`, and uses `jobs/<id>/depot/` exclusively.
Package resolution and precompilation occur inside the allocation; source
Project.toml is not edited. Dependencies and compatibility bounds come from
the release root/test projects plus cuDSS, Optim, ProtoBuf and LinearSolve weak dependencies.
Retain the generated environment lock file to reproduce resolved versions.

## Preflight and submissions

Run the syntax check once on Aqua (no simulations or package loading):

```bash
"$JULIA_BIN" --startup-file=no "$CAMPAIGN_ROOT/staging/benchmarks/results/p1-v07/parse_all.jl"
```

The cheap CPU rows E5,E6,E7,E10,E11 share exactly one job. All other commands
below are separate jobs, selected from the run table after their blockers are
resolved. Set `EVIDENCE_ROWS` to the row id and choose the wrapper indicated:

```bash
qsub -P UXJFSK0637 -v CAMPAIGN_ROOT,JULIA_BIN "$CAMPAIGN_ROOT/staging/benchmarks/results/p1-v07/pbs/cpu.pbs"
export EVIDENCE_ROWS=E13
qsub -P UXJFSK0637 -v CAMPAIGN_ROOT,JULIA_BIN,EVIDENCE_ROWS "$CAMPAIGN_ROOT/staging/benchmarks/results/p1-v07/pbs/h100.pbs"
```

All wrappers also contain `#PBS -P UXJFSK0637`. A100 is pinned to `gpu0n009`
(existing `benchmarks/fv_c4/c4_gpu.pbs:3`); H100 to `gpu1n007` (recorded in
`benchmarks/lbm3d_law/results/aqua_2026-11-10_cost_h100.txt:1`). No job requests
`gpu0n001`; the common launcher refuses that hostname before setup or runs.
These recorded node names are not a current availability check. If scheduling
properties change, the coordinator must update the node selection, retaining
the exclusion. Four-hour GPU and three-hour CPU limits are allocation budgets,
not measured campaign times; setup also consumes that budget. E14's old H100
run hit its one-hour limit, so it must not inherit that old limit.

Optional row inputs/settings must be explicitly added to the `qsub -v` list;
PBS does not automatically inherit unlisted environment variables. In
particular E4/E12 need their row READMEs' input settings. Do not submit blocked
rows merely to observe the expected error.

## Exact numerical entry points

These commands run inside the job, where `SRC=$JOB_ROOT/src`, private
`JULIA_DEPOT_PATH` and `EVIDENCE_OUTPUT_ROOT=$JOB_ROOT/output` have been set.
They are listed once per row for reproducibility. Use the wrapper selection
to schedule the appropriate GPU. All times are historical observations from
the frozen EVIDENCE.md and its cited logs, never v0.7 estimates.

| ID | Resource / wrapper | Expected wall time / historical context | Exact command |
|---|---|---|---|
| E1 | CPU drawing | unknown | Manual release-checked diagram; no numerical command |
| E2 | H100 / h100.pbs | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E2/produce.jl"` |
| E3 | A100 / a100.pbs | unknown; forward 61.74 s, first gradient ≤3.823 s | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E3/produce.jl"` |
| E4 | H100 / h100.pbs | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E4/produce.jl"` |
| E5 | CPU / shared cpu.pbs | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E5/produce.jl"` |
| E6 | CPU / shared cpu.pbs | unknown total; 29.7–54.1 s/file including compilation | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E6/produce.jl"` |
| E7 | CPU / shared cpu.pbs | unknown total; files 37.3/54.1 s | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E7/produce.jl"` |
| E8 | H100 / h100.pbs | unknown total; old NN files 4m55.8s/58.7s | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E8/produce.jl"` |
| E9 | H100 / h100.pbs | unknown; incomplete old files 4m55.8s/58.7s | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E9/produce.jl"` |
| E10 | CPU / shared cpu.pbs | unknown total; files 69.2/79.8 s | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E10/produce.jl"` |
| E11 | CPU / shared cpu.pbs | unknown total; files as E7 | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E11/produce.jl"` |
| E12 | H100 / h100.pbs | unknown; old A0 process 1m01.01s | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E12/produce.jl"` |
| E13 | H100 / h100.pbs | unknown; old process 9m33.10s | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E13/produce.jl"` |
| E14 | A100 and H100 / respective wrappers, separate jobs | unknown; old H100 stopped at 1h00m38s | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E14/produce.jl"` |
| X1 | H100 / h100.pbs | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X1/produce.jl"` |
| X2 | H100 / h100.pbs | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X2/produce.jl"` |
| X3 | H100 / h100.pbs | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X3/produce.jl"` |
| X4 | H100 / h100.pbs | unknown total; old CSV cases 21–49 s | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X4/produce.jl"` |
| X5 | H100 / h100.pbs | unknown GPU; historical CPU 1–few minutes | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X5/produce.jl"` |
| X6 | A100 / a100.pbs | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X6/produce.jl"` |
| X7 | H100 / h100.pbs | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X7/produce.jl"` |
| X8 | A100 / a100.pbs | about 20 min historical | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X8/produce.jl"` |
| X9 | H100 / h100.pbs | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X9/produce.jl"` |
| X10 | H100 / h100.pbs (full showcase); tiny fixture CPU | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X10/produce.jl"` |
| X11 | H100 / h100.pbs (CPU full suite plus explicit GPU records) | unknown | `"$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/X11/produce.jl"` |

To submit the full unblocked GPU subset without repeated hand-edited commands,
the coordinator can set one row id before each submission (the literal list
must be updated after resolving blockers):

```bash
for EVIDENCE_ROWS in E2 E8 E9 E13 X2 X4 X5 X7 X9 X11; do
    export EVIDENCE_ROWS
    qsub -P UXJFSK0637 -v CAMPAIGN_ROOT,JULIA_BIN,EVIDENCE_ROWS "$CAMPAIGN_ROOT/staging/benchmarks/results/p1-v07/pbs/h100.pbs"
done
for EVIDENCE_ROWS in E3 X6 X8; do
    export EVIDENCE_ROWS
    qsub -P UXJFSK0637 -v CAMPAIGN_ROOT,JULIA_BIN,EVIDENCE_ROWS "$CAMPAIGN_ROOT/staging/benchmarks/results/p1-v07/pbs/a100.pbs"
done
```

E14 must be submitted once on each card after the performance integration.
Use `export EVIDENCE_ROWS=E14` and the A100/H100 submission command above once
per card. Keep the two `jobs/<id>/output/E14/` bundles. After both complete,
submit a merge-only CPU job using their absolute output directories:

```bash
export EVIDENCE_ROWS=E14
export EVIDENCE_E14_A100=/absolute/campaign/jobs/A100_JOB/output/E14
export EVIDENCE_E14_H100=/absolute/campaign/jobs/H100_JOB/output/E14
qsub -P UXJFSK0637 -v CAMPAIGN_ROOT,JULIA_BIN,EVIDENCE_ROWS,EVIDENCE_E14_A100,EVIDENCE_E14_H100 "$CAMPAIGN_ROOT/staging/benchmarks/results/p1-v07/pbs/cpu.pbs"
```

This is the same entry point in merge mode; it performs no simulation. It
checks identical commits/schema, both precisions and the two card families,
and records input hashes/manifests before writing the one final E14 dataset.
The launcher executes `"$JULIA_BIN" --startup-file=no --check-bounds=auto
--project="$JOB_ROOT/env" "$SRC/benchmarks/results/p1-v07/E14/produce.jl"
--merge "$EVIDENCE_E14_A100" "$EVIDENCE_E14_H100"`. Point the E14 plotter at
the merge job's `$JOB_ROOT/output/E14/data.csv`. A partial or failed
hardware run cannot silently become a completed cross-card comparison.

## Harvest and render

Retain every job's `output/<id>/`, `logs/`, `env/Manifest.toml`, `COMMIT` and
`ARCHIVE_COMMIT`. `logs/status.txt` records exit codes and wall times and ends
with `CAMPAIGN JOB DONE`. A missing completion line indicates interrupted work.
Read nonzero exits and per-row convergence fields before using a figure.
Some rows deliberately preserve failed/nonconverged cases; removing them would
change the evidence scope. Do not call a missing dataset a skipped test.

Render later on a machine with Python 3.11+ and matplotlib already available:

```bash
python3 "$SRC/benchmarks/results/p1-v07/E13/plot.py" --data "$JOB_ROOT/output/E13/data.csv" --output "$JOB_ROOT/output/E13"
```

Change E13 to the retained row id. Renderers read only its CSV for numerical
content; neither an old log, a manually typed number nor a live simulation is
an additional plotting input. Publication requires visual review; Python
syntax compilation alone does not verify a figure's appearance.
