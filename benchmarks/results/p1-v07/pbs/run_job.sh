#!/bin/bash
# Invoked by a PBS wrapper; archive, source, environment and depot are private per job.
set -euo pipefail
: "${CAMPAIGN_ROOT:?Use a new absolute campaign directory}"
: "${JULIA_BIN:?Pass the absolute Julia binary, not the juliaup launcher}"
: "${PBS_JOBID:?Run inside a PBS allocation}"
: "${EVIDENCE_ROWS:?Colon-separated row ids}"
MODE=${1:?CPU or CUDA}
HOSTNAME_SHORT=$(hostname -s)
case "$HOSTNAME_SHORT" in gpu0n001*) echo "Forbidden node: $HOSTNAME_SHORT"; exit 9;; esac
case "$CAMPAIGN_ROOT" in /*) ;; *) echo "CAMPAIGN_ROOT must be absolute"; exit 2;; esac
JOB_TAG=${PBS_JOBID%%.*}
JOB_ROOT=$CAMPAIGN_ROOT/jobs/$JOB_TAG
mkdir -p "$CAMPAIGN_ROOT/jobs"
mkdir "$JOB_ROOT"
mkdir "$JOB_ROOT/src" "$JOB_ROOT/logs" "$JOB_ROOT/output"
git get-tar-commit-id < "$CAMPAIGN_ROOT/release.tar" > "$JOB_ROOT/ARCHIVE_COMMIT"
cmp "$CAMPAIGN_ROOT/COMMIT" "$JOB_ROOT/ARCHIVE_COMMIT"
tar -xf "$CAMPAIGN_ROOT/release.tar" -C "$JOB_ROOT/src"
cp "$CAMPAIGN_ROOT/COMMIT" "$JOB_ROOT/src/COMMIT"
SRC=$JOB_ROOT/src
export JULIA_DEPOT_PATH=$JOB_ROOT/depot
export JULIA_CUDA_USE_COMPAT=false
export JULIA_PKG_PRECOMPILE_AUTO=0
export JULIA_NUM_THREADS=${EVIDENCE_THREADS:-8}
export JULIA_NUM_PRECOMPILE_TASKS=${NCPUS:-8}
export OPENBLAS_NUM_THREADS=1
export EVIDENCE_OUTPUT_ROOT=$JOB_ROOT/output
export EVIDENCE_EXECUTION_BACKEND=$MODE
export EVIDENCE_JULIA_BIN=$JULIA_BIN
if [ "$MODE" = CPU ]; then export CUDA_VISIBLE_DEVICES=""; fi
cd "$SRC"
"$JULIA_BIN" --startup-file=no "$SRC/benchmarks/results/p1-v07/pbs/setup.jl" "$SRC" "$JOB_ROOT/env" > "$JOB_ROOT/logs/setup.txt" 2>&1
export JULIA_PKG_OFFLINE=true
ROWS=${EVIDENCE_ROWS//:/ }
OVERALL=0
for ROW in $ROWS; do
    case "$ROW" in E[2-9]|E1[0134]|X[1-9]|X1[01]) ;; *) echo "Unknown row $ROW"; exit 8;; esac
    ENTRY=$SRC/benchmarks/results/p1-v07/$ROW/produce.jl
    ROW_ARGS=()
    if [ "$MODE" = CPU ] && [ "$ROW" = E14 ]; then
        ROW_ARGS=(--merge "${EVIDENCE_E14_A100:?Absolute A100/E14 output directory}" "${EVIDENCE_E14_H100:?Absolute H100/E14 output directory}")
    fi
    printf -v EVIDENCE_COMMAND '%q ' "$JULIA_BIN" --startup-file=no --check-bounds=auto "--project=$JOB_ROOT/env" "$ENTRY" "${ROW_ARGS[@]}"
    export EVIDENCE_COMMAND
    T0=$SECONDS
    set +e
    "$JULIA_BIN" --startup-file=no --check-bounds=auto --project="$JOB_ROOT/env" "$ENTRY" "${ROW_ARGS[@]}" > "$JOB_ROOT/logs/$ROW.txt" 2>&1
    ST=$?
    set -e
    echo "$ROW exit=$ST wall_s=$((SECONDS - T0))" >> "$JOB_ROOT/logs/status.txt"
    if [ "$ST" -ne 0 ]; then OVERALL=1; fi
done
echo "CAMPAIGN JOB DONE exit=$OVERALL" >> "$JOB_ROOT/logs/status.txt"
exit "$OVERALL"
