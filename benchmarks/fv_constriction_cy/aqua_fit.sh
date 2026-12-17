#!/bin/bash -l
# Runs benchmarks/fv_constriction_cy/run_twin_fit.jl inside an Aqua job.
# No job submission here: call it from the job script.
#
# Working directory (WORKDIR, default the current directory) must contain
#   src/   a git archive of this branch (repository root)
#   env/   a Julia project that develops src/ (env/Manifest.toml present;
#          CUDA.jl and CUDSS.jl in it for CYFIT_BACKEND=cuda)
# Outputs go to $WORKDIR/out/<CYFIT_TAG>/ (history.csv, result.toml) unless
# CYFIT_OUT is set. Every CYFIT_* variable of the environment is passed
# through (see run_twin_fit.jl).
# Settings from the environment:
#   JULIA_BIN        Julia binary (required)
#   JULIA_DEPOT_PATH default $WORKDIR/depot
#   JULIA_CPU_FLAGS  extra Julia flags, default empty; on a CPU node with
#                    Julia 1.12 use JULIA_CPU_FLAGS="-C x86-64-v3" (the native
#                    AVX-512 target has crashed or returned wrong adjoint
#                    gradients there).
set -o pipefail
W=${WORKDIR:-$PWD}
cd "$W" || exit 2
if [ -z "${JULIA_BIN:-}" ] || [ ! -x "$JULIA_BIN" ]; then
    echo "JULIA_BIN is not set or not executable"; exit 6
fi
[ -d src ] || { echo "src/ missing in $W"; exit 3; }
[ -f env/Manifest.toml ] || { echo "env/Manifest.toml missing in $W"; exit 3; }
case "$(hostname -s)" in
    gpu0n001*) echo "refusing gpu0n001: cuInit fails on that node"; exit 4 ;;
esac
export JULIA_DEPOT_PATH=${JULIA_DEPOT_PATH:-$W/depot}
export JULIA_CUDA_USE_COMPAT=false
export JULIA_PKG_OFFLINE=true
export JULIA_PKG_PRECOMPILE_AUTO=0
export JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-1}
export CYFIT_OUT=${CYFIT_OUT:-$W/out}
JULIA_CPU_FLAGS=${JULIA_CPU_FLAGS:-}
if [ "${CYFIT_BACKEND:-cpu}" = "cuda" ]; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || exit 1
fi
mkdir -p logs
TAG=${PBS_JOBID%%.*}
TAG=${TAG:-manual}
LOG=logs/cyfit_fit_${CYFIT_TAG:-run}_$TAG.txt
echo "cyfit twin fit on $(hostname -s), start $(date -Is), julia $JULIA_BIN flags '$JULIA_CPU_FLAGS'"
env | grep '^CYFIT_' | sort
# shellcheck disable=SC2086
"$JULIA_BIN" --startup-file=no $JULIA_CPU_FLAGS --project=env \
    src/benchmarks/fv_constriction_cy/run_twin_fit.jl 2>&1 | tee "$LOG"
st=${PIPESTATUS[0]}
echo "CYFIT_FIT exit=$st end $(date -Is) log $LOG"
exit "$st"
