#!/bin/bash -l
# Runs test/analytical/fv_constriction_cy_test.jl (CPU) inside an Aqua job.
# No job submission here: call it from the job script.
#
# Working directory (WORKDIR, default the current directory) must contain
#   src/   a git archive of this branch (repository root)
#   env/   a Julia project that develops src/ (env/Manifest.toml present)
# Settings from the environment:
#   JULIA_BIN        Julia binary (required)
#   JULIA_DEPOT_PATH default $WORKDIR/depot
#   JULIA_CPU_FLAGS  extra Julia flags, default "-C x86-64-v3": on the AVX-512
#                    CPU nodes Julia 1.12 with the native target has crashed or
#                    returned wrong adjoint gradients; set JULIA_CPU_FLAGS=""
#                    to use the native target.
set -o pipefail
W=${WORKDIR:-$PWD}
cd "$W" || exit 2
if [ -z "${JULIA_BIN:-}" ] || [ ! -x "$JULIA_BIN" ]; then
    echo "JULIA_BIN is not set or not executable"; exit 6
fi
[ -d src ] || { echo "src/ missing in $W"; exit 3; }
[ -f env/Manifest.toml ] || { echo "env/Manifest.toml missing in $W"; exit 3; }
export JULIA_DEPOT_PATH=${JULIA_DEPOT_PATH:-$W/depot}
export JULIA_PKG_OFFLINE=true
export JULIA_PKG_PRECOMPILE_AUTO=0
export JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-1}
if [ -z "${JULIA_CPU_FLAGS+x}" ]; then
    JULIA_CPU_FLAGS="-C x86-64-v3"
fi
mkdir -p logs
TAG=${PBS_JOBID%%.*}
TAG=${TAG:-manual}
LOG=logs/cyfit_test_$TAG.txt
echo "cyfit test on $(hostname -s), start $(date -Is), julia $JULIA_BIN flags '$JULIA_CPU_FLAGS'"
# shellcheck disable=SC2086
"$JULIA_BIN" --startup-file=no $JULIA_CPU_FLAGS --project=env \
    src/test/analytical/fv_constriction_cy_test.jl 2>&1 | tee "$LOG"
st=${PIPESTATUS[0]}
echo "CYFIT_TEST exit=$st end $(date -Is) log $LOG"
exit "$st"
