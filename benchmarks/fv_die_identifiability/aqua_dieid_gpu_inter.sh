#!/bin/bash -l
# Die identifiability twin (die_gap_eta.jl) inside ONE interactive GPU job.
# Launched from the Aqua login node inside tmux (qsub -I needs a terminal; see README.md).
# 1. env setup inside the job (first job only: online resolve + precompile)
# 2. the standalone CPU gradcheck test, in the background (1 thread)
# 3. die_gap_eta.jl on the GPU with the modes of DIEID_MODES (default sweep:gradcheck)
# Verdict in logs/gpu_<job>/status.txt; the job always ends with exit 0.
source $HOME/kraken_dieid/src/benchmarks/fv_die_identifiability/common.sh
TAG=${PBS_JOBID%%.*}; L=$W/logs/gpu_$TAG; mkdir -p "$L"
HOST=$(hostname -s)
echo "host=$HOST job=$PBS_JOBID start=$(date -Is)" | tee -a "$L/status.txt"
[ "$HOST" = gpu0n001 ] && { echo "gpu0n001 refused (cuInit fails)" | tee -a "$L/status.txt"; exit 0; }
nvidia-smi --query-gpu=name,memory.total,driver_version,mig.mode.current --format=csv,noheader >> "$L/status.txt" || exit 0
job_info "$L/info.txt"
T0=$(date +%s)
setup_env "$L/setup.txt" || { echo "GPU ABORT setup failed (see setup.txt)" | tee -a "$L/status.txt"; exit 0; }

F=0; PIDS=()
if [ "${SKIP_TEST:-0}" != 1 ]; then
  run_test & PIDS+=($!)
fi
MODES=${DIEID_MODES:-sweep:gradcheck}   # ":" separated (qsub -v splits on commas)
run_modes "${MODES//:/,}" || F=$((F+1))
for p in "${PIDS[@]}"; do wait "$p" || F=$((F+1)); done   # run PIDs only, never a bare wait
grep -h -A3 "Test Summary" "$L/fv_die_shape_gradcheck.txt" >> "$L/status.txt" 2>/dev/null
echo "GPU DONE fail=$F total=$(( $(date +%s)-T0 ))s" | tee -a "$L/status.txt"
exit 0   # ends the interactive job and frees the GPU
