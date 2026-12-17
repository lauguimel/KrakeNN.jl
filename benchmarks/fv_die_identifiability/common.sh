# Sourced by aqua_dieid_gpu_inter.sh (never run on the login node).
# Layout on Aqua: ~/kraken_dieid/{src, COMMIT, env_gpu, depot_gpu, logs};
# src = rsync of the worktree (this file lives in src/benchmarks/fv_die_identifiability).
# The GPU env is resolved ONLINE inside the first job (network needed on the
# compute node for that step only) and precompiled once (env_gpu/.ready).
W=${W:-$HOME/kraken_dieid}
KIND=gpu
JB=${JB:-$HOME/.julia/juliaup/julia-1.12.5+0.x64.linux.gnu/bin/julia}  # direct binary, not juliaup
ENVD=$W/env_$KIND
export JULIA_CUDA_USE_COMPAT=false
export JULIA_PKG_PRECOMPILE_AUTO=0
export JULIA_PKG_OFFLINE=true
export JULIA_NUM_PRECOMPILE_TASKS=${NCPUS:-4}
export JULIA_DEPOT_PATH=$W/depot_$KIND          # private depot (shared ~/.julia hung on Lustre)
# Julia 1.12.5 native code on AVX-512 Aqua CPUs crashed LLVM or gave wrong
# adjoint gradients: every Julia call of this folder uses -C x86-64-v3.
JCPU=${JCPU--C x86-64-v3}
J="$JB --startup-file=no $JCPU --project=$ENVD"

write_project() {
  mkdir -p "$ENVD"
  cat > "$ENVD/Project.toml" <<'TOML'
[deps]
CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
CUDSS = "45b445bb-4962-46a0-9369-b4df9d0f772e"
ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
KernelAbstractions = "63c18a36-062a-441e-b654-da1e3ab1ce7c"
KrakeNN = "b9c8ae56-6711-4442-a2ee-93cdf3c40864"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
TOML = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[compat]
CUDA = "6"
CUDSS = "1"
TOML
}

# setup_env LOGFILE : once per env (env/.ready marker), inside the job.
setup_env() {
  local log=$1 t0 rc
  t0=$(date +%s)
  if [ -f "$ENVD/.ready" ]; then
    echo "setup skipped (ready) $ENVD" >> "$log"; echo "setup rc=0 t=0s (ready)" >> "$L/status.txt"; return 0
  fi
  mkdir "$ENVD.lock" 2>/dev/null || { echo "setup lock $ENVD.lock held, abort" >> "$log"; echo "setup rc=9 lock" >> "$L/status.txt"; return 9; }
  write_project
  JULIA_PKG_OFFLINE=false $J -e "using Pkg; Pkg.develop(path=\"$W/src\"); Pkg.instantiate(); Pkg.precompile(); Pkg.status();
    using KrakeNN, CUDA, CUDSS, ForwardDiff;
    println(\"KrakeNN \", pkgversion(KrakeNN), \" CUDA \", pkgversion(CUDA), \" CUDSS \", pkgversion(CUDSS));
    println(\"functional \", CUDA.functional()); CUDA.functional() && CUDA.precompile_runtime()" >> "$log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] && touch "$ENVD/.ready"
  rmdir "$ENVD.lock"
  echo "setup rc=$rc t=$(( $(date +%s)-t0 ))s" >> "$L/status.txt"
  return $rc
}

# run_test : the standalone CPU gradcheck (test/fv_die_shape_gradcheck.jl), 1 thread.
run_test() {
  local t1 r
  t1=$(date +%s)
  ( cd "$W/src" || exit 2
    JULIA_NUM_THREADS=1 $J test/fv_die_shape_gradcheck.jl ) > "$L/fv_die_shape_gradcheck.txt" 2>&1
  r=$?
  echo "fv_die_shape_gradcheck rc=$r t=$(( $(date +%s)-t1 ))s" >> "$L/status.txt"
  return $r
}

# run_modes MODES : die_gap_eta.jl on the GPU, one Julia process, outputs in $L/out.
run_modes() {
  local t1 r
  t1=$(date +%s)
  mkdir -p "$L/out"
  ( cd "$W/src" || exit 2
    KRAKEN_DIEID_BACKEND=cuda KRAKEN_DIEID_OUT="$L/out" KRAKEN_DIEID_COMMIT="$(cat "$W/COMMIT" 2>/dev/null)" \
      $J benchmarks/fv_die_identifiability/die_gap_eta.jl "$1" ) > "$L/die_gap_eta.txt" 2>&1
  r=$?
  echo "die_gap_eta modes=$1 rc=$r t=$(( $(date +%s)-t1 ))s" >> "$L/status.txt"
  cat "$L/out/status_modes.txt" >> "$L/status.txt" 2>/dev/null
  return $r
}

job_info() {  # $1 = info file
  { echo "job=$PBS_JOBID host=$(hostname -s) commit=$(cat "$W/COMMIT" 2>/dev/null)"; date -Is
    echo "julia=$JB jcpu=$JCPU"; echo "depot=$JULIA_DEPOT_PATH"; lscpu | grep "Model name"; } > "$1"
}
