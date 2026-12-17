#!/bin/bash -l
# Builds the private Julia environment of the throughput benchmark.
# Called by throughput.pbs inside a GPU job when $WORKDIR/env/.ready is missing.
# Never run it on a login node (precompilation there has hung for hours).
# Does not modify src_perf/Project.toml; no Manifest is uploaded, Pkg resolves here.
set -e
WORKDIR=${WORKDIR:-$HOME/kraken_perf}
: "${JULIA_BIN:?JULIA_BIN must be set (throughput.pbs resolves it)}"
cd "$WORKDIR"
export JULIA_DEPOT_PATH=$WORKDIR/depot
export JULIA_CUDA_USE_COMPAT=false
mkdir -p env
cat > env/Project.toml <<'TOML'
[deps]
CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
KrakeNN = "b9c8ae56-6711-4442-a2ee-93cdf3c40864"
Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"

[compat]
CUDA = "6"
TOML
"$JULIA_BIN" --startup-file=no --project=env -e '
using Pkg
Pkg.develop(path="src_perf")
Pkg.instantiate()
Pkg.precompile()
using CUDA, KrakeNN
println("Julia ", VERSION, ", CUDA.jl ", pkgversion(CUDA), ", KrakeNN ", pkgversion(KrakeNN))
CUDA.versioninfo()
CUDA.precompile_runtime()
'
echo "SETUP EXIT 0"
