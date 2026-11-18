# Performance: MLUPs throughput

The standard metric for LBM codes is **Mega Lattice Updates Per Second**
(MLUPs):

```math
\text{MLUPs} = \frac{N_x \times N_y \times N_{\text{steps}}}{t_{\text{wall}} \times 10^6}
```

This page only publishes numbers that are traceable to a CSV file in
`benchmarks/results/`. No LBM D2Q9 throughput measured on the reference
hardware is published on this page yet. The only fully-sourced H100 figures in
`benchmarks/results/` are for the unrelated FVFD/IncNS SIMPLE cavity solver
(`benchmarks/results/cavity_gpu_ablation_aqua_h100.md`, discussed in
[Incompressible Navier-Stokes](../users/incompressible-navier-stokes.md)),
not for this LBM BGK benchmark.

## What is NOT measured here

- No CUDA / NVIDIA GPU MLUPs numbers for the D2Q9 BGK LBM kernel exist in
  this repository as of this writing. Any H100/A100 throughput claim for
  *this* solver should be treated as unverified until a CSV is committed
  under `benchmarks/results/` with a matching `hardware_id` entry in
  `benchmarks/hardware.toml`.
- The AA-pattern / `Float32`-storage optimisations mentioned in earlier
  drafts of this page are not merged into the default driver and are not
  represented by any committed benchmark artifact; no throughput number for
  them is published here.

## Reproduce these benchmarks

```bash
# CPU-only quick sweep (writes perf_mlups_cpu_<hardware-id>_<timestamp>.csv)
julia --project benchmarks/run_all.jl --quick --hardware-id=my_machine

# Include GPU (requires a functional CUDA.jl backend)
julia --project benchmarks/run_all.jl --gpu --hardware-id=my_gpu
```

Results are written to `benchmarks/results/` as CSV files tagged with the
hardware ID and timestamp. Add your hardware to
[`benchmarks/hardware.toml`](https://github.com/lauguimel/KrakeNN.jl/blob/main/benchmarks/hardware.toml)
before running so the results are traceable.
