# Performance: MLUPs throughput

The standard metric for LBM codes is **Mega Lattice Updates Per Second**
(MLUPs):

```math
\text{MLUPs} = \frac{N_x \times N_y \times N_{\text{steps}}}{t_{\text{wall}} \times 10^6}
```

This page only publishes numbers that are traceable to a CSV file in
`benchmarks/results/`. No LBM D2Q9 throughput measured on the reference
hardware is published on this page yet. The H100 figures described in
[SIMPLE solver on GPU](../users/benchmarks/incns-simple-gpu.md) measure the
FVFD/IncNS SIMPLE cavity solver, rather than this LBM BGK benchmark.

## What is NOT measured here

- The recorded A100 D2Q9 BGK measurement is documented in
  [GPU certification](../users/benchmarks/gpu-certification.md), with its
  data file. This page does not add a separate H100 measurement.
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
