# SIMPLE solver on GPU

How fast the [SIMPLE solver](../../methods/fv-simple.md) runs on one NVIDIA GPU, compared
with the same solver on the CPU of the same node, in Float64. Numbers come from
`benchmarks/results/` (`poisson_gpu_*`, `poisson_mg_gpu_*`, `cavity_gpu_*`).

## One pressure solve

Two ways of solving the pressure Poisson equation, GPU against CPU:

- **Factorise once (cuDSS).** Factorising is slower on the GPU, but it is done once;
  each later solve is two triangular sweeps. The per-solve speed-up grows with size and
  reaches 30× at one million unknowns.
- **Matrix-free multigrid.** The speed-up of a full solve also grows with size: below
  break-even at 128², 12.7× at one million unknowns, 43× at 16.8 million. The number of
  V-cycles to a fixed tolerance stays between 10 and 13 at every size, so the work grows
  linearly with the grid.

At moderate 2D sizes the factorised solve is the fastest per solve. Multigrid wins on
large grids and in 3D, where factors no longer fit in memory, and when the matrix
changes between solves.

![GPU/CPU speed-up against problem size](../incns-gpu-speedup.png)

![Multigrid V-cycle counts against problem size](../incns-mg-vcycles.png)

## The whole steady solve

The full SIMPLE cavity at Re = 1000, first ported as is, gained only 4.26× at 512²: the
GPU was busy 4.5 % of the time. Each outer iteration is a chain of small kernels and
global reductions that make the host wait. The time went into launches, not computing.

![Per-solve against end-to-end speed-up](../incns-gpu-endtoend.png)

## Where the time went: the ablation

Same 512² cavity at Re = 1000, A100 GPU, changes stacked one by one. The CPU reference
is the improved solver on the node's CPU (2704 s). All configurations give the same
answer: fields within 1e-5 of the CPU run, Ghia deviation 2.31 %.

| Config | Change (cumulative) | Wall time (s) | Speed-up vs CPU | GPU busy |
|---|---|---|---|---|
| C0 | fused kernels, legacy settings | 466 | 5.8× | 36 % |
| C1 | norm checked every 25 iterations | 455 | 5.9× | 36 % |
| C2 | fixed multigrid cycles | 240 | 11.3× | 44 % |
| C3 | CUDA graph | 82 | 32.9× | 89 % |
| C4 | mixed precision | 95 | 28.5× | 82 % |

![GPU-efficiency ablation](../incns-gpu-ablation.png)

Reading the ladder:

- The **CUDA graph** (C3) is the largest step: one recorded launch replays about 800
  kernel launches per outer iteration. Launch latency was the bottleneck.
- **Fixed multigrid cycles** (C2) remove every inner residual check and its host wait.
- **Checking the norm less often** (C1) gains little alone but makes the launch
  sequence static, which C3 needs.
- **Mixed precision** (C4) loses: converting between Float64 and Float32 costs more than
  the bandwidth it saves at this size. It stays off.

The production GPU path is C3: the solver defaults (`norm_stride=25, mg_cycles=3,
mom_mg_cycles=1`) plus the CUDA-graph executor `src/methods/inc_ns/cavity_mg_cuda.jl`.

On an H100 the same ladder has the same shape; C3 runs in 57.3 s, 44.1× faster than that
node's CPU. The H100/A100 time ratio follows their memory-bandwidth ratio, not their
compute ratio: the solver is limited by latency and bandwidth.

One 1024² run did not converge within its iteration budget (SIMPLE needs more outer
iterations on finer grids), so no 1024² number is given. No multi-GPU runs.

```@raw html
<details><summary>How to rerun</summary>
```

- Drivers: `benchmarks/krk/inc_ns/poisson_gpu_bench.jl`,
  `benchmarks/krk/inc_ns/poisson_mg_gpu_bench.jl`, `benchmarks/krk/inc_ns/cavity_gpu_bench.jl`.
- Figures: `conda run -n kraken-v0-3-figures python docs/plot_incns_gpu_benchmarks.py`.

```@raw html
</details>
```
