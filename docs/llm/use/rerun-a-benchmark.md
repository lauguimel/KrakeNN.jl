# Rerun a benchmark

Goal: reproduce a measured number from its recorded command, on comparable
hardware, and compare against the recorded data file.

1. Open the benchmark's `benchmark.toml` (list: `llms.txt`, section "Benchmarks").
   Read `command`, `hardware`, `precision`, `commit` and `[rerun_cost]`.
2. Check out the recorded `commit` if it is not `unknown`. If it is `unknown`,
   read `todo`: it names the closest known commit (`committed_in`, or a
   candidate). State in your answer which commit you ran and that the original
   one is not recorded.
3. Run `command`. GPU benchmarks run on the QUT Aqua cluster (PBS Pro):
   - export `JULIA_CUDA_USE_COMPAT=false` (the job scripts already do);
   - pass the project code on the command line: `qsub -P <project code> <script>.pbs`;
   - request the GPU named in `hardware` (`gpu_id=A100` or `gpu_id=H100`); throughput
     depends on the GPU model, so a number from another model is not a rerun.
   Rules: `AGENTS.md` §5.
4. Write the output to a new file, not over the recorded one. Example:
   `bench/certification/cavity_bgk_cuda/run_certification.jl` appends to
   `KRK_BENCH_OUT` (default `benchmarks/results/certification_h100.csv`), so set
   `KRK_BENCH_OUT` to a fresh path.
5. Compare column by column using the units in `[data.columns]`. Timings vary
   between runs; correctness gates (relative errors, test counts) should not.

Known per-benchmark details:

- `benchmarks/fv_c4/`: environment set up on the login node by `setup_c4.sh`
  before `c4_gpu.pbs`. The later `benchmarks/fv_law/law_gpu.pbs` moved setup into
  the job because login-node setup did not finish in 4 h (comment in that file).
- `benchmarks/fv_law/`: `law_gpu.pbs` runs `setup_law.sh` itself the first time
  (marker `env/.ready`). CPU part: `benchmarks/fv_law/parameter_sweep_cost.jl`.
- `benchmarks/results/repro/gpu-cert/`: the figure alone needs only Python:
  `python plot.py` in that folder reads `certification_a100.csv`.

Report a rerun as: value, file and row, commit, GPU model, precision, date.
