# E14 — dimension/precision/network throughput

Status: **needs perf/lbm3d-throughput merged**; the throughput benchmark script
must also be imported into the release archive.

Claim: LBM throughput and network overhead depend on dimension, precision,
configuration and hardware. Measure the existing matched formula/network rows
in Float64/Float32, including memory/budget skips and errors. The figure shows
measured update rates by solver path, law and precision; the data retains the
hardware, byte model, configuration and validity columns.

Verified source: `../Kraken.jl-perf/benchmarks/throughput/throughput.jl:1–24,
55–67,132–147,236–251,566–635`. The requested worktree
`../Kraken.jl-perf3d` exists but its `benchmarks/throughput/throughput.jl` does
**not** exist (focused file search). It contains kernel changes and older
certification code, not this campaign script. TODO: coordinator must integrate
the benchmark and agreed network-constant changes along with the performance
branch. The target release-relative path is the verified script's actual path,
not an invented replacement; produce.jl fails before GPU work if absent.

The original script calls exit(main()), so produce.jl launches it as a child
Julia process in the current environment with a temporary output directory,
then consolidates its CSV into data.csv and a manifest. Partial rows survive a
nonzero exit, which is propagated after archival. Budget default=3000 s,
>=3 repeats >=1 s, calibrated warm-up, memory filtering. Full original schema
is retained; no manually copied rates. The legacy script can include reference
kernels; they remain explicitly labelled as reference paths in data/figure.

A100/H100; each hardware job has its own staging dataset+manifest. Assemble the
single final canonical dataset using the same entry point on CPU:

```bash
julia --project=env src/benchmarks/results/p1-v07/E14/produce.jl --merge /absolute/A100/E14 /absolute/H100/E14
```

Use the campaign's actual source/environment paths in that command. The merge
requires the same full release commit, CSV schema, both precisions and one card
of each model, rejects nonzero source runs, and records source data/manifest
checksums, jobs and hardware. Plotting separates hardware from that final CSV.
Recorded main H100
process stopped at 1h00m38s; this is not a prediction of release runtime.
API signatures are verified in the performance worktree; post-merge compatibility
is unverified. No fallback to an external checkout or historical data occurs.
