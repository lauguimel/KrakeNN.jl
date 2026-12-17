# X11 — structured validation outcomes

Status: ready (collector scaffolding only; Julia parsing/execution not verified).

Claim: distinguish passed, failed, broken, explicitly skipped and unexecuted
validation records. `produce.jl` runs the default full suite on an H100 job with
CUDA/cuDSS enabled, then the five Enzyme-sensitive files in separate processes
with `--check-bounds=auto`. Their literal includes are deferred in the first
process, avoiding duplication. Full CPU assertions and GPU contracts therefore
share a canonical file, with phase and source file retained per record.
No numerical thresholds change and no existing scripts are edited.

`collector.jl` uses a custom `Test.AbstractTestSet`; nested testsets inherit it.
It records `Test.Pass`, `Test.Fail`/`Test.Error`, and distinguishes
`Test.Broken.test_type == :skipped` from known broken assertions. Failed tests
are collected instead of aborting the table, and a failed child marks the
manifest failed and makes the producer exit nonzero after export.
The `data.csv` schema is `phase,file,testset,status,count,detail`. Unexecuted
file references have count zero (no assertion was observed). The plot separates
assertion counts from unvisited-file counts. Child logs are diagnostic files,
not alternative measured datasets.

Source basis: `test/runtests.jl:18–55` (early-exit selectors);
`:218–240` and `:388–423` (optional/gated includes); project AGENTS.md section 3
names the five Enzyme files. `test/analytical/nn_law_gpu.jl:18–28` and
`gnf3d_adjoint_gpu.jl:20–30` select CUDA and honor `KRAKEN_REQUIRE_GPU=1`.
The installed Julia 1.12 Test source (`Test/src/Test.jl:300–308`) confirms the
`:skipped` distinction; Julia-version compatibility remains unexecuted.

Limitations: only literal `include("file.jl")` calls are instrumented.
Unvisited references are labeled unexecuted; their gate/dependency reason is
not guessed, and an informational log saying “skip” does not become a counted
skipped assertion. Helpers included through computed expressions may lack
file-level attribution. This evidence recorder does not replace the official
`Pkg.test`/CI approval gate. Optional Enzyme, ProtoBuf, Gmsh and LinearSolve
must be available for their respective coverage; missing coverage stays visible.

CUDA plus CPU unit assertions, suite-defined Float32/Float64. Wall time:
unknown (EVIDENCE.md). `KRAKEN_TEST_HEAVY` and `KRAKEN_TEST_EXPERIMENTAL` default
upstream-off; their unvisited references remain visible. Never infer a full
green tree from an absent record. No guessed production API/path.

Run: `julia --project=. benchmarks/results/p1-v07/X11/produce.jl`.
Plot: `python3 benchmarks/results/p1-v07/X11/plot.py`.
