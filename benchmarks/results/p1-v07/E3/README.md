# E3 — Direct-cuDSS cavity convergence and gradients

Status: ready.

Measure Re=100 cavities at N=512,1024 from rest on CUDA Float64 with the direct
cuDSS linear solver selected explicitly. Export Newton residual history, forward
time/convergence, first-gradient phase times, median of five gradients reusing
the final factors, device allocation, symbolic-analysis count and sampled GPU
used memory. The figure pairs normalized convergence histories with hot-gradient
time divided by forward time for all three parameter maps and two objectives.

Dependency: CUDA/CUDSS >=1.0 and integrated FV adjoint public APIs. A new thin
entry point is necessary because the original c4_gpu.jl exits the process and
prints rather than returning measurements. It is not modified or evaluated as
text. Sources: benchmarks/fv_c4/c4_gpu.jl:79–131 (all measured calls);
src/methods/inc_ns/fv_newton.jl:778–781 (explicit default Newton bounds).
No API/path is guessed. Factorization reuse is finalize=false, not a claim
that every first gradient avoids refactorization. n_factorize counts symbolic
analysis and is labelled accordingly. Sampled memory is not a peak-memory claim.

Historical wall time: 61.74 s forward and <=3.823 s first gradient on A100
(EVIDENCE.md, c4_gpu_27713496.txt); combined new row time unknown.
EVIDENCE_E3_N can override grids and is recorded in the manifest.
Numerical and Julia parsing checks were not run.
