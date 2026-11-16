# E9 — Matched formula/network cost comparison

Status: ready (explicit constant-law timing protocol).

Measure formula and neural-network costs with exactly the same constant
viscosity nu=0.3, geometry, force, precision and stopping rules. The formula is
Carreau-Yasuda with equal zero/infinite-shear viscosities. The network has
runtime zero weights and output bias log(0.3), so it represents the same law
while retaining the architecture's evaluations. This isolates evaluation
overhead; it does not establish affordability for arbitrary nonlinear laws.

Default N=64,128,256. FV retains all twelve width/depth pairs from the existing
GPU test (width=8,16,32,64 and depth=2,3,4); LBM uses the source 8×8 network.
For every pair the CSV stores formula/network warm update time and total
converged-solve time, step/iteration count, convergence and sampled used memory.
FV update means Jacobian assembly; LBM update means the synchronized public
2000-step driver's time divided by 2000, including amortized setup/extraction.
Total solves start from rest after compilation; solver construction is excluded.
The figure shows paired dimensionless network/formula timing ratios: a line
for the median across tested architectures and an envelope for their min–max.
All individual architecture measurements remain in CSV.
Nonconverged cases remain in CSV and block the complete comparison plot.

Dependency: CUDA/CUDSS and integrated public calls. No matched legacy CSV is
reused. New produce.jl adds the missing comparison without modifying scripts.
Sources: test/analytical/nn_law_gpu.jl:34–44, :86–113 (FV API/architectures);
test/analytical/nn_law_lbm_gpu.jl:31–38, :76–93 (LBM API/geometry);
test/analytical/incns_fv_gnf.jl:253–269 (constant power-law/formula semantics);
src/methods/inc_ns/fv_newton.jl:778–781 (Newton stopping API).
Protocol choice, not an API guess: exactly matched constant laws and three
sizes. EVIDENCE_E9_N overrides sizes and is recorded. No path is guessed.
Historical partial NN files took 4m55.8s/58.7s; complete row time unknown
(EVIDENCE.md, NN/NL). Full H100 GPU; no fixed performance value is embedded.
Numerical and Julia parsing checks were not run.
