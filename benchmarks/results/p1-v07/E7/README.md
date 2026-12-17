# E7 — Channel network-gradient refinement

Status: ready.

Measure relative network-gradient gaps at wall-normal N=16,32 using the
unchanged 2D/3D LBM law tests. The CSV and figure report the gradient gap
against h/H. The 3D LBM case is compared with a 2D FV plane channel invariant
in the third direction, not with an independently varying 3D FV flow.

Dependency: integrated test APIs; source scripts are included and their
numerical logger payloads are archived. Failed frozen checks remain failures.
Historical wall time: 37.3/54.1 s per source including compilation
(EVIDENCE.md, Q); combined row time unknown.

Sources: test/analytical/lbm_law_test.jl:93–126 and
test/analytical/lbm3d_law_test.jl:69–124. No API or path is guessed.
The tests also run their derivative checks; this is deliberate reuse, not an
isolated microbenchmark. Numerical and Julia parsing checks were not run.
