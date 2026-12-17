# E11 — Channel network-law velocity agreement

Status: ready.

Measure velocity relative L2 and mean-velocity gaps between LBM and FV at
N=16,32. Both gaps are stored in the CSV; the shared figure shows the L2 gap
against h/H. The 3D LBM reference is a 2D FV plane channel; flow is invariant
in the spanwise direction. This does not validate general 3D agreement.

Dependency: integrated test APIs. The unmodified sources are included with
their frozen bounds; failed checks are recorded and cause nonzero exit.
Historical source-file durations: 37.3/54.1 s including compilation
(EVIDENCE.md, Q); combined row time unknown.
Sources: test/analytical/lbm_law_test.jl:93–126;
test/analytical/lbm3d_law_test.jl:69–124. No API or path is guessed.
Numerical and Julia parsing checks were not run.
