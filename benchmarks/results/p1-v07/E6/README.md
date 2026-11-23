# E6 — Directional network-weight derivative checks

Status: ready.

The adjoint network-weight derivatives are compared with central finite differences.
The CSV contains the two random-direction sweeps of the 2D and 3D LBM tests,
plus four FV model/geometry cases with three directions over the same four steps.
The figure shows the worst measured direction's relative derivative error at
each dimensionless weight step; all directions remain separately stored.
The existing FV test samples only h=2e-4. This new producer adds the four-step
sweep by calling its included problem helper and the same public FV APIs.

Dependency: integrated dev/platform test APIs; no new source export is needed.
The logger includes the original scripts without changing their thresholds.
Numerical failures are saved in the manifest and produce a nonzero process exit.
Historical wall time: 29.7–54.1 s per file including compilation (EVIDENCE.md,
Q = paper/runs/s6_rerun/logs/28017976/summary.txt); the combined row time is unknown.

Sources: test/analytical/lbm_law_test.jl:128–145;
test/analytical/lbm3d_law_test.jl:126–144;
test/analytical/incns_fv_densenet_test.jl:40–58.
The capture pattern follows paper/runs/s6_rerun/run_s6.jl:84–114.
The extension repeats its public FV calls at h=1e-2,1e-3,1e-4,1e-5; the source
test and its original thresholds remain unchanged.
No API or path is guessed. Numerical and Julia parsing checks were not run.
