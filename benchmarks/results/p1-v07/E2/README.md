# E2 — 3D obstacle viscosity sensitivity

Status: ready (new persistent export implemented here).

Measure the spatial derivative of J = mean physical streamwise velocity over
fluid cells with respect to lattice viscosity. The setup follows the cost
benchmark: periodic box, two wall planes and a central voxel sphere, DenseNet
1→8→8→1, diffusive scaling, Float64 on CUDABackend(). The single CSV stores
all 3D cells, solid mask, dimensionless positions, velocity and sensitivity.
The figure shows a midplane slice; all other slices remain available in CSV.
The midplane is drawn with vector markers in both PDF and SVG.

Dependency: integrated public GNF3D stages; no existing script was modified.
Source: benchmarks/lbm3d_law/cost_gnf3d_adjoint.jl:43–123 for geometry,
objective, GPU calls and tolerances; src/ad/gnf3d_adjoint_operator.jl:217–229
for the returned nx×ny×nz sensitivity field. No API or path is guessed.
Default N=32; EVIDENCE_E2_N, EVIDENCE_E2_TOL and EVIDENCE_E2_MAXSTEPS
are recorded through stopping criteria/configuration. Convergence flags remain
in the manifest and nonconvergence causes nonzero exit after export.
Wall time: unknown (EVIDENCE.md has no field-run duration).
Numerical and Julia parsing checks were not run.
