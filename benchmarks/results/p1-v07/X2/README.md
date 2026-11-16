# X2 — confined STL-sphere drag

Status: **ready** (static implementation; not run).

Claim: confined STL-sphere drag has a documented refinement comparison.
Measure drag, force, frontal area, solid-cell count and elapsed time for the
original smoke case and four blockage cases at Re=20. The figure shows Cd versus
D/W at fixed R=16; the R=8 smoke remains in the data but is not a refinement point.
This is a blockage comparison, not an assertion of convergence to a fixed target.

`produce.jl` reuses `write_sphere_stl` via include of
`examples/geometry_stl/make_sphere_stl.jl` and public
`run_simulation(load_kraken(...);backend,T)`, exactly as
`bench/geometry_stl/sphere_drag_convergence.jl:19–20,33–41,64–100`.
Only temporary STL/configuration files are generated; they disappear after
consolidation into data.csv. The documented original fixed step caps are kept.
No free-stream comparator is silently treated as a confined reference.

CSV fields: case,radius_lu,nx,nyz,blockage,Re,steps,Cd,Fx,frontal_area,
solid_cells,wall_s. Hardware: H100, CUDA Float64 (largest case about 61M cells).
Wall time: unknown in EVIDENCE.md. API/path guesses: none; runtime unverified.
