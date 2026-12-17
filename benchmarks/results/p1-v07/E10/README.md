# E10 — Classical-law channel convergence

Status: ready.

Measure velocity relative L2 errors for Carreau-Yasuda and two power laws in
3D LBM, including halfway and off-lattice walls, and two power laws in 2D FV.
The CSV and figure show errors versus h/H; no historical error is injected.
Frozen accuracy/order assertions are kept unchanged by including their scripts.

Dependency: integrated dev/platform tests and reference helpers.
Historical source-file durations: 69.2/79.8 s including compilation
(EVIDENCE.md, Q); combined row time unknown.
Sources: test/analytical/gnf3d_channel_order.jl:24–70 and
test/analytical/incns_fv_gnf.jl:274–307. The LBM coordinate is 1/ref.H,
where ref.H is the lattice wall separation, rather than assuming H=N for q!=0.5.
No API or path is guessed. Numerical and Julia parsing checks were not run.
