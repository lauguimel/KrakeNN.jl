# X4 — viscoelastic near-wall channel refinement

Status: **ready** (static implementation; not run).

Claim: FVFD viscoelastic-channel refinement controls the near-wall error.
Measure Cxy at station j=4, signed centred velocity shear, error against lambda
that shear, peak-velocity ratio and finite-state status at Ny=32,64,128.
The two-panel figure shows near-wall error and velocity ratio against h/H.
The error axis is linear so measured zeros are preserved; nonfinite cases are
named on the figure rather than counted as successful refinement evidence.
The LBM-CDE comparator is rerun at each grid instead of using the previous
plotter's hardcoded 25.9% value.

Sources: `test/test_fvfd_poiseuille_payoff_3d.jl:8–16,47–81,100–134`
fixes the reference metric and case parameters; the archived sweep
`benchmarks/results/repro/ve3d/ve3d_poiseuille_sweep.csv:1–4` fixes the grid list
and 40000-step caps. New orchestration calls the exported FVFD driver
(`src/drivers/viscoelastic_fvfd_3d.jl:7,54–68,367–390`) and the existing
LBM-CDE driver (`src/drivers/viscoelastic_poiseuille_3d.jl:50–60,285–300`).
The short CPU payoff test is not included because it automatically runs on CPU;
the new exporter supplies CUDABackend() explicitly to both drivers.

CSV includes method,ny,h_over_H,lambda,Wi_wall,steps,Cxy,Cxy_ref,
near_wall_error_abs,near_wall_error,u_ratio,finite,wall_s. Error switches from
relative to absolute only when |reference|<=1e-3, matching the source metric.
Fixed steps do not prove steady convergence. H100 Float64; archived FVFD
cases took 21–49 s, comparator timing unknown. API/path guesses: none.
