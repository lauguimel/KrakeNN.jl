# X6 — viscoelastic-cylinder reference drag

Status: **ready** (static implementation; not run).

Claim: viscoelastic-cylinder drag agrees with the recorded RheoTool comparison.
Measure total and component drag at Wi=.1,.5,1; preserve completion steps,
first nonfinite state and timing. Plot Cd(Wi) and measured relative errors
against the attributed RheoTool input in the same data.csv.
Nonfinite or failed runs are named on the figure and break the measured curve;
their drag values are not presented as successful reference agreement.

The new exporter calls the actual existing driver directly with the production
R=50, beta=.59, Re=1, nu_total=.15, u_mean=.003, ±15R, MUSCL-superbee,
qwall and halfwayBB settings. Source:
`bench/viscoelastic_logfv/run_cyl_m8_diffusive_matrix_a100.pbs:83–109`
and `bench/viscoelastic_logfv/run_cyl_bigsweep_v2_2d.jl:558–578,595–618`;
API definition `src/drivers/viscoelastic_logfv_step_wrappers_2d.jl:172`.
No inclusion of the broad legacy sweep is needed. Passing CUDABackend()
prevents its automatic CPU fallback. The external reference file is
`benchmarks/results/rheotool_compare/viscoelastic/rheotool_cd_vs_wi.csv`.
Its undocumented original beta=.59 logs are a provenance limitation stated in
the existing bundle README; the campaign does not manufacture those logs.

CSV: Wi,Cd,Cd_reference,relative_error,Cd_s,Cd_p,steps,first_nonfinite_step,
first_nonfinite_field,finite,wall_s. 300000-step cap; last 60000 steps averaged,
drag stride=200. A100 Float64. EVIDENCE.md wall time: unknown (an existing PBS
comment estimates ~8 min per Wi at R=50; this is an estimate, not an executed log).
API/path guesses: none; runtime unverified.
