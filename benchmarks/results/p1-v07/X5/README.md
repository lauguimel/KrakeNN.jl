# X5 — constitutive-model responses

Status: **ready** (static implementation; not run).

Claim: Oldroyd-B, FENE-P, Giesekus and PTT produce their documented shear,
channel and extension responses. One canonical CSV contains homogeneous shear
and extension sweeps, channel profiles, and the z-mid-plane cross-slot fields.
The figure shows all four models, including each cross-slot trace(C) field.
Coordinates and homogeneous stresses use dimensionless axes; the imposed
cross-slot velocity remains prescribed, not a solved independent flow.

Parameter sources and original orchestration:
`benchmarks/results/repro/ve-constitutive-models/make_csv.jl:34–103,107–127`;
`make_poiseuille_csv.jl:43–79,88–113`;
`make_crossslot_csv.jl:44–75,80–106`.
Those scripts automatically execute long CPU sweeps. For the homogeneous
script this exporter uses Julia's Base.include(mapexpr,module,path) to retain
only function definitions and imports, skipping automatic sweeps and output.
It adapts only field3 (CUDA allocation) and psi_values (one-cell host extraction),
then calls the existing run_to_steady/step! routines unchanged. It supplies
CUDABackend() to the exported channel/extensional
drivers (`src/drivers/viscoelastic_fvfd_3d.jl:7,54`;
`src/drivers/viscoelastic_fvfd_extensional_3d.jl:7,23`). The homogeneous
single-cell source routine uses existing internal constitutive kernels instead
of duplicating constitutive equations:
`src/kernels/logconformation_fv_3d.jl:60,75`, and host reconstruction
`src/rheology/linalg_3d.jl:128`. This is a documented internal-API dependency,
not a claim these kernels are public exports. The adaptation from CPU arrays
to CUDA arrays is new and runtime-unverified; signatures were read, not guessed.

CSV: flow,model,control,x_over_L,y_over_H,u_over_U,Cxx,Cxy,Cyy,Czz,trace_C,N1,
steps,delta_psi,finite_or_converged. Homogeneous loops stop at delta(psi)<1e-13
or 20000 steps at dt=.02; channel/cross-slot have fixed 10000/1500-step caps.
All kernels use CUDA; historical CPU wall time was roughly one to a few minutes,
future GPU wall time unknown. Failure/convergence flags stay in the data.
