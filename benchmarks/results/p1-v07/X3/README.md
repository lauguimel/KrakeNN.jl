# X3 — thermal-LBM natural convection

Status: **needs new export**.

Claim: thermal-LBM heat transfer and fields match the stated references.
The figure contract combines dimensionless Nu(Ra) and a normalised temperature
field. Canonical CSV: `kind,dims,Ra,N,Nu,Nu_reference,x_over_L,y_over_H,temperature`;
`kind=summary|field`. Each field block must identify its Ra and dimensions.

TODO: recover the full 2D/3D sweep generator and its stopping configuration.
EVIDENCE.md marks it missing. The checkout has
`benchmarks/results/repro/thermal/fields/gen_fields.jl:11–17` (one 2D Ra=1e4,
N=128,40000-step illustration) and public
`src/drivers/thermal.jl:188` / `:479` drivers, but this does not determine the
canonical refinement ladder and convergence protocol. The bundle's README
and CSV include other grids, step counts, and historical CPU/Metal variants.
No source was found for the complete release sweep; no path was invented.

`produce.jl` fails explicitly before simulation. `plot.py` is ready for the
specified CSV; only one field block should be selected for that renderer.
Published reference values must enter the canonical CSV with cited provenance,
never as hidden plotting constants. Future long cases must use CUDABackend().
Wall time: unknown.
