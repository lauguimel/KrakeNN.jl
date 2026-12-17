# E4 — Coupled FV versus segregated heated-cell reference

Status: needs new export.

The existing comparison consumes raw reference fields, constants, geometry and
law parameters; no generator for that full 2D reference export was found.
TODO: regenerate the reference on the release commit for both 300x100 and
600x200, then provide its root through EVIDENCE_E4_REFERENCE_ROOT and its
full commit through EVIDENCE_E4_REFERENCE_COMMIT. The root must contain
300x100/case.toml and 600x200/case.toml plus the binaries required by
E5Compare.load_case. These are documented interface names from the existing
loader, not asserted existing data paths. Historical fields must not be
relabeled as release-generated. Input checksums and asserted reference commit
are added to the manifest.

The producer includes the existing comparison module, runs its coupled stage
from rest on CUDA, and exports one CSV: mean fluid-temperature rise for FV and
reference, relative gap, convergence and wall time on each grid. The plot
shows dimensionless gap against h/H. The retained 1.4% is a historical
observation, not a fixed value or a substitute for missing data.

Sources: benchmarks/fv_thermal/e5_compare.jl:61–83 (input format),
:318–352 (stage3 return fields), :507–511 (include-safe module guard).
No API is guessed. Missing exporter path remains TODO. Reference commit is
coordinator-supplied provenance, not independently proven by the fields.
Wall time: unknown; EVIDENCE.md records an H100 MIG slice.
Numerical and Julia parsing checks were not run.
