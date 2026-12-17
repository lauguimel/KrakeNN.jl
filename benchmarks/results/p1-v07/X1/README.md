# X1 — cavity reference errors

Status: **needs new export**.

Claim: classical cavity profiles have quantified reference errors. The intended
figure compares dimensionless u/U_lid and v/U_lid against Ghia at Re=100,400,1000.
The canonical CSV contract is `Re,profile,coord,velocity,reference`, with
`profile=u_vert|v_horiz`; reference columns must be sourced, never recomputed
from the retained headline errors.

TODO: recover or implement the original converged LBM cavity exporter, including
the documented mixed on-node-lid/halfway-wall coordinate mapping and sampled
reference provenance. The exporter is explicitly absent in EVIDENCE.md. A search
of the checkout found a fixed-step public driver, not this convergence protocol:
`src/drivers/basic.jl:112–143` returns fields after max_steps and does not expose
its changing state. `benchmarks/results/rheotool_compare/newtonian/README.md:16–24`
describes the missing rule (relative centreline change <1e-5).
`plot_cavity_per_re.py` and the old CSVs were found; copying their measured values
would not be a release rerun. Existing Ghia and icoFoam input columns may be
reused only as attributed external references.

`produce.jl` fails explicitly before a calculation or manifest is produced;
`plot.py` implements the future CSV renderer. No API or path is guessed.
Wall time: unknown. Future long calculations: CUDA GPU, not historical CPU/Metal.
