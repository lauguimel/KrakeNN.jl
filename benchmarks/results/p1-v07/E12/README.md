# E12 — Pine Island Glacier learned basal friction

Status: **needs feat/ssa-glacier-v07 merged**; prepared PIG inputs and the capped
training configuration must also be supplied.

Claim: learned basal friction reduces grounded speed misfit in the capped run.
The old 635→493 m/year numbers are not output constants. The new dataset holds
training loss, grounded/all/floating misfits, Weertman/pretrained/learned/observed
speed, mask, observation-validity flags, bed/surface and learned-law curves.
The six panels include the missing 3D bed/surface view, both grounded and
floating errors (including deterioration if present), speed maps and law curves.
All panels read only data.csv. Field maps use vector cell polygons in PDF/SVG;
geometry is subsampled only for rendering.

Verified branch paths:
`../Kraken.jl-ssa07/benchmarks/ssa_glacier/pig_train.jl:26,93–106,208–219,
251–267,297–345`; helpers in `pig_forward.jl:27–55,86–107,113–119`.
The release-relative paths stay `benchmarks/ssa_glacier/{pig_train,pig_forward}.jl`.
The producer copies these unmodified scripts into temporary scratch, includes
pig_train.jl there and calls main_train(), preserving its actual training
routine. It forces the branch's CUDA selection (CuArray + CUDABackendTag;
this SSA direct solver does not take KernelAbstractions.CUDABackend()).
All intermediate binaries/history are consolidated before temporary cleanup.

Required coordinator inputs, with no silent guesses:
- `KRAKEN_PIG_DATA`: absolute prepared data directory with pig_header.txt and
  binary inputs from prep_pig.py; all input files are SHA256 recorded.
- `KRAKEN_PIG_ITERS`: cap used by the retained experiment.
- `KRAKEN_PIG_LEARN_A`: whether the rate factor is learned.
- `KRAKEN_PIG_LAMBDA`: weight-decay value.

TODO: recover these exact capped-run settings from the original A0 job. They
are not fully specified in EVIDENCE.md and were not found in searched local run
scripts. Other branch defaults are recorded in manifest/environment, and
coarsen=1 is fixed to the registered 2 km crop. This exporter does not download
or preprocess protected external input data. Signature/path guesses: none;
three training settings deliberately remain required instead of inferred.

H100 Float64; old A0 process 1m01.01s, release runtime unknown. Stopping follows
source Newton/continuation and L-BFGS conditions, with the explicit iteration cap.
