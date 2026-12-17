# X10 — synthetic calibration and PIV showcase

Status: needs new export.

Claim: measured loss reduction through public interfaces for both the tiny
synthetic calibration and the GPU PIV-duct showcase. The planned figure shows
loss / initial loss against optimization iteration, grouped by case, from
one CSV with columns `case,iteration,loss,converged,stopping_reason`.

TODO: recover/integrate `docs/showcase/piv_fit/piv_fit_showcase.jl`, cited in
EVIDENCE.md but absent in this checkout and the cited `Kraken.jl-ci-nn/docs`
tree. No replacement path or public API has been guessed. Then inspect its
actual callable interface and persist both histories in this new producer.
Until then `produce.jl` fails before running anything and writes no fake data
or successful manifest.

`test/analytical/incns_fv_law_test.jl:177–235` checks Newton and gradients but
does not perform a calibration loop or export a loss trace. It cannot establish
the retained loss-reduction claim. `src/platform/calibration.jl:269–277` has a
public `CalibResult.loss_trace`, but `:313` supports LBM CPU calibration and is
not the missing FV/PIV showcase. Replacing the evidence with that distinct
experiment would change scope and has deliberately not been done.

Backend: tiny CPU fixture plus full CUDA `CUDABackend()` showcase on H100.
Precision and stopping criteria remain TODO until the missing source is
recovered. Wall time: unknown (EVIDENCE.md).

Blocked command (fails explicitly):
`julia --project=. benchmarks/results/p1-v07/X10/produce.jl`.
Plot after export exists: `python3 benchmarks/results/p1-v07/X10/plot.py`.
