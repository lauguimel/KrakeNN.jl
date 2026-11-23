# Find the number behind a claim

Goal: given a number quoted in the docs, the CHANGELOG or the software paper, find
the data file and row it comes from, and how and where it was produced.

1. Search the manifests: `grep -rl "<page or macro>" benchmarks --include=benchmark.toml`.
   `claim_in` lists the pages and paper macros that quote a benchmark (for
   example `docs/src/users/benchmarks/gpu-certification.md` in
   `benchmarks/results/repro/gpu-cert/benchmark.toml`).
2. If no manifest matches, search the data directly:
   `grep -rn "<digits>" benchmarks bench test/reference`. Quoted values are often
   rounded (3461 MLUPS in the page, 3460.8414856213994 in
   `benchmarks/results/repro/gpu-cert/certification_a100.csv`), so search the
   leading digits.
3. Many receipts are text logs, not CSV (`benchmarks/fv_c4/results/aqua_<jobid>/*.txt`).
   The manifest's `note` gives the line numbers of the key values.
4. Some numbers are derived, not measured. Example: the roofline ceiling 10 799 MLUPS
   is 1.555 TB/s / 144 bytes per update (`benchmarks/results/repro/gpu-cert/README.md`);
   it is in no CSV.
5. Answer with: the value, the file and row or line, the `hardware`, `precision`,
   `date` and `commit` from the manifest. If `commit` is `unknown`, say so: "produced
   on <hardware> on <date>, commit not recorded, data committed in <committed_in>".
   If a data entry has `status = "superseded"` or `"failed"`, do not quote it as the
   current result.

Benchmarks without a manifest are listed under "Not yet indexed" in `llms.txt`;
for those, read the folder's `README.md` and logs, and say the provenance is not
indexed.
