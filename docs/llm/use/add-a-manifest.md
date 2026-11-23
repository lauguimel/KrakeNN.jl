# Add a manifest to a benchmark

Goal: index one benchmark folder so its numbers can be traced and rerun.
Schema: `docs/llm/manifest-schema.md`. Model: `benchmarks/fv_law/benchmark.toml`.

1. Create `benchmark.toml` in the folder that holds the data (next to the CSVs or the
   `results/` folder). Do not edit the CSVs or the README.
2. Collect the facts, in this order of trust:
   - the run's own log (`results/aqua_<jobid>/*.txt`): GPU name, package versions,
     exit status;
   - the job script (`*.pbs`): requested GPU, host, walltime;
   - nvidia-smi sample files: date and duration of the run (Aqua local time, UTC+10);
   - the folder's `README.md` or `validation.md`: command, commit if written;
   - read-only git: `git log --format='%h %ad %s' --date=iso -- <folder>` gives the
     commit that added the data (`committed_in`). Feature branches are squash-merged,
     so this is usually not the commit that produced the data.
3. Any fact found nowhere: value `unknown`, plus a `todo` line saying what is missing
   and where it might be recovered. Never fill a value by guess.
4. One `[[data]]` entry per file a reader may need. For each CSV, declare every
   column in file order with its unit in `[data.columns]`; use `header = false` for
   header-less files. Keep failed or earlier runs with `status = "failed"` or
   `"superseded"` rather than dropping them.
5. Fill `claim_in` with the pages and paper macros that quote the numbers
   (`grep -rn "<value>" docs/src CHANGELOG.md`).
6. Check: `python3 -I scripts/check_benchmark_manifests.py` must print `ok` for the
   new file and exit 0.
7. Move the folder from "Not yet indexed" to "Benchmarks" in `llms.txt`.

Name clash: on a case-insensitive file system (default on macOS) `benchmark.toml`
and Julia's `Manifest.toml` are the same path. Do not add a benchmark manifest to a
folder that is a Julia environment (has a `Project.toml`), such as
`benchmarks/validation/ehd_moment/environment/`; put it one level up, next to the data.
