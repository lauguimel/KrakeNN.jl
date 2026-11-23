# Benchmark manifest schema (version 1)

A benchmark manifest is a file named `benchmark.toml` in the folder that holds the
benchmark's data (`benchmarks/<topic>/benchmark.toml`). It is the machine-readable
record of one benchmark; the folder's `README.md` stays the human explanation.
Checker: `python3 -I scripts/check_benchmark_manifests.py` (standard library only,
Python 3.11 or later). It is not part of the docs build yet.

Examples: `benchmarks/fv_c4/benchmark.toml`, `benchmarks/fv_law/benchmark.toml`,
`benchmarks/results/repro/gpu-cert/benchmark.toml`.

## Top-level keys

Required (non-empty strings unless stated):

| Key | Content |
| --- | --- |
| `schema` | integer, `1` |
| `id` | short unique name, kebab-case |
| `what` | what is measured, one sentence |
| `command` | the command that reruns it, with the job-script path if it runs on a cluster |
| `hardware` | GPU or CPU model as recorded by the run, plus node if known |
| `precision` | `Float32`, `Float64`, or a short mixed description |
| `date` | `YYYY-MM-DD` of the run, or `unknown` |
| `commit` | short hash of the code that produced the data, or `unknown` |
| `status` | `current`, `superseded`, `failed` or `unindexed` |
| `[rerun_cost]` | table: `wall_time` (string, or `unknown`) and `gpus` (integer, 0 for CPU) |
| `[[data]]` | at least one data entry (below) |

Optional: `claim_in` (pages or paper macros quoting the numbers; repository paths
are checked, entries starting with `paper:` are not), `hardware_id` (a section of
`benchmarks/hardware.toml`; checked), `figure` (script path, relative to the folder
or the repository root; checked), `software`, `committed_in` (the commit that put
the data in the repository, which is not the commit that produced it),
`date_source`, `commit_source`, `precision_source`, `todo` (list of strings).

Rule: a fact not written anywhere in the folder, its logs or git history gets the
value `unknown`, and `todo` says what is missing and where it could be recovered.
The checker refuses `unknown` without a `todo`. Never fill a value by guess.

## `[[data]]` entries

| Key | Content |
| --- | --- |
| `file` | path relative to the manifest's folder; must exist |
| `format` | `csv`, `text`, `json` or `image` |
| `header` | CSV only, default `true`; `false` for header-less files such as nvidia-smi samples |
| `[data.columns]` | CSV only, required: one key per column, in file order, value = unit or meaning |
| `note` | what the file holds, line numbers of the key values |

For a CSV with a header, the checker requires the header to equal the column keys
in order. Without a header, it requires the first row to have as many fields as
columns are declared. Column units live here, not in the CSV, so the CSV stays
readable by any parser.

A data entry may override `command`, `hardware`, `precision`, `date`, `commit` and
`status` when it was produced by another run than the top-level one (for example a
CPU smoke run next to a GPU job, or a failed earlier job kept as a record).
