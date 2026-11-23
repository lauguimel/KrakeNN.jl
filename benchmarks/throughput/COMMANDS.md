# Running the throughput benchmark on Aqua

Remote folder: `~/kraken_perf` on Aqua (`ssh aqua`). Layout after step 1:

    ~/kraken_perf/src_perf/          src/, Project.toml, benchmarks/throughput/, COMMIT
    ~/kraken_perf/env/               private environment (built by the first job)
    ~/kraken_perf/depot/             private Julia depot (built by the first job)
    ~/kraken_perf/results/           one CSV per run
    ~/kraken_perf/logs/              setup, run and nvidia-smi logs

No Manifest is uploaded: the first job resolves the packages inside the job,
never on the login node. The project code (`-P`) goes on every `qsub` line; it
is kept out of this repository, so set it in the login shell first:

    RPID=<your QUT research project ID>

## 0. On the Mac: check the tree to upload

    WT=/Users/guillaume/Documents/Recherche/kraken/Kraken.jl-perf
    git -C "$WT" rev-parse --short=9 HEAD        # expect 5779fb898 (or the commit holding these files)
    git -C "$WT" status --short src Project.toml # expect nothing: src/ is measured as committed

## 1. Upload

    ssh aqua "mkdir -p ~/kraken_perf/src_perf/benchmarks/throughput ~/kraken_perf/logs ~/kraken_perf/results"
    rsync -av --delete "$WT/src/" aqua:kraken_perf/src_perf/src/
    rsync -av "$WT/Project.toml" aqua:kraken_perf/src_perf/Project.toml
    rsync -av --delete --exclude results/ "$WT/benchmarks/throughput/" aqua:kraken_perf/src_perf/benchmarks/throughput/
    ssh aqua "echo 5779fb898 > ~/kraken_perf/src_perf/COMMIT"

Write in `COMMIT` the commit whose `src/` was uploaded. If `src/` changes
later, upload again and delete `~/kraken_perf/env/.ready` so the next job
rebuilds the environment.

## 2. Smoke run (interactive queue; also builds env/ and depot/)

Smallest grids only (2D 512², 3D 64³, copy 256 MiB), `MIN_TIME` 0.2 s, both
precisions, every row group. On a MIG slice the script runs (correctness
only) and records `peak_GBps = NaN`. `qsub -I` needs a terminal: start it in
tmux on the login node and never pipe it.

    ssh aqua
    RPID=<your QUT research project ID>
    tmux new -d -s tp_smoke "qsub -I -P $RPID -v WORKDIR=$HOME/kraken_perf,KRAKEN_TP_SMOKE=1,WALL_S=3600 -l select=1:ncpus=8:ngpus=1:mem=48GB:gpu_id=A100 -l walltime=01:00:00 -- /bin/bash $HOME/kraken_perf/src_perf/benchmarks/throughput/throughput.pbs"
    tmux pipe-pane -t tp_smoke -o "cat >> $HOME/kraken_perf/logs/tp_smoke_tmux.txt"

Follow it:

    tail -f ~/kraken_perf/logs/tp_smoke_tmux.txt
    ls -t ~/kraken_perf/logs/ ~/kraken_perf/results/

What to check:

- the setup log `logs/tp_setup_<job>.txt` ends with `SETUP EXIT 0`, and
  `env/.ready` exists;
- the run log ends with `julia exit status 0`;
- in `results/throughput_<gpu>_<job>_smoke.csv`: every row has `status = ok`
  and `finite_ok = true`; the `note` column of the Float32 rows says
  `law out Float32, collision out Float32` (2D) or `law out Float32` (3D) for
  `carreau_yasuda` and `densenet`, and Float64 for `densenet_f64consts`; `bytes_per_update` matches the README
  table.

When the run has finished, free the slot:

    tmux kill-session -t tp_smoke

If a job was killed during the setup, it leaves `~/kraken_perf/setup.lock`;
the next job then stops with exit 7. Remove it (`rmdir ~/kraken_perf/setup.lock`)
before resubmitting, once no other job of this benchmark is running.

## 3. Full runs (batch, one full GPU each, 1 h)

From `~/kraken_perf` on the login node, after the smoke run passed:

    cd ~/kraken_perf
    qsub -P "$RPID" -N tp_a100 -v WORKDIR=$HOME/kraken_perf -l select=1:ncpus=8:ngpus=1:mem=96GB:gpu_id=A100:host=gpu0n009 -l walltime=01:00:00 src_perf/benchmarks/throughput/throughput.pbs
    qsub -P "$RPID" -N tp_h100 -v WORKDIR=$HOME/kraken_perf -l select=1:ncpus=8:ngpus=1:mem=96GB:gpu_id=H100 -l walltime=01:00:00 src_perf/benchmarks/throughput/throughput.pbs

The A100 job is pinned to `gpu0n009` because `gpu0n001` fails at `cuInit`
(the script also refuses that node, exit 4). If `gpu0n009` is full for hours,
`host=gpu0n005` is the other known-good A100 node. The script refuses a MIG
slice outside a smoke run (exit 5). Rows that would not finish within the
walltime are written as `skipped` (budget = walltime − 5 min), so the CSV is
always complete.

To rerun only part of the table, add settings to `-v`, for example
`KRAKEN_TP_ROWS=gnf3d,KRAKEN_TP_PRECISIONS=Float32,KRAKEN_TP_N3D=256,384`.
All settings are read at the top of `throughput.jl`.

## 4. Monitor

    qstat -u $USER
    tail -n 40 ~/kraken_perf/logs/tp_run_<job>.txt
    tail -n 5 ~/kraken_perf/logs/tp_nvsmi_<job>.csv

The PBS output file `tp_a100.o<job>` / `tp_h100.o<job>` lands in
`~/kraken_perf` and holds the same log plus the node checks.

## 5. Harvest (on the Mac)

    rsync -av aqua:kraken_perf/results/ "$WT/benchmarks/throughput/results/"
    rsync -av aqua:kraken_perf/logs/ "$WT/benchmarks/throughput/results/logs/"
    rsync -av "aqua:kraken_perf/tp_*.o*" "$WT/benchmarks/throughput/results/logs/"

Exit codes of `throughput.pbs`: 0 all rows ok or skipped; 1 at least one row
ended in `error` (or `nvidia-smi` failed); 2 `WORKDIR` missing; 3 setup failed;
4 node `gpu0n001`; 5 MIG slice outside a smoke run; 6 no Julia 1.11 binary
under `~/.julia/juliaup`; 7 `setup.lock` held.
