# Reproducing the figures and listings of the KrakeNN software paper

For each figure and listing of the paper except Fig. 7 (see the last section), this folder gives the script, the command as run, the
Julia version, the device, the wall time, and the expected output with a locator for its key
numbers. It replaces a supplement of error tables.

Install KrakeNN 0.8.0 with `Pkg.add(url="https://github.com/lauguimel/KrakeNN.jl", rev="v0.8.0")`
after `using Pkg`. CUDA and Gmsh are weak dependencies, packages you add and load explicitly for
NVIDIA GPU execution and mesh import, respectively (`deposit:submission/v080/LOCATOR-CHECK.txt`
L7-41). The glacier solver is not part of this release (`deposit:submission/rc1/LOCAL-eae5e522.md`
L5, L17-18).

The release checks ran on commit `c3e80627f329bb57312f8af38de4cc9349e2a458`, source archive
`release.tar`, sha256 `023c5aff4b8ab3641602d90a476230718e6d9a6d5bf56bd01564ceba03fb9f14`
(`deposit:submission/v080/cpu/COMMIT` L1, `deposit:submission/v080/cpu/SHA256SUMS` L1).
Later commits change documentation and help text only
(`deposit:submission/v080/LOCATOR-CHECK.txt` L107-110).

- On the CPU, all 16 stages passed on Julia 1.11.9 and 1.12.5 with the `-C x86-64-v3` CPU target
  (`deposit:submission/v080/cpu/run-cpu-batch.pbs` L43, L67-69,
  `deposit:submission/v080/cpu/aqua-cpu-c3e80627.tar.gz:runs/1.11.9-30786452/environment.txt` L4,
  `runs/1.11.9-30786452/summary.tsv` L2-17 in that archive,
  `runs/1.12.5-30786453/environment.txt` L4 and `runs/1.12.5-30786453/summary.tsv` L2-17 in the same archive).
- The GPU run covered 21 test files, with 8,395 passing assertions and no failures. The per-file
  counts match `eae5e522`. The run used an NVIDIA RTX A6000, Julia 1.12.6, CUDA.jl 6.4.1 and CUDSS.jl 1.0.0
  (`deposit:submission/v080/gpu/run.log` L2-26, `deposit:submission/v080/gpu/setup.log` L68-69,
  `deposit:submission/v080/LOCATOR-CHECK.txt` L112-114).
- The small-channel example gave 97 finite derivatives and a relative difference of
  `5.189177503475582e-12`, as at `eae5e522`
  (`deposit:submission/v080/cpu/aqua-cpu-c3e80627.tar.gz:runs/1.11.9-30786452/channel.log` L2, L5,
  `runs/1.12.5-30786453/channel.log` L2, L5 in the same archive, and
  `deposit:submission/v080/LOCATOR-CHECK.txt` L115).

Figures 1, 3, 5 and 6, Listing 1 and the original channel example used KrakeNN 0.8.0-rc1, commit
`eae5e52292e7440267aaa3e69623228620efb77b` (short `eae5e522`). See
`deposit:figures-src/v08/fig1/record.md` L9, `deposit:figures-src/v08/fig3/record.md` L30,
`deposit:runs/v08-map/constriction/RECEIPT.md` L3, `deposit:figures-src/v08/fig6/record.md` L53,
`deposit:runs/v08-map/listing1/RECEIPT.md` L3 and `deposit:submission/rc1/README.md` L35, L41.
They used the source archive `release.tar`, sha256
`593c4226c70ca08abd44c67b723b7349ed5190eb608d2fcc30590ed4d2a99156`
(`deposit:submission/rc1/SHA256SUMS` L1). To rebuild that archive from a KrakeNN clone:
`git archive --format=tar --output=release.tar eae5e52292e7440267aaa3e69623228620efb77b`.

From `eae5e522` to `c3e80627f`, CUDA and Gmsh became optional, the Gmsh mesh readers moved to
an extension loaded with Gmsh, and the related messages and comments were updated. KrakeNN now
warns when Julia 1.12 or later runs with the native CPU target on a processor with AVX-512
instructions. The test runner skips groups that use Enzyme for automatic
differentiation by default when array bounds checks are forced on. Job scripts now use a
placeholder or a comment for the scheduler project option. Personal paths became relative paths or
placeholders. The release stopped tracking `tmp/`, moved files used by two experimental mesh
tests to `test/fixtures/bodyfit/`, removed Metal from the package dependencies, and set the
version to 0.8.0. It also added the paper reproduction folder, removed old manuscript material
and updated the changelog and citation
(`deposit:submission/v080/LOCATOR-CHECK.txt` L29-41, L43-105).

How paths are written:

- `KrakeNN:<path>` line numbers refer to `eae5e522` except in Fig. 4, where they refer to `c3e80627f`.
- `here:<path>` is a file of this folder. Scripts that are not part of KrakeNN were copied here
  unchanged, except where a change is stated.
- `deposit:<path>` is a file of the data deposit cited in the paper (Data availability), at that
  path inside the deposit: run archives, run folders with their logs and Julia environments, and
  the plotting scripts with their inputs.
- `archive.tar.gz:<member>` is a file inside a run archive of the deposit. List it with `tar tzf`.

The candidate archives mask the cluster account home with the placeholder `<aqua-home>`
(for example, `deposit:submission/rc1/aqua-duct-eae5e522-28989441.tar.gz:receipts/gpu/duct-28989441/command.txt` L1).
The release-check receipts use `<cluster-home>`, `<workstation-home>`, `<workstation>` and
`<gpu-uuid>` for the cluster home, workstation home, workstation name and GPU identifier,
respectively (`deposit:submission/v080/README.md` L17-25).

## Gradient checks against finite differences (CPU test suite)

These test files compare the adjoint gradient with centred finite differences. All ran in the
candidate's 16-stage CPU check on Julia 1.11.9 and 1.12.5, and all passed
(`deposit:submission/rc1/AQUA-eae5e522.md` L3-24). The run script is
`deposit:submission/rc1/run-cpu.pbs` (stages L101-124).

Step and threshold are given as written in each file at `eae5e522` (line numbers of that file).
"Best of" means the test keeps the step with the smallest error.

Lattice Boltzmann 2D

- `KrakeNN:test/ad/gnf_adjoint_test.jl`, testset T5 (Carreau-Yasuda constants, one by one): relative
  steps 1e-2, 1e-3, 1e-4, 1e-5 of each constant (L311, L329); best step within
  1e-3·‖g‖/2 + 1e-3·|FD| (L353, L357, `@test` L361).
- `KrakeNN:test/analytical/lbm_law_test.jl`, testset (c) (network weights, two random unit
  directions): steps 1e-2 to 1e-5 (L136); best relative error ≤ 1e-7 (L144).
- `KrakeNN:test/ad/test_ad_sensitivity.jl` (Enzyme): C3 cylinder radius, step `fd_h=0.05` (L588),
  relative error < 1e-2 (L1143); C1 body force, relative error < 1e-4 (L1123), step not in the
  testset; TC1 buoyancy coefficient, steps 1e-4 and 5e-5 (L807-808), < 1e-4 (L1184); TC3 heated-wall
  position, step `fd_h=0.01` (L1062), < 2e-2 (L1202).
- `KrakeNN:test/ad/test_ad_ve_fd_check.jl` (Enzyme, viscoelastic): step 1e-4·θ for the parameters
  (header L20); relative error < 5e-3 for the radius, < 1e-4 for the parameters (L307-308, `@test` L321).

Lattice Boltzmann 3D

- `KrakeNN:test/analytical/lbm3d_law_test.jl`, testset (c) (network weights, two random
  directions): steps 1e-2 to 1e-5 (L136); best relative error ≤ 1e-6 (L143).
- `KrakeNN:test/ad/gnf3d_adjoint_test.jl`, testset T7 (network weights): steps 1e-2 to 1e-5 (L174);
  best relative error ≤ 1e-6 (L181); K-step gradient against GMRES ≤ 1e-8 (L168).

Finite volumes 2D

- `KrakeNN:test/analytical/incns_fv_adjoint.jl` (Carreau-Yasuda, power law, wall speed, each
  parameter): step 1e-4·max(|θ_k|, 0.01) (L176); error ≤ 1e-6 (L191); against a dense solve ≤ 1e-12 (L166).
- `KrakeNN:test/analytical/incns_fv_densenet_test.jl` (network): step 2e-4 along a direction (L45);
  relative error ≤ 1e-6 (L56); duals ≤ 1e-12 (L37).
- `KrakeNN:test/analytical/incns_fv_immersed_shape.jl` (shape: radius and centre): fixed steps
  `_C5SHAPE_STEPS` = (1e-5, 2e-6, 4e-7) (L43, L79; constant in
  `KrakeNN:test/analytical/incns_fv_immersed_shape_helpers.jl` L6); best step within 2e-7 + 1e-6·|g| (L108).
- `KrakeNN:test/analytical/fv_constriction_cy_test.jl`, testset (c) (law constants and driving force):
  step 1e-4·θ_k and 1e-4·G, Richardson-extrapolated from two steps (L144-145, L176-177); relative
  error ≤ 1e-5 (L148, L180).
- `KrakeNN:test/analytical/incns_fv_thermal_adjoint_test.jl` (heat): steps 1e-3, 3e-4, 1e-4
  (`_FVT4_STEPS`, L10); best relative ≤ 1e-6 and absolute ≤ 1e-9 + 1e-6·|g| (L103-104).
- `KrakeNN:test/analytical/incns_fv_slip_derivatives.jl` (wall slip): steps (1e-3, 1e-4)·max(‖θ‖∞, 1e-3)
  (L48); best relative ≤ 1e-6 (L61).
- `KrakeNN:test/analytical/incns_fv_slip_neural.jl` (neural wall slip): joint bulk and slip gradient
  through the same helper as `incns_fv_slip_derivatives.jl` (L114); pointwise law derivatives at step
  1e-5, ≤ 1e-6 relative (L138-139, L147-148).

Finite volumes 3D

- `KrakeNN:test/analytical/incns_fv3d_adjoint_test.jl` (maps and objectives L125-172; Carreau
  constants and network L181-221): best of steps (1e-4, 2e-5) × scale (helper L63-69); error
  ≤ 2e-7 + 1e-6·|g·d| (L161, L218).
- `KrakeNN:test/analytical/incns_fv3d_thermal_test.jl` (heat): best of steps (1e-4, 2e-5) × scale
  (L86); error ≤ 2e-7 + 1e-6·|g·d| (L269).
- `KrakeNN:test/analytical/incns_fv3d_psi2_net_test.jl` (learned second normal-stress coefficient):
  steps 1e-3 and 1e-4 divided by ‖d‖∞ (L123-124); best error ≤ 1e-9 + 1e-5·|g·d| (L128).
- `KrakeNN:test/analytical/incns_fv3d_conformation_gate_test.jl`, G2 (neural relaxation): steps
  `VE_G2_STEPS` = (1e-4, 1e-5) × s_k (L104; constant in
  `KrakeNN:test/analytical/fv3d_conformation_gate_setup.jl` L21); best error ≤ 1e-6·|g| + 1e-10·|J|/s_k
  (L108, L110; constants in the setup file L22-23).

Not in the list: `KrakeNN:test/analytical/incns_fv3d_conformation_adjoint_test.jl` prints a
comparison of its gradient with finite differences (step 1e-4 × scale, L377-380) without asserting it;
it asserts only a residual derivative against finite differences (step 1e-6 × scale, L145; ≤ 1e-8·scale
+ 1e-12, L153).

Other files that `KrakeNN:test/runtests.jl` presents, by a comment or by the file name, as a check
against finite differences. The paper does not cite them and they were not read for this list:
`KrakeNN:test/analytical/incns_fv_energy_open_bc_test.jl` (runtests L150-151),
`KrakeNN:test/analytical/incns_fv3d_reiner_rivlin_test.jl` (L183-185),
`KrakeNN:test/analytical/incns_fv3d_krylov_test.jl` (L194-195),
`KrakeNN:test/analytical/plane_piv_3d.jl` (L216-217),
`KrakeNN:test/analytical/incns_fv_convection_central.jl` (L257-258),
`KrakeNN:test/fv_die_shape_gradcheck.jl` (L265).

On an RTX A6000, the cylinder shape gradient check gave a maximum relative difference of
9.329e-08 (`deposit:runs/v08-map/controls/hobs_gradcheck.txt` L16 and
`deposit:runs/v08-map/controls/RECEIPT.md` L3). On an H100, the Fig. 4 Stage 0 gradient check
passed for all nine parameters at both the true geometry and start 0. It compared adjoint
slopes with centred differences for perturbations that preserved the same immersed-boundary
layout. The largest absolute slope differences reported were 2.0e-10 at the true geometry
and 3.3e-08 at start 0 (`deposit:runs/v08-fig4/SUBMIT.md` L21-24,
`deposit:runs/v08-fig4/stage0/summary.txt` L2-14 and `here:fig4/hidden_cylinders_windows.jl`
L404-408, L426-434).

## First gradient: the small channel

1. What it shows: the derivative of the mean velocity of a small channel with respect to the last of
   97 network weights, compared with a centred difference.
2. Script: `here:channel/first-gradient.jl` with input `here:channel/channel-input.toml`, copied
   unchanged (sha256 `240e9444…` and `11988bf5…`, `deposit:submission/rc1/SHA256SUMS` L6-7).
3. Command as run on 0.8, from the extracted source archive (`deposit:submission/rc1/run-cpu.pbs` L43, L103):
   `julia --startup-file=no -C x86-64-v3 --project=. --threads=1 first-gradient.jl channel-input.toml`.
   Julia 1.11.9 and 1.12.5, on a cluster node with 4 AMD CPU cores
   (`deposit:submission/rc1/README.md` L35).
   Wall time 13 s and 14 s (`deposit:submission/rc1/AQUA-eae5e522.md` L12).
4. Expected output (stdout, 6 lines): `Relative difference: 5.189177503475582e-12` and
   `Number of finite derivatives: 97`
   (`deposit:submission/rc1/aqua-cpu-eae5e522.tar.gz:runs/1.12.5-28983143/channel.log` L5 and L2; also
   `deposit:submission/rc1/README.md` L44-49). The 0.7.0 reader archive of the same example, with its own
   three-command run script, gives 5.195786657781735e-12 (`deposit:submission/expected-output.txt` L5);
   it reruns 0.7.0, not 0.8.
5. No plot.

## Fig. 1: capability map

1. What it shows: per solver and dimension, which physics computes a flow, which has a tested
   gradient (panel a), and which inputs and mismatches the gradient covers (panel b).
2. No computation: the cells were filled by hand from the test files. Two tables give the source of
   each cell:
   - `here:fig1/cells.csv`, panel (a): one row per cell, with columns `row`, `column`, `state`,
     `test_file` (at `eae5e522`), `testset_line`, `assertion_line`, `release_stage` (stage of the CPU
     release check), `cpu_result` and `gpu_result`. "log L…" in `cpu_result` is a line of
     `deposit:submission/rc1/aqua-cpu-eae5e522.tar.gz:runs/1.12.5-28983143/main_skip_ad.log`.
   - `here:fig1/inputs.csv`, panel (b): one row per input or mismatch, with columns `kind`,
     `quantity`, `column`, `state`, `api_or_definition`, `test_file`, `line_used`, `assertion_line`
     and `runtests_line_or_stage`.
   Both are derived from the tables the plotting script reads, `deposit:briefs/fig1a_cells_calc3.csv`
   and `deposit:briefs/fig1b_inputs_mismatch.csv`, by keeping only the columns above (renamed from
   `test_file_at_eae5e522`, `cpu_result_eae5e522`, `gpu_test_result_calc3`) and dropping the
   free-text assertion, note and internal columns. Three wordings were changed: "calculation 3" became
   "the GPU test run" (one cell), "(no chip)" became "(no GPU mark in Fig. 1a)" (four cells), and
   "see fig1a rows" became "see cells.csv rows" (`inputs.csv`, one cell).
   The GPU outlines of panel (a) come from one run of the GPU test files, driven by
   `here:fig1/gpu_test_driver.jl` (copied unchanged from
   `deposit:runs/v08-map/gpu-tests/scripts/gpu_test_driver.jl`); the filled GPU cores mark the 0.8
   GPU runs of Figs. 3-6 (`deposit:figures-src/v08/fig1/record.md` L30-35, L54-56).
3. Command for each GPU test file (`deposit:runs/v08-map/gpu-tests/scripts/run_gpu_tests.sh` L39, with
   `KRAKEN_REQUIRE_GPU=1 JULIA_NUM_THREADS=8`, L12):
   `julia --startup-file=no -C x86-64-v3 --project=env gpu_test_driver.jl src/test/<file>`, one process
   per file, for the 21 files listed in `run_gpu_tests.sh` L14-34. Julia 1.12.6, NVIDIA RTX A6000 48 GB
   (`deposit:runs/v08-map/gpu-tests/RECEIPT.md` L3). Wall time per file in
   `deposit:runs/v08-map/gpu-tests/gpu_tests.csv`; 29 min 11 s in all (`RECEIPT.md` L5).
   Why the paper says 20 of 26: a GPU test file is one that checks for a device with
   `CUDA.functional`. At `eae5e522` that holds for 25 test files (not counting
   `KrakeNN:test/test_simulation_runner.jl`, which only tests the error raised without a device),
   and `KrakeNN:test/analytical/incns_fv_slip_neural_gpu.jl` reaches the device through the files it
   includes: 26 files. Of the 21 files run, `KrakeNN:test/test_conservative_tree_gpu_pack_2d.jl` loads
   no CUDA code and runs on the host only (`RECEIPT.md` L35), so 20 of the 26 ran. The six not run,
   with the line of `KrakeNN:test/runtests.jl` that includes them: `KrakeNN:test/ad/gnf_adjoint_test.jl`
   (L427), `KrakeNN:test/rheology/gnf_cell_test.jl` (L424), `KrakeNN:test/analytical/EC-RESTART-CUDA.jl`
   (L342), `KrakeNN:test/analytical/EC-SIDEWALLS.jl` (L347), `KrakeNN:test/test_sphere_libb.jl` (L393)
   and `KrakeNN:test/test_sphere_stl_drag_krk.jl` (L394).
4. Expected output: one line `GPUTEST_COUNTS ... status=PASSED` per file; for example
   `incns_fv_adjoint_gpu.jl` 45 passed, 0 failed (`RECEIPT.md` L19). Panel (a) has 22 filled cells,
   15 with a gradient checked on the CPU (`deposit:figures-src/v08/fig1/record.md` L10).
5. Plot: `deposit:figures-src/v08/fig1/fig1_capability_map.py`; command in
   `deposit:figures-src/v08/fig1/record.md` L44 (Python 3.11, matplotlib 3.10.9, env `kraken-v0-3-figures`).

## Fig. 2: the loop

1. What it shows: a drawing of the loop from a parameter to the steady flow and back by one adjoint solve.
2. No computation, no data.
3. -
4. -
5. Plot: `deposit:figures-src/v08/fig2/fig2_loop.py`; command
   `conda run -n kraken-v0-3-figures python figures-src/v08/fig2/fig2_loop.py`
   (`deposit:figures-src/v08/fig2/inputs.md` L9).

## Listing 1: a formula and a network, one call

1. What it shows: a 3D finite-volume duct where a Carreau-Yasuda formula (5 constants) and a small
   network (9 weights) get the gradient of the same velocity mismatch from `fv_steady_gradient`.
2. Scripts, copied from `deposit:runs/v08-map/listing1/`:
   - `here:listing1/listing1_print_layout.jl`: the listing as printed in the paper (unchanged).
   - `here:listing1/listing1.jl`: the same statements before the print layout. Only its line 1, a
     comment written while drafting, is replaced by "Listing 1 before the print layout; see README
     for how it was run."; lines 2-13 give the source line in KrakeNN of each statement.
   - `here:listing1/listing1_fd_check.jl`: compares both gradients with centred finite differences
     along one random direction; it includes `listing1.jl` from its own folder (unchanged).
3. MISSING: the exact command line was not logged. The run record gives: lab workstation, CPU only
   (`CUDA_VISIBLE_DEVICES` empty), Julia 1.12.6, flag `-C x86-64-v3`, KrakeNN from the archive
   (`deposit:runs/v08-map/listing1/RECEIPT.md` L3-6). Wall time not logged.
4. Expected output of the listing (4 lines, identical for both layouts, `RECEIPT.md` L7-8, L15-19):
   `5 parameters, J = 1.7184730704563906, ...` and `9 parameters, J = 3.935415155781544, ...`
   (`deposit:runs/v08-map/listing1/run1.log` L3-4). Finite-difference check at step 1e-6: relative
   difference 2.94e-8 for the formula and 9.81e-9 for the network
   (`deposit:runs/v08-map/listing1/fd_check.log` L14, L24).
5. No plot.

## Fig. 3: network viscosity learned from velocity planes in a 3D duct

1. What it shows: a 26-weight network viscosity fitted by BFGS to synthetic stereo-PIV planes and the
   flow rate in a 64 × 32 × 32 finite-volume duct with a bar.
2. Scripts: `KrakeNN:docs/showcase/piv_fit/run_piv_fit.pbs`, which runs
   `KrakeNN:docs/showcase/piv_fit/piv_fit_showcase.jl` (L40).
3. Command as run (`deposit:submission/rc1/aqua-duct-eae5e522-28989441.tar.gz:receipts/gpu/duct-28989441/command.txt` L1):
   `env W=<run dir> NCPUS=6 SEED_DEPOT=<depot> SHOWCASE_N=32 SHOWCASE_ITERS=120 SHOWCASE_OPT=bfgs SHOWCASE_H=8 SHOWCASE_L=1 SHOWCASE_MONOTONE=1 SHOWCASE_SEED=3 SHOWCASE_NET_SEED=7 SHOWCASE_RENDER=0 SHOWCASE_PROBE=0 SHOWCASE_OUT=<run dir>/out_full FV5_LINSOLVE=krylov FV5_PRECOND=p4 bash src/docs/showcase/piv_fit/run_piv_fit.pbs`,
   with `JULIA_CUDA_USE_COMPAT=false JULIA_LOAD_PATH='@:@stdlib'` set before
   (`deposit:submission/rc1/run-gpu.pbs` L42-43). Julia 1.12.5 (`environment.txt` L5 in the archive),
   NVIDIA H100 80GB HBM3, MIG slice 1g.10gb (`device.json` L2 in the archive), cluster job 28989441
   (`deposit:figures-src/v08/fig3/record.md` L30-32).
   Wall time 791 s for the whole job (`wrapper-exit.txt` L3 in the archive); 228.90 s from program
   start to the accepted state (`snapshots/iter_055.toml` L15 in the archive).
4. Expected output: the folder `out_full/` (`static.toml`, `summary.toml`, `snapshots/`); stop on the
   gradient criterion at iteration 55 and law error max 0.026568337936049846
   (`aqua-duct-eae5e522-28989441.tar.gz:summary.toml` L4, L5). Plane RMS error 0.65655 → 0.02378
   (`deposit:submission/rc1/GPU-eae5e522-figures.md` L13).
5. Plot: `deposit:figures-src/fig_showcases.py` through `deposit:figures-src/v08/fig3/render.sh`; plotted
   data exported by `deposit:figures-src/v08/fig3/export_data.py`. Command `bash figures-src/v08/fig3/render.sh`
   (`deposit:figures-src/v08/fig3/record.md` L43). It reads both the duct and the cylinder archives.

## Fig. 4: three hidden cylinders from noisy velocity windows

1. The figure shows the centres and radii of three cylinders (nine unknowns) recovered from
   noisy velocity observations in a two-dimensional finite-volume channel at Reynolds number
   Re = 20. The fit uses the adjoint shape gradient, the derivative of the misfit with respect
   to cylinder geometry, and BFGS, a quasi-Newton optimisation method. The runs used KrakeNN
   `c3e80627f` (`here:fig4/hidden_cylinders_windows.jl` L14-24, L70-78, L294-301, L570-587 and
   `deposit:runs/v08-fig4/SUBMIT.md` L8-9).

   The figure shows arm B at start 0, the `sizes` start from the 0.8 example. It holds the radii
   fixed for the first 15 iterations, then restarts BFGS with all nine unknowns free. Arm C
   uses the same start, data and two-stage driver, with all nine unknowns free in both stages.
   The first measurement, arm A in Stage 0, uses a single BFGS run with all nine unknowns free
   (`KrakeNN:docs/showcase/hidden_obstacles/hidden_obstacles.jl` L113-117,
   `here:fig4/hidden_cylinders_windows.jl` L18-20, L92-96 and
   `deposit:runs/v08-fig4/SUBMIT.md` L23-25, L33-37).

2. Scripts copied from the paper repository (`deposit:runs/v08-fig4/SUBMIT.md` L3-6,
   SHA-256 checksums in `deposit:submission/v080/LOCATOR-CHECK.txt` L1-5). The first three are
   unchanged. `run_fig4.pbs` differs from the script as run (`deposit:runs/v08-fig4/scripts/run_fig4.pbs`,
   `8e5e302140b2c799f1a49e4878baa78770fd35f669bbed55fe058d4d841c6200`) in lines 19-21 only, where a
   guard that refused one faulty GPU node of the cluster is replaced by a comment; the Julia script
   stops at start if CUDA is not functional (`here:fig4/hidden_cylinders_windows.jl` L9).
   - `here:fig4/hidden_cylinders_windows.jl` — `0262c76feae59b5b64f79dada34340ef02eb3fa78f6a0bc290a3f34609f4fca7`
   - `here:fig4/bfgs.jl` — `bdcf0c64a33aa2c7aa1a301aa55a4aa22c90041f040cfc6e135a3a292eadfdca`
   - `here:fig4/Project.toml` — `96070e7580505221cdb63a0e506de93f616eefb32cb91aea1386bf4bed4eb63b`
   - `here:fig4/run_fig4.pbs` — `48c2427dfbcdae9b926a106736fae316e2b584c969dd08e920010f9f1eaffaef`

   Both velocity components are generated at the true geometry on the fine grid (`n = 64`) and
   fitted on the coarser grid (`n = 32`, with `n` the cells per unit length). They are averaged in
   square bins of side `1/8` over the full channel height in the streamwise windows
   `[0, 1]`, `[3, 3.5]`, `[5.5, 6]` and `[8, 10]`, with Gaussian noise of standard deviation
   2% of the largest absolute noiseless component added to the fine-grid observations
   (noise seed `20261216`, start-generation seed `20261217`).
   The reference misfit `J_ref = 0.0010627822247661705` is the coarse-grid misfit at the true
   geometry against these same noisy observations, half the squared residual norm divided by
   the squared norm of the noisy data
   (`here:fig4/hidden_cylinders_windows.jl` L14-24, L46-49, L120-139, L188, L325-353 and
   `deposit:runs/v08-fig4/stage0/data.toml` L1, L7, L10, L13, L17).

3. Command as run on the cluster from the directory containing `fig4/`, with account paths masked
   (`deposit:runs/v08-fig4/SUBMIT.md` L3-6, L11-22, L27-32). Substitute the values listed below.

   ```sh
   qsub -N <name> -l select=1:ncpus=8:ngpus=1:mem=64GB:gpu_id=H100 -l walltime=<limit> \
     -v "W=<cluster-home>/krakenn_p1/fig4w,KRAKEN_SRC=<cluster-home>/krakenn_p1/krakenn-c3e80627f,KRAKEN_COMMIT=c3e80627f329bb57312f8af38de4cc9349e2a458,FIG4_NOISE_SEED=20261216,FIG4_START_SEED=20261217,FIG4_OUT=<cluster-home>/krakenn_p1/fig4w/production,<step variables>" \
     fig4/run_fig4.pbs
   ```

   - Stage 0 used `fig4_stage0`, limit `02:30:00`, and `FIG4_STEP=stage0`. Job wall time `00:25:46`.
   - Arms B and C used `fig4_B0`, limit `00:50:00`, and
     `FIG4_STEP=fits,FIG4_ARMS=BC,FIG4_FIRST=0,FIG4_LAST=0`. Job wall time `00:07:38`.

   Both used Julia 1.12.5 and an NVIDIA H100 80 GB HBM3
   (`deposit:runs/v08-fig4/stage0/run_record.toml` L5, L8 and
   `deposit:runs/v08-fig4/arm_B/start_00/run_record.toml` L6, L9).

4. Expected output in `deposit:runs/v08-fig4/` (`SUBMIT.md` L23-25, L33-37)
   - Arm B reaches the reference misfit, `J/J_ref = 0.98416049` after 56 iterations,
     6.268 s per iteration and 351.007 s total fit time. Centre errors in cylinder order are
     `[0.009524, 0.002086, 0.012669]` and radius errors are `[0.001900, 0.004305, 0.003218]`
     (`deposit:runs/v08-fig4/arm_B/start_00/summary.toml` L2, L7, L13, L16, L18-22).
   - Arms C and A stop with the first radius `R1` at its lower bound, `0.2`, and
     `J/J_ref = 13.90093` in each case
     (`deposit:runs/v08-fig4/arm_C/start_00/summary.toml` L2, L14, L18, L29-30,
     `deposit:runs/v08-fig4/arm_A/start_00/summary.toml` L2, L14, L18, L29-30 and
     `here:fig4/hidden_cylinders_windows.jl` L53-58).
5. The plotting script is in the data deposit cited in the paper's Data availability section.

## Fig. 5: Carreau-Yasuda law and driving forces fitted in a periodic constriction

Grid spacings: the channel height is H = 4 (`CY_HEIGHT`, `KrakeNN:benchmarks/fv_constriction_cy/common.jl`
L67), so the variables `CYFIT_H=1/32` and `1/16` below are the paper's fit grids h = H/128 and
h = H/64, and the data grids `CYFIT_DATA_H=1/64` and `1/32` are H/256 and H/128.

1. What it shows: the four Carreau-Yasuda constants and three driving forces fitted to velocities in
   a window of a 2D finite-volume constriction (Sunol et al.), on two grids, with the speed field of
   panel (a).
2. Scripts: `KrakeNN:benchmarks/fv_constriction_cy/aqua_fit.sh`, which runs
   `KrakeNN:benchmarks/fv_constriction_cy/run_twin_fit.jl` (L48). Panel (a) field:
   `here:fig5/fig6_export_field.jl` (the file name is the one used in the run), copied from
   `deposit:runs/v08-map/constriction/scripts/fig6_export_field.jl` with one change: its header comment,
   lines 1-3, 5-8, 11 and 13-17 of the original (written before the run, with cluster instructions,
   "NOT run yet", the development branch and working paths), is replaced by the one
   line "Run on an RTX A6000; see README for the command." The code below it is unchanged. It
   includes `src/benchmarks/fv_constriction_cy/common.jl` from the working directory (L12).
3. Commands as run (`deposit:runs/v08-map/constriction/scripts/run_constriction.sh` L17-19, L23-25, L28;
   each fit's command also in its `PROVENANCE.toml` L12), from a directory holding `src/` (the
   extracted archive) and `env/` (KrakeNN with CUDA.jl 6.4.1 and CUDSS.jl 1.0.0):
   - h = H/128: `CYFIT_BACKEND=cuda CYFIT_H=1/32 CYFIT_DATA_H=1/64 CYFIT_NOISE=0.01 CYFIT_SEED=1 CYFIT_MAXITER=800 CYFIT_START=0.2,1.0,0.95,1.5 CYFIT_FIT_G=1 CYFIT_FORCES=1.25,5,20 CYFIT_TAG=h32_d64_flows3 bash src/benchmarks/fv_constriction_cy/aqua_fit.sh`
   - h = H/64: the same with `CYFIT_H=1/16 CYFIT_DATA_H=1/32 CYFIT_TAG=h16_d32_flows3`
   - `julia --startup-file=no --project=env fig6_export_field.jl out/field_h32.csv`
   Julia 1.12.6, NVIDIA RTX A6000 48 GB (`deposit:runs/v08-map/constriction/run.log` L4-5). Wall time
   507 s (h = H/128), 153 s (h = H/64), 66 s (field) (`run.log` L7, L6, L9). The Julia environment
   used is `deposit:runs/v08-map/constriction/env/` (Project.toml, Manifest.toml).
4. Expected output: `out/h32_d64_flows3/result.toml` and `history.csv`, same for `h16_d32_flows3`,
   and `out/field_h32.csv`. The `result.toml` and `PROVENANCE.toml` of each fit are copied into this
   folder, unchanged except for the masking stated at the top; the first comment line of each
   `PROVENANCE.toml` refers to files of the run folder `deposit:runs/v08-map/constriction/`.

   Main fit, h = H/128 (`here:fig5/main/`, from `deposit:runs/v08-map/constriction/out/h32_d64_flows3/`):
   - 244 iterations (`here:fig5/main/result.toml` L63); maximum relative viscosity error 0.01631 in
     the band of shear rates the flows visit, 5th percentile of the weakest flow to 95th of the
     strongest (L149; band limits L147-148).
   - Driving forces: relative errors -1.35 %, -0.12 %, +1.98 % (L37; fitted L35, true L40).
   - Constants: relative errors a -11.5 %, η∞ +50.5 %, λ -0.13 %, n -1.5 % (L81-84; fitted L28-32,
     true L122-126).
   - Mismatch: 0.6687 at the start, 9.516e-4 at the end (L58, L56). The noise floor is the sum of the
     three per-flow values at L11, 9.373e-4, so the end value is 1.5 % above it. The true constants give
     1.355e-3 on the fit grid, the sum of L12, larger than the fitted ones.

   The two controls named in the text, copied into `here:fig5/controls/<tag>/`:
   - Coarse grid, h = H/64 (dashed curve in panel b): the second command above, tag `h16_d32_flows3`,
     data from h = H/128 (command also in `here:fig5/controls/h16_d32_flows3/PROVENANCE.toml` L12).
     Wall time 153 s (`deposit:runs/v08-map/constriction/run.log` L6). Result: 180 iterations, maximum
     relative viscosity error 0.07668 in its band (`here:fig5/controls/h16_d32_flows3/result.toml` L63, L149).
   - One flow alone (not drawn): only the middle force G = 5 observed, h = H/128 (no `CYFIT_FORCES`):
     `CYFIT_BACKEND=cuda CYFIT_H=1/32 CYFIT_DATA_H=1/64 CYFIT_NOISE=0.01 CYFIT_SEED=1 CYFIT_MAXITER=800 CYFIT_START=0.2,1.0,0.95,1.5 CYFIT_FIT_G=1 CYFIT_TAG=h32_d64_G_n01_s1 bash src/benchmarks/fv_constriction_cy/aqua_fit.sh`
     (`run_constriction.sh` L23-25; `here:fig5/controls/h32_d64_G_n01_s1/PROVENANCE.toml` L12).
     Wall time 200 s (`deposit:runs/v08-map/constriction/run.log` L8). Result: 219 iterations; the
     exponent ends at a = 9.999986168159746, at the bound a < 10 of the admitted parameter range;
     maximum relative viscosity error 0.1619 (`here:fig5/controls/h32_d64_G_n01_s1/result.toml` L59,
     L34, L113; the bound is stated in `deposit:runs/v08-map/constriction/RECEIPT.md` L17).
5. Plot: `deposit:figures-src/v08/fig5/fig5_constriction.py`; command in
   `deposit:figures-src/v08/fig5/record.md` L77.

## Fig. 6: cost of one gradient against one forward solve

Three cases, three runs.

### Lattice Boltzmann 3D (H100)

1. What it shows: gradient time over forward time for the 3D lattice-Boltzmann network case, 32³ and
   64³, with the K-step adjoint and with plain GMRES.
2. Scripts: `KrakeNN:benchmarks/results/p1-v07/pbs/h100.pbs` → `KrakeNN:benchmarks/results/p1-v07/pbs/run_job.sh`
   → `KrakeNN:benchmarks/results/p1-v07/E13/produce.jl` (`run_job.sh` L39).
3. Command as run (`deposit:submission/rc1/aqua-gradient-eae5e522-28989442.tar.gz:receipts/gpu/gradient-28989442/command.txt` L1):
   `bash staging/benchmarks/results/p1-v07/pbs/h100.pbs`, with `EVIDENCE_ROWS=E13 EVIDENCE_THREADS=16
   EVIDENCE_MIG_ALLOCATION=full-H100` and the Julia 1.12.5 binary (`deposit:submission/rc1/run-gpu.pbs` L45-47).
   Full NVIDIA H100 80 GB, 16 cores, cluster job 28989442
   (`deposit:submission/rc1/GPU-eae5e522-gradient.md` L3 and L16).
   Wall time 797 s for the job (`wrapper-exit.txt` L3 in the archive).
4. Expected output: `data.csv` and `manifest.toml`. Gradient over forward 1.1636 (32³, K-step) and
   1.3949 (64³, K-step); 4.40 and 21.13 with GMRES
   (`aqua-gradient-eae5e522-28989442.tar.gz:data.csv` L3, L5, L2, L4).

### Finite volumes, lid-driven cavity 512² and 1024² (RTX A6000)

1. What it shows: first gradient time over Newton solve time, six parameter maps × objectives.
2. Script: `KrakeNN:benchmarks/fv_c4/c4_gpu.jl`, run unchanged (the copy in the run folder,
   `deposit:runs/v08-map/fv-gradient-cost/scripts/c4_gpu.jl.from-archive`, is identical).
3. Command as run (`deposit:runs/v08-map/fv-gradient-cost/scripts/run_cost.sh` L20, with
   `JULIA_NUM_THREADS=8`, L15): `KRAKEN_REQUIRE_GPU=1 julia --startup-file=no --project=<env> src/benchmarks/fv_c4/c4_gpu.jl > c4_gpu.txt`.
   Julia 1.12.6, NVIDIA RTX A6000 48 GB (`deposit:runs/v08-map/fv-gradient-cost/run.log` L4-5). Wall
   time 580 s, including the two C4 test files (`run.log` L6).
4. Expected output: `c4_gpu.txt`. Test summary 1364 of 1364 passed (`c4_gpu.txt` L10); 1024²: Newton
   112.68 s, first gradient 14.423 s for uniform ν and lid drag (`c4_gpu.txt` L85, L87), in
   `deposit:runs/v08-map/fv-gradient-cost/`.

### Finite volumes, constriction h = H/128 (RTX A6000)

1. What it shows: gradient (five law constants and the driving force) over Newton solve, at the true
   law and G = 5.
2. Script: `here:fig6/time_constriction_gradient.jl`, copied from
   `deposit:runs/v08-map/fv-gradient-cost/time_constriction_gradient.jl` with two comment lines
   changed: line 1 (a pointer to the paper's working notes) now starts "Run on an RTX A6000; see
   README for the command.", and line 8 names Fig. 6 instead of a run record. The code is unchanged.
   It includes
   `benchmarks/fv_constriction_cy/common.jl` from the directory given by `KRAKEN_SRC` (L38-39).
3. Command as run (`run_cost.sh` L27-28):
   `KRAKEN_SRC=<run dir>/src COST_OUT=<run dir>/constriction_cost COST_COMMIT=<commit> julia --startup-file=no --project=<env> time_constriction_gradient.jl > constriction_cost.txt`.
   Same machine and Julia as the cavity. Wall time 78 s (`deposit:runs/v08-map/fv-gradient-cost/run.log` L8).
   The Julia environment used is `deposit:runs/v08-map/fv-gradient-cost/env/`.
4. Expected output: `constriction_cost/cost.csv` and `manifest.toml`. Second gradient call
   0.108 s, 0.0561 of the Newton solve (`deposit:runs/v08-map/fv-gradient-cost/constriction_cost/cost.csv`
   L3, columns `gradient_total_s` and `gradient_over_newton`); forward 4.526 s
   (`deposit:runs/v08-map/fv-gradient-cost/constriction_cost.txt` L25).

### Plot

`deposit:figures-src/v08/fig6/fig6_gradient_cost.py`; command in `deposit:figures-src/v08/fig6/record.md`
L12. It reads `deposit:briefs/fig6_lbm_rows.csv` (extracted from the LBM `data.csv` by
`deposit:briefs/extract_tables.py`) and `deposit:briefs/fig6_fv_rows.csv` (made by
`deposit:briefs/extract_fig6_fv.py` from `c4_gpu.txt` and `cost.csv`).

## Fig. 7: steady adjoint against backpropagation through time

Fig. 7 is not documented in this folder. Its runs use KrakeNN 0.8.0 unchanged (source at commit
`c3e80627f`); its scripts, commands, run records and expected output are in the data deposit
cited in the paper's Data availability section.
