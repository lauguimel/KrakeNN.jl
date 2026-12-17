using Test
using KrakeNN

# KRAKEN_TEST_SHARD="k/N" runs only the k-th of N shards of the suite, so CI
# can spread it over N parallel jobs (the pull-request tier took 63 min on
# Julia 1.11 and 81 min on 1.12 in one process, run 43037632029). Every suite
# file goes through `test_file`, which skips the files of the other shards;
# with the variable unset it is a plain `include`. Assignment and cost table:
# test/shards.jl. test/shard_check.jl verifies that no file is lost.
include("shards.jl")
const SHARD = KrakenTestShards.parse_shard(get(ENV, "KRAKEN_TEST_SHARD", ""))
const SHARD_ASSIGNMENT = SHARD === nothing ? nothing : KrakenTestShards.assignment(SHARD[2])
const SHARD_FILES_RUN = String[]

# In one process, a file can lean on a `using` done by an earlier file: several
# call `norm` or `CPU()` without importing LinearAlgebra or KernelAbstractions
# (seen in the CUDA-gated files and their helpers). A shard drops most earlier
# files, so it loads both up front. Both are in test/Project.toml.
if SHARD !== nothing
    using LinearAlgebra
    using KernelAbstractions
    @info "Running test shard $(SHARD[1])/$(SHARD[2]) (KRAKEN_TEST_SHARD)"
end

function test_file(path::AbstractString)
    if SHARD !== nothing
        KrakenTestShards.shard_of(path, SHARD[2], SHARD_ASSIGNMENT) == SHARD[1] || return nothing
        push!(SHARD_FILES_RUN, path)
    end
    return include(path)
end

# KRAKEN_SKIP_AD=true drops every Enzyme-driven tier: the AD sensitivity tests
# and the calibration twin experiments. Measured on 2026-09-15 (CI, Julia 1.11,
# ubuntu-latest), those are 93 min of the suite's 165 min — 56% of wall-clock
# for the seam that changes least often. The pull-request CI stage sets it; the
# full suite on dev/platform and the nightly run do not. Pkg.test forces bounds
# checks on by default, which miscompiles Enzyme reverse mode (#39, #41).
# An explicit environment setting retains precedence, including "false".
const SKIP_AD = get(ENV, "KRAKEN_SKIP_AD",
                    Base.JLOptions().check_bounds == 1 ? "true" : "false") == "true"
const AD_SKIP_REASON = haskey(ENV, "KRAKEN_SKIP_AD") ? "KRAKEN_SKIP_AD=true" : "--check-bounds=yes"
if !haskey(ENV, "KRAKEN_SKIP_AD") && Base.JLOptions().check_bounds == 1
    @info "Skipping Enzyme tiers: forced bounds checking (--check-bounds=yes, the Pkg.test default) miscompiles Enzyme reverse mode (crashes on Linux, wrong gradients on macOS; #39, #41). To run them, set KRAKEN_SKIP_AD=false and use Pkg.test(julia_args=[\"--check-bounds=auto\"])."
end

# KRAKEN_SKIP_VE3D=true drops the ten full 3D viscoelastic flow validations.
# Measured 2026-09-16 on the non-AD suite, they are 52% of its wall-clock — and
# unlike the cheap operator tests above them, their domain size IS the test:
# shrinking them would mean loosening their analytical tolerances, which
# AGENTS.md classes as a regression. So they move stage rather than shrink.
const SKIP_VE3D = get(ENV, "KRAKEN_SKIP_VE3D", "false") == "true"

if get(ENV, "KRAKEN_AD_ONLY", "false") == "true"
    include("ad/test_ad_sensitivity.jl")
    exit()
end

# KRAKEN_ONLY=<path relative to test/> runs a single test file and exits.
#
# Added because diagnosing the Enzyme segfault in ad/test_ad_ve_sensitivity.jl
# had no cheap route: KRAKEN_AD_ONLY runs a different file, and reaching the
# crashing one otherwise costs the whole suite — 2h45 on CI — per attempt.
# The crash does not reproduce on macOS arm64 (verified 2026-09-16: 19/19 in
# 22.5 s on Julia 1.11.9, with and without CUDA loaded), so it has to be
# diagnosed on the CI platform itself.
#
#   KRAKEN_ONLY=ad/test_ad_ve_sensitivity.jl julia --project -e 'using Pkg; Pkg.test()'
#
# Or on CI: run the workflow manually and set the `only` input.
let only = get(ENV, "KRAKEN_ONLY", "")
    if !isempty(only)
        isfile(only) || error("KRAKEN_ONLY: no such test file: $(only)")
        @info "Running a single test file (KRAKEN_ONLY)" file=only
        include(only)
        exit()
    end
end

# KRAKEN_ONLY=<relative path> runs a single test file and exits. Added because
# diagnosing the Enzyme segfault in ad/test_ad_ve_sensitivity.jl had no cheap
# route: KRAKEN_AD_ONLY runs a different file, and reaching the crashing one
# otherwise means paying the whole suite (2h45 on CI) per attempt.
#
#   KRAKEN_ONLY=ad/test_ad_ve_sensitivity.jl julia --project -e 'using Pkg; Pkg.test()'
let only = get(ENV, "KRAKEN_ONLY", "")
    if !isempty(only)
        isfile(only) || error("KRAKEN_ONLY: no such test file: $(only)")
        @info "Running a single test file (KRAKEN_ONLY)" file=only
        include(only)
        exit()
    end
end

# IncNS + solve-services tier (platform contract, linear-solve seam, Poisson
# services, IncNS drivers, scalar transport). Runs after the LBM tier by
# default; KRAKEN_INCNS_ONLY=true runs it alone (mirrors KRAKEN_AD_ONLY).
# Heavy validations (Ghia cavities, MG MMS up to 512²) additionally gate on
# KRAKEN_TEST_HEAVY=true.
function run_incns_testset()
    @testset "IncNS + solve services" begin
        # Platform-contract parity (IncNS wrapper vs direct driver call).
        test_file("platform/incns_contract_test.jl")

        # Solve services: linear-solve seam + elliptic (Poisson) MMS receipts.
        test_file("analytical/linear_solve_nonsym.jl")
        test_file("analytical/linear_solve_refactor_transpose.jl")   # C0: refactorize / transpose / multi-RHS
        test_file("analytical/poisson_mms.jl")
        test_file("analytical/poisson_embedded_mms.jl")
        test_file("analytical/poisson_embedded_fvfd_mms.jl")

        # LinearSolve.jl front-end (weakdep ext). Guard the LOAD, not the
        # tests (Enzyme-guard pattern), so real ext failures still surface
        # when LinearSolve IS present in the environment.
        let ls_ok = try
                @eval Main using LinearSolve
                true
            catch
                false
            end
            if ls_ok
                test_file("analytical/poisson_linearsolve_mms.jl")
            else
                @info "Skipping LinearSolve front-end tests (LinearSolve not loadable in this environment)"
            end
        end

        # cuDSS GPU direct path (weakdep ext) — self-gated on CUDA.functional()
        # inside the file; skips cleanly on CPU-only boxes.
        test_file("analytical/poisson_cudss_gpu.jl")
        # C0 cuDSS contract (refactorize, transpose gate, multi-RHS, zero
        # allocation) — same self-gating; KRAKEN_REQUIRE_GPU=1 makes a skip fail.
        test_file("analytical/linear_solve_cudss_c0_gpu.jl")

        # FVFD velocity-operator trio (grad/div/laplacian + embedded variants).
        test_file("analytical/incns_grad_div_laplacian_mms.jl")

        # IncNS drivers + scalar transport, analytical validation.
        test_file("analytical/incns_poiseuille.jl")
        test_file("analytical/incns_unsteady_taylor_green.jl")
        test_file("analytical/incns_unsteady_startup_channel.jl")
        test_file("analytical/incns_manifold.jl")   # fast (~4 s CPU): stays non-heavy
        test_file("analytical/incns_momentum_advection_order.jl")
        # C1 steady FV residual (KA kernel, generic eltype): exact discrete
        # solutions, MMS orders, duals vs FD, SIMPLE cavity agreement (~15 s CPU)
        test_file("analytical/incns_fv_steady_residual.jl")
        # its GPU parity + zero-allocation contract — self-gated on CUDA;
        # KRAKEN_REQUIRE_GPU=1 makes a skip fail
        test_file("analytical/incns_fv_steady_residual_gpu.jl")
        # C2 Newton on that residual: coloured dual Jacobian (same KA kernels
        # as GPU) vs dense, quadratic convergence, one analysis, Ghia, SIMPLE
        # (~15 s CPU), and its opt-in GPU/cuDSS contract
        test_file("analytical/incns_fv_newton.jl")
        test_file("analytical/incns_fv_layout_test.jl")
        test_file("analytical/incns_fv_energy_test.jl")
        # open thermal sides: inlet T, zero-gradient outlet, Dirichlet solids;
        # Graetz vs series, energy balance, Jacobian, adjoint FD (~1 min CPU, estimated)
        test_file("analytical/incns_fv_energy_open_bc_test.jl")
        test_file("analytical/incns_fv_thermal_coupling_test.jl")
        test_file("analytical/incns_fv_thermal_adjoint_test.jl")
        test_file("analytical/incns_fv_e5_compare_smoke_test.jl")
        test_file("analytical/incns_fv_energy_theta_test.jl")
        test_file("analytical/incns_fv_energy_floor_test.jl")
        # S1: independent scalar rows, singleton compatibility and all-scalar Newton gates
        test_file("analytical/incns_fv_two_scalars_test.jl")
        # State-scalar law inputs and the complete multi-scalar adjoint.
        test_file("analytical/incns_fv_two_scalars_adjoint_test.jl")
        # CUDA/cuDSS parity for transported scalars and law gradients.
        test_file("analytical/incns_fv_two_scalars_gpu.jl")
        test_file("analytical/incns_fv_newton_gpu.jl")
        test_file("analytical/incns_fv_energy_gpu.jl")
        # C3 GNF viscosity in that residual: exact-stencil pattern, Jacobian
        # through nu(U) vs dense ForwardDiff, power-law Poiseuille, n = 1 vs
        # Newtonian, CY obstacle channel vs the LBM GNF driver (~50 s CPU),
        # and its opt-in GPU/cuDSS contract
        test_file("analytical/incns_fv_gnf.jl")
        test_file("analytical/incns_fv_law_test.jl")
        test_file("analytical/incns_fv_law_contraction_test.jl")
        test_file("analytical/incns_fv_densenet_test.jl")
        test_file("analytical/nn_law_gpu.jl")   # self-gated on CUDA.functional()
        test_file("analytical/incns_fv_jacobian_pattern_test.jl")
        # 3D steady FV (plan I1, V0): reduction to 2D, coloured = dense Jacobian,
        # MMS smoke, simple-shear law invariant, kernel inference (~30 s CPU)
        test_file("analytical/incns_fv3d_test.jl")
        # 3D discrete adjoint (plan I2, V3): composite PIV objective vs piv_misfit,
        # adjoint vs centred FD for every map × objective, law contraction vs
        # duals, `abs` convention at zero-flux faces (~25 s CPU)
        test_file("analytical/incns_fv3d_adjoint_test.jl")
        # 3D Reiner-Rivlin stress (Psi2 term in the traction): Psi2 = 0 == GNF,
        # Jacobian vs duals and FD, Psi2 = c eta, adjoint vs FD, Giesekus
        # 16 x 16 duct slice eight-vortex sign pattern (80 assertions)
        test_file("analytical/incns_fv3d_reiner_rivlin_test.jl")
        # learned Psi2 (NeuralPsi2Law, TinyMLP g(Wi)) in the same slice: law
        # value and duals, adjoint of a velocity misfit vs centred FD
        test_file("analytical/incns_fv3d_psi2_net_test.jl")
        # Giesekus Psi2 = c eta control law: value and duals, c = 0 residual,
        # and an 8 x 8 CPU solve reporting the secondary-flow discretisation floor
        test_file("analytical/incns_fv3d_psi2_prop_test.jl")
        # 3D branch K (plan I4): GMRES + ILU(0) on the assembled Jacobian vs the
        # direct branch — solves (forward, transposed), Newton state, adjoint
        # gradients (both flow-rate border treatments) and one FD check
        test_file("analytical/incns_fv3d_krylov_test.jl")
        # 3D energy equation (plan I3, step 5): z-extrusion = h x 2D energy rows,
        # coloured = dense with energy rows, thermal law adjoint vs duals and FD,
        # thermal Newton (branches D and K), heating continuation (~60 s CPU)
        test_file("analytical/incns_fv3d_thermal_test.jl")
        # 3D conformation tensor (plan CONF-1): pointwise law, Giesekus closed form,
        # default path, coloured = dense, Oldroyd-B Poiseuille, Giesekus Couette
        test_file("analytical/incns_fv3d_conformation_test.jl")
        # 3D conformation relaxation-parameter adjoint (plan F1): residual duals vs
        # FD, fv_set_params! keeps the coefficients, domain errors, transposed
        # solve, tangent vs adjoint (Giesekus); GPU part opt-in
        test_file("analytical/incns_fv3d_conformation_adjoint_test.jl")
        # 3D conformation derivative gate (plan F2): coverage matrix G1-G3 on CPU,
        # G4 GPU vs CPU (opt-in), GPU N = 24 Giesekus row with KRAKEN_VE_ADJOINT_FULL=1
        test_file("analytical/incns_fv3d_conformation_gate_test.jl")
        test_file("analytical/incns_fv_gnf_gpu.jl")
        # C4 steady discrete adjoint on the Newton factors: parameter duals vs
        # dense ForwardDiff, adjoint vs FD (Taylor) and vs tangent, one analysis,
        # dQ/dν = −Q/ν (~25 s CPU), and its opt-in GPU contract
        test_file("analytical/incns_fv_adjoint.jl")
        test_file("analytical/incns_fv_adjoint_gpu.jl")
        # Plane-PIV observation operator for 3D fields: linear exactness, adjoint, FD gradient, duct.
        test_file("analytical/plane_piv_3d.jl")
        # C5-S012 immersed geometry, wall closures and preservation of C1-C4.
        test_file("analytical/incns_fv_immersed.jl")
        test_file("analytical/incns_fv_immersed_mms.jl") # C5-S3: injected/solved local wall MMS
        test_file("analytical/incns_fv_aligned_c1.jl") # A0: aligned C1 local reference, no order gate
        test_file("analytical/incns_fv_immersed_objectives.jl") # C5: residual/surface force and torque
        test_file("analytical/incns_fv_immersed_mass.jl") # C5: closed-domain M1 balance and pressure pins
        test_file("analytical/incns_fv_immersed_m3_algebra.jl") # M3: identities, exact Jacobian and full rank first
        test_file("analytical/incns_fv_immersed_mass_compiler.jl") # M3: inferred numerical kernels
        test_file("analytical/incns_fv_immersed_mass_contract.jl") # M3: default, topology and GNF contracts
        test_file("analytical/incns_fv_immersed_mass_quadrature.jl") # M3: preserve physical-target uncertainty
        test_file("analytical/incns_fv_immersed_m3_adjoint.jl") # M3: force/torque state and shape derivatives
        test_file("analytical/incns_fv_immersed_m3_convergence.jl") # M3: closed mass and pin-independent solutions
        test_file("analytical/incns_fv_immersed_channel.jl") # M3: normalized open-channel mass and drag comparison
        test_file("analytical/incns_fv_immersed_shape.jl") # M3: discrete shape derivatives and reported continuous limit
        test_file("analytical/incns_fv_immersed_gpu.jl") # Prepared opt-in CUDA contract
        # Generic profile walls: inclined channel velocity/temperature orders,
        # wall heat; circle equivalence, dual Jacobian and law adjoint with energy
        test_file("analytical/incns_fv_immersed_walls_channel.jl")
        test_file("analytical/incns_fv_immersed_walls_derivatives.jl")
        # Closed convex polygon section (triangle-duct plan 1a/1b): geometry invariants,
        # epsilon cases; hexagon M3 identity, colored Jacobian, rank, pins, small q
        test_file("analytical/incns_fv_immersed_polygon.jl")
        test_file("analytical/incns_fv_immersed_polygon_mixing.jl")
        # Extruded polygon section in the 3D residual (triangle-duct plan 2a/2b):
        # M3 identity, colored Jacobian, rank, pins, small q, 2D guard;
        # triangle Poiseuille orders, flow rate, fixed-force secant
        test_file("analytical/incns_fv3d_immersed_section.jl")
        test_file("analytical/incns_fv3d_immersed_poiseuille.jl")
        # 3b manufactured solution (Giesekus Psi2, N = 50/100/200 per D_h)
        test_file("analytical/incns_fv3d_immersed_mms.jl")
        # CPU/CUDA parity of the section, self-gated on CUDA.functional()
        test_file("analytical/incns_fv3d_immersed_gpu.jl")
        # Wall slip laws: Navier/nonlinear/HB channel, inclined immersed channel,
        # dual Jacobian and slip-parameter adjoint
        test_file("analytical/incns_fv_slip_channel.jl")
        test_file("analytical/incns_fv_slip_immersed.jl")
        test_file("analytical/incns_fv_slip_derivatives.jl")
        test_file("analytical/incns_fv_slip_neural.jl")
        # Optional central momentum convection: default bit-identical, orders,
        # dual Jacobian, adjoint FD, cell-Peclet check; slip + central on GPU (opt-in)
        test_file("analytical/incns_fv_convection_central.jl")
        test_file("analytical/incns_fv_slip_gpu.jl")
        test_file("analytical/incns_fv_slip_neural_gpu.jl")
        # Carreau-Yasuda constriction (benchmarks/fv_constriction_cy): curved
        # profile walls, law and body-force adjoint vs central differences,
        # twin recovery, finer-grid noisy data, several flows (~1.5 min CPU)
        test_file("analytical/fv_constriction_cy_test.jl")
        test_file("fv_die_shape_gradcheck.jl")   # pressure and velocity-profile shape derivatives
        # Shallow-shelf ice flow (SSA) on the same Newton/adjoint machinery:
        # 1D stream exact solution, coloured Jacobian vs dense, Newton, learned-drag
        # adjoint vs FD, and its opt-in GPU/cuDSS contract (self-gated on CUDA)
        test_file("analytical/ssa_stream_1d.jl")
        test_file("analytical/ssa_jacobian.jl")
        test_file("analytical/ssa_newton.jl")
        test_file("analytical/ssa_learned_adjoint.jl")
        test_file("analytical/ssa_gpu.jl")
        test_file("analytical/scalar_transport_heated_channel.jl")
        test_file("analytical/scalar_transport_advection_order.jl")

        # Heavy validations (long CPU runs: Ghia cavities, MG MMS up to 512²) —
        # opt in via KRAKEN_TEST_HEAVY=true.
        if get(ENV, "KRAKEN_TEST_HEAVY", "false") == "true"
            test_file("analytical/incns_cavity_ghia.jl")
            test_file("analytical/incns_cavity_mg_ghia.jl")
            test_file("analytical/poisson_mg_mms.jl")
        else
            @info "Skipping heavy IncNS validations (set KRAKEN_TEST_HEAVY=true to run)"
        end
    end
end

if get(ENV, "KRAKEN_INCNS_ONLY", "false") == "true"
    run_incns_testset()
    exit()
end

# Package metadata (offline, no GPU): weakdep UUIDs vs General registry (#61).
test_file("platform/weakdeps_metadata_test.jl")

@testset "KrakeNN LBM" begin
    test_file("platform/contract_parity_test.jl")
    test_file("platform/state_contract_test.jl")
    test_file("platform/residual_vjp_test.jl")
    if SKIP_AD
        @info "Skipping calibration twin experiments ($AD_SKIP_REASON)"
    else
        test_file("platform/calibration_test.jl")
        test_file("platform/law_closure_test.jl")
        test_file("platform/dense_net_test.jl")
        # ONNX reader (ProtoBuf weakdep ext): guard the LOAD, not the tests.
        let pb_ok = try
                @eval Main using ProtoBuf
                true
            catch
                false
            end
            if pb_ok
                test_file("platform/onnx_law_test.jl")
            else
                @info "Skipping ONNX law tests (ProtoBuf not loadable in this environment)"
            end
        end
        test_file("platform/calibration_nufield_test.jl")
    end
    test_file("test_lbm_basic.jl")
    test_file("test_poiseuille.jl")
    test_file("test_guo_convention_pairs.jl")
    # Issue #67: TRT Guo-field brick injects exactly F per collision.
    test_file("analytical/trt_guo_field_momentum.jl")
    # Issue #118: regularized TRT at 2D Zou-He nodes keeps mass, momentum and Π.
    test_file("analytical/regularized_trt_moments_2d.jl")
    # Issue #118: east extrapolation pressure outlet reaches a round-off steady state.
    test_file("analytical/neq_extrapolation_outlet_2d.jl")
    # Issue #18: west/east pressure channel through the public .krk runner.
    test_file("analytical/H2-004-route.jl")
    test_file("test_poiseuille_3d.jl")
    test_file("test_couette.jl")
    test_file("test_taylor_green.jl")
    test_file("test_thermal.jl")
    test_file("test_natconv_gnf.jl")
    # v0.7: parabolic inlets carry the exact flow rate between half-way walls.
    test_file("analytical/halfway_inlet_flux.jl")
    # v0.7: the hot-wall Nusselt average covers every row.
    test_file("analytical/hot_wall_nusselt_average.jl")
    # v0.7: adiabatic walls reflect the thermal populations specularly.
    test_file("analytical/thermal_adiabatic_walls.jl")
    # Issue #19: conduction .krk fallback honours nu, alpha and thermal faces.
    test_file("analytical/TH-002-route.jl")
    test_file("test_axisymmetric.jl")
    test_file("test_mrt.jl")
    test_file("analytical/ehd_ec_split_parity_2d.jl")
    test_file("analytical/EC-RESTART.jl")
    test_file("analytical/EC-RESTART-CUDA.jl")
    test_file("analytical/ehd_hydrostatic_2d.jl")
    test_file("analytical/ehd_static_moment_2d.jl")
    test_file("analytical/ehd_transient_moment_2d.jl")
    test_file("analytical/ehd_krk_2d.jl")
    test_file("analytical/EC-SIDEWALLS.jl") # Issue #21: selectable ECState flow walls.
    test_file("analytical/ehd_mapping_parity_2d.jl")
    test_file("analytical/ehd_mrt_smoke_2d.jl")
    # ~40 s: two 50k-cycle canaries bracketing the electroconvection onset.
    test_file("analytical/ehd_onset_2d.jl")
    test_file("analytical/ehd_phi_direct_2d.jl")
    # Issue #23: the DDF potential solve stops on the field too. One case stays
    # @test_broken (default settings, slow Poisson mode, issue #63).
    test_file("analytical/ES-002-STOP.jl")
    test_file("analytical/ehd_phi_ddf_solve_2d.jl")
    test_file("analytical/ehd_twin_parity_2d.jl")
    test_file("analytical/ehd_phi_gpu_parity_2d.jl")
    test_file("test_species.jl")
    test_file("test_multiphase.jl")
    test_file("test_vof.jl")
    test_file("test_benchmark.jl")
    test_file("test_cavity.jl")
    test_file("test_cavity_3d.jl")
    test_file("test_thermal_3d_krk.jl")
    test_file("test_cylinder.jl")
    test_file("test_expression.jl")
    test_file("test_kraken_parser.jl")
    test_file("test_krk_symbolic.jl")
    test_file("test_simulation_runner.jl")
    test_file("test_stl.jl")
    test_file("test_geometry_stl_krk.jl")
    test_file("test_geometry_descriptor.jl")
    test_file("test_geometry_units_krk.jl")
    test_file("test_geometry_units_3d_krk.jl")
    test_file("test_geometry_stl_flow_3d_krk.jl")
    test_file("test_krk_examples.jl")
    test_file("test_refinement.jl")
    test_file("test_conservative_tree_2d.jl")
    test_file("test_conservative_tree_topology_2d.jl")
    test_file("test_conservative_tree_streaming_2d.jl")
    test_file("test_curvilinear_mesh.jl")
    test_file("test_slbm.jl")
    test_file("test_slbm_taylor_green.jl")
    test_file("test_slbm_taylor_couette.jl")
    test_file("test_fused_trt_2d.jl")
    test_file("test_li_bb_2d.jl")
    test_file("test_kernel_dsl.jl")
    test_file("test_couette_libb_canary.jl")
    test_file("test_couette_libb_canary_3d.jl")
    test_file("test_cylinder_libb.jl")
    test_file("test_steady_stop_options.jl")
    test_file("test_sphere_libb.jl")
    test_file("test_sphere_stl_drag_krk.jl")
    test_file("test_slbm_libb_3d.jl")
    # Gmsh is an optional mesh-import dependency, not a KrakeNN dep. Guard the LOAD
    # (same pattern as the Enzyme block below) so its absence skips cleanly instead
    # of erroring the whole suite, while real loader failures still surface when it
    # IS installed.
    let gmsh_ok = try
            @eval Main using Gmsh
            true
        catch
            false
        end
        if gmsh_ok
            test_file("test_gmsh_loader.jl")
        else
            @info "Skipping gmsh loader tests (Gmsh not installed in this environment)"
        end
    end
    test_file("test_multiblock_topology.jl")
    test_file("test_multiblock_exchange.jl")
    test_file("test_multiblock_canal.jl")
    test_file("test_stl_libb.jl")
    test_file("test_taylor_couette_libb.jl")
    test_file("test_advection_prescribed.jl")
    test_file("test_krk_multiphase.jl")
    test_file("test_vtk_3d.jl")
    test_file("test_phasefield.jl")
    test_file("test_twophase_rheology.jl")
    test_file("test_postprocess.jl")
    test_file("test_rheology.jl")
    test_file("rheology/gnf_cell_test.jl")   # steady GNF forward (per-cell functions, driver)
    test_file("analytical/gnf_carreau_rest_derivative.jl")
    test_file("rheology/gnf_convert_closure_test.jl") # law constants converted with the closure (Float32 bitwise == built in Float32)
    test_file("ad/gnf_adjoint_test.jl")      # steady GNF adjoint (blocks, JVP/VJP, GMRES; no Enzyme)
    test_file("analytical/lbm_law_test.jl")  # ClassicalLaw/DenseNet in the LBM GNF step + adjoint, vs FV (~25 s)
    test_file("analytical/nn_law_lbm_gpu.jl") # its CUDA parity + cost, self-gated on CUDA.functional()
    test_file("ad/gnf_calibration_test.jl")  # Carreau calibration script: BFGS + 16×8 smoke (no Enzyme)
    test_file("analytical/gnf3d_strain_rate.jl")
    test_file("analytical/gnf3d_channel_order.jl")
    test_file("analytical/gnf3d_parity.jl")
    test_file("ad/gnf3d_adjoint_test.jl")      # steady 3D GNF adjoint (blocks, JVP/VJP, GMRES; no Enzyme)
    test_file("ad/gnf3d_setup_equality_test.jl") # device-built 3D periodic setup == host reference, bitwise (CPU; CUDA if functional)
    test_file("analytical/lbm3d_law_test.jl")  # ClassicalLaw/DenseNet in the 3D GNF step, vs FV
    test_file("analytical/gnf3d_adjoint_gpu.jl") # its CUDA parity, self-gated on CUDA.functional()
    test_file("analytical/gnf3d_lean_step_equality.jl") # 3D GNF step: lean variant / by-value law / register cap vs reference, rtol 1e-12 (F64); workgroup bitwise; CUDA part self-gated
    test_file("analytical/gnf3d_duct_obstacle.jl")
    test_file("test_viscoelastic.jl")
    test_file("test_viscoelastic_krk.jl")
    test_file("test_bsd_open_corner_2d.jl")
    # --- 3D viscoelastic tier (FVFD/FD transport + log-conformation, four
    #     constitutive models, RheoTool cross-validation). This capability
    #     lives only on this line; keep it registered here. ---
    # Operator- and model-level 3D tests: cheap, and they are what catches a
    # broken kernel. These always run.
    test_file("test_fvfd_operators_3d.jl")
    test_file("test_fvfd_boundary_stencils_3d.jl")
    test_file("test_fvfd_logconf_3d.jl")
    test_file("test_fvfd_fenep_3d.jl")
    test_file("test_fvfd_giesekus_3d.jl")
    test_file("test_fvfd_ptt_3d.jl")
    test_file("test_fvfd_velocity_gradient_3d.jl")
    # Known defects of the extensional driver (@test_broken), on a 12x12x4 box
    # for 2 to 20 steps, so they run on the pull-request path and a fix shows
    # its Unexpected Pass there:
    # issue #68 (post-collision velocity read-back) and
    # issue #69 (Zou-He faces skip k = 1 and k = Nz).
    test_file("analytical/ve3d_ext_velocity_readback.jl")
    test_file("analytical/ve3d_ext_zouhe_zplanes.jl")
    # Full 3D flow validations: these must reach a developed state for the
    # analytical comparison to mean anything, so they cannot be shrunk without
    # loosening their gates. Measured 2026-09-16, they are 52% of the non-AD
    # suite. KRAKEN_SKIP_VE3D=true moves them off the pull-request path; they
    # still run on pushes to integration branches and nightly.
    if SKIP_VE3D
        @info "Skipping 3D viscoelastic flow validations (KRAKEN_SKIP_VE3D=true)"
    else
        test_file("test_viscoelastic_sphere_3d.jl")
        test_file("test_viscoelastic_couette_3d.jl")
        test_file("test_viscoelastic_poiseuille_3d.jl")
        test_file("test_viscoelastic_fvfd_poiseuille_3d.jl")
        test_file("test_fvfd_fenep_coupled_3d.jl")
        test_file("test_fvfd_giesekus_coupled_3d.jl")
        test_file("test_fvfd_ptt_coupled_3d.jl")
        test_file("test_fvfd_poiseuille_payoff_3d.jl")
        test_file("test_fvfd_extensional_3d.jl")
        test_file("test_fvfd_fenep_extensional_3d.jl")
    end
    test_file("test_viscoelastic_extensional_krk.jl")
    # AD steady-sensitivity tests need the Enzyme extension (weakdep). Run only when Enzyme
    # is loadable in this environment; skip cleanly otherwise (guard the LOAD, not the tests,
    # so real AD test failures still surface when Enzyme IS present).
    if SKIP_AD
        @info "Skipping AD steady-sensitivity tests ($AD_SKIP_REASON)"
    else
        let enzyme_ok = try
                @eval Main using Enzyme
                true
            catch
                false
            end
            if enzyme_ok
                test_file("ad/test_ad_sensitivity.jl")
                test_file("ad/test_ad_ve_sensitivity.jl")
                test_file("ad/test_ad_ve_fd_check.jl")
                test_file("ad/test_ad_outlet_fd_check.jl")   # #118: AD mirror of the extrapolation outlet
                test_file("ad/gnf_adjoint_enzyme_test.jl")   # T4: GNF VJP vs Enzyme
            else
                @info "Skipping AD steady-sensitivity tests (Enzyme extension not loadable in this environment)"
            end
        end
    end

    # Left-out modules: test files that exist but were never wired into the
    # default run (conservative-tree AMR, multiblock extensions, SLBM + LI-BB,
    # Gmsh drag, AMR-D publication checks). They are run only on request:
    #   KRAKEN_TEST_EXPERIMENTAL=1 julia --project test/runtests.jl
    # Their status is not guaranteed green; see the tracking issue before
    # promoting one into the default list above.
    if get(ENV, "KRAKEN_TEST_EXPERIMENTAL", "0") == "1"
        test_file("experimental_tests.jl")
    else
        @info "Skipping experimental test modules (set KRAKEN_TEST_EXPERIMENTAL=1 to run)"
    end

    @testset "KrakeNN.Units" begin
        test_file("test_units.jl")
        test_file("test_units_stability.jl")
        test_file("test_units_steady_state.jl")
        test_file("test_units_audit.jl")
        test_file("test_units_krk.jl")
        test_file("test_units_thermal.jl")
        test_file("test_units_ehd.jl")
    end
end

run_incns_testset()

if SHARD !== nothing
    @info "Shard $(SHARD[1])/$(SHARD[2]) ran $(length(SHARD_FILES_RUN)) test files" files = SHARD_FILES_RUN
end
