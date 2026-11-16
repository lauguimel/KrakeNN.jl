include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using KrakeNN, CUDA
include(joinpath(repo(), "benchmarks", "ehd", "tc_sweep.jl"))

function produce()
    CUDA.functional() || error("X7 requires CUDA")
    Nx, Ny = _parse_grid(get(ENV, "EVIDENCE_X7_GRID", "197x321"))
    controls = _parse_T_list(get(ENV, "EVIDENCE_X7_T", "150,160,163.5,165,170,190"))
    cycles = parse(Int, get(ENV, "EVIDENCE_X7_CYCLES", "50000"))
    window = _parse_growth_window(get(ENV, "EVIDENCE_X7_GROWTH_WINDOW", "0.4"))
    ctx = start_run("X7"; backend="CUDA", precision="Float64",
        stopping="fixed max_cycles=$cycles; history_interval=100; late-window fraction=$window; phi_tol=1e-4; phi_max_iter=10000; phi_substeps=1")
    rows = Any[]
    for T in controls
        elapsed = @elapsed result = run_electroconvection_2d(; Nx, Ny, T,
            max_cycles=cycles, ns_scheme=:mrt, charge_scheme=:regularized,
            phi_scheme=:lbm, phi_substeps=1, phi_tol=1e-4, phi_max_iter=10000,
            history_interval=100, force_projection=:none, backend=CUDABackend(), FT=Float64)
        growth = _late_window_log_slope(result.cycle_history, result.umax_history; growth_window=window)
        cumulative = _cumulative_log_slope_series(result.cycle_history, result.umax_history)
        for k in eachindex(result.cycle_history)
            push!(rows, (T, Nx, Ny, result.cycle_history[k], result.umax_history[k],
                cumulative[k], growth, result.steps, result.loop_ms_per_step, elapsed, "mrt", "regularized", "lbm"))
        end
    end
    finish_run(ctx, ["T","Nx","Ny","step","max_abs_u","cumulative_log_slope",
        "growth_rate_late","steps","ms_per_step","wall_s","ns_scheme","charge_scheme","phi_scheme"], rows)
end
produce()
