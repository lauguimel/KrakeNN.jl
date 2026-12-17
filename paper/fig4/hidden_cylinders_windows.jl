#!/usr/bin/env julia
# Fig. 4, derived from docs/showcase/hidden_obstacles/hidden_obstacles.jl.
# PBS modes: smoke (n=12), stage0 and fits (n=32). A CPU smoke can restrict
# the gradient gate and Jacobian columns with FIG4_CHECK_PARAMS=1,2.
const HO_BACKEND = get(ENV, "HO_BACKEND", "cuda")
HO_BACKEND in ("cuda", "cpu") || error("HO_BACKEND must be cuda or cpu")
if HO_BACKEND == "cuda"
    using CUDA, CUDSS
    CUDA.functional() || error("CUDA not functional")
end
using KrakeNN, LinearAlgebra, Printf, Random, SHA, TOML
include(joinpath(@__DIR__, "bfgs.jl"))

const HO_LX = 10
const HO_LY = 4
const HO_UMEAN = 1.0
const HO_RE = 20
const HO_THETA_TRUE = [2.0, 2.6, 0.25, 4.4, 1.5, 0.65, 6.7, 2.5, 0.40]
const HO_THETA_START = [1.65, 2.25, 0.45, 4.85, 1.85, 0.45, 7.05, 2.1, 0.45]
const HO_NAMES = ("cx1", "cy1", "R1", "cx2", "cy2", "R2", "cx3", "cy3", "R3")
const HO_WINDOWS = ((0.0, 1.0), (3.0, 3.5), (5.5, 6.0), (8.0, 10.0))
const HO_SECTIONS = ((1.0, 3.0), (3.5, 5.5), (6.0, 8.0))
const HO_BIN = 1 / 8
const HO_NOISE = 0.02
const HO_REACH = 1.05
const HO_FD_STEP = 1e-5
const HO_GATE_ATOL = 1e-7
const HO_GATE_RTOL = 0.01

ho_int(name, default) = parse(Int, get(ENV, name, string(default)))
ho_elapsed(t) = (time_ns() - t) / 1e9
function ho_toml(path, data)
    table = Dict{String,Any}(string(k) => v for (k, v) in data)
    open(io -> TOML.print(io, table; sorted = true), path, "w")
end
ho_wbin(path, data) = open(io -> write(io, data), path, "w")

function ho_backend()
    HO_BACKEND == "cpu" &&
        return (; name = string(Sys.CPU_NAME), to = Array, linsolve = CPUBackendTag(), sync = () -> nothing)
    CUDA.allowscalar(false)
    return (; name = CUDA.name(CUDA.device()), to = CUDA.CuArray,
            linsolve = CUDABackendTag(), sync = () -> CUDA.synchronize())
end

function ho_case(n, backend)
    h = 1 / n
    return (; n, h, Nx = HO_LX * n, Ny = HO_LY * n, nu = HO_UMEAN / HO_RE,
            backend, atol = 1e-10 * h^2)
end

function ho_valid(c, θ)
    all(isfinite, θ) || return false
    gap = max(4c.h, 0.2)
    for k in 1:3
        x, y, r = θ[3k - 2], θ[3k - 1], θ[3k]
        lo, hi = HO_SECTIONS[k]
        max(2.5c.h, 0.2) <= r <= 0.9 || return false
        lo + 2c.h <= x - r && x + r <= hi - 2c.h || return false
        y - r >= gap && HO_LY - y - r >= gap || return false
        x - r >= 0.8 && HO_LX - x - r >= 2.0 || return false
    end
    for k in 1:3, l in (k + 1):3
        d = hypot(θ[3k - 2] - θ[3l - 2], θ[3k - 1] - θ[3l - 1]) - θ[3k] - θ[3l]
        d >= gap || return false
    end
    return true
end

function ho_problem(c, θ)
    circles = ntuple(k -> (θ[3k - 2], θ[3k - 1], θ[3k]), 3)
    ib = fv_immersed_boundary(c.Nx, c.Ny; h = c.h, circles, closure = :quadratic, mass = :M3,
                              pressure = :linear)
    Ly = c.Ny * c.h
    inlet(y) = 6HO_UMEAN * (y / Ly) * (1 - y / Ly)
    return fv_steady_problem(c.Nx, c.Ny; h = c.h, nu = c.nu, conv = true, immersed = ib,
                             wall_flux = 0.0, bc = (W = :inlet, E = :outlet, S = :wall, N = :wall),
                             boundary_velocity = (s, x, y) -> s === :W ? (inlet(y), 0.0) : (0.0, 0.0))
end

function ho_try_problem(c, θ)
    ho_valid(c, θ) || return nothing
    try
        return ho_problem(c, θ)
    catch e
        e isa ArgumentError && startswith(e.msg, "immersed geometry:") || rethrow()
        return nothing
    end
end

function ho_starts(c, seed)
    rng = Xoshiro(seed)
    ho_try_problem(c, HO_THETA_START) !== nothing || error("start 0 is inadmissible on grid n=$(c.n)")
    starts = [copy(HO_THETA_START)]
    while length(starts) < 21
        θ = zeros(9)
        for k in 1:3
            r = 0.2 + 0.7rand(rng)
            lo, hi = HO_SECTIONS[k]
            xmin, xmax = lo + 2c.h + r, hi - 2c.h - r
            ymin, ymax = 0.2 + r, HO_LY - 0.2 - r
            θ[3k - 2:3k] .= (xmin + (xmax - xmin) * rand(rng),
                              ymin + (ymax - ymin) * rand(rng), r)
        end
        ho_try_problem(c, θ) === nothing || push!(starts, θ)
    end
    return starts
end

# One row per (window, component), u then v. Integrate the piecewise constant
# cell values over each window, including fractional overlaps on the smoke grid.
# Use integer coordinates in units of 1/(8n) for the intersections.
struct HOWindows
    index::Matrix{Int}
    weight::Matrix{Float64}
    cells::Vector{CartesianIndex{2}}
    centers::Vector{Vector{Float64}}
end

function ho_windows(c, p)
    n = c.n
    centers = Vector{Float64}[]
    entries = Vector{Int}[]
    weights = Vector{Float64}[]
    cells = CartesianIndex{2}[]
    for jy in 0:(8HO_LY - 1), (left, right) in HO_WINDOWS, ix in round(Int, 8left):(round(Int, 8right) - 1)
        x0, x1, y0, y1 = ix * n, (ix + 1) * n, jy * n, (jy + 1) * n
        push!(centers, [(ix + 0.5) * HO_BIN, (jy + 0.5) * HO_BIN])
        for comp in 1:2
            idx, w = Int[], Float64[]
            for j in (fld(y0, 8) + 1):cld(y1, 8), i in (fld(x0, 8) + 1):cld(x1, 8)
                dx = min(x1, 8i) - max(x0, 8(i - 1))
                dy = min(y1, 8j) - max(y0, 8(j - 1))
                push!(idx, fv_index(p.grid, i, j, comp))
                push!(w, dx * dy / n^2)
                comp == 1 && push!(cells, CartesianIndex(i, j))
            end
            push!(entries, idx)
            push!(weights, w)
        end
    end
    rowsize = maximum(length, entries)
    idx = ones(Int, rowsize, length(entries))
    w = zeros(rowsize, length(entries))
    for k in eachindex(entries)
        idx[1:length(entries[k]), k] .= entries[k]
        w[1:length(weights[k]), k] .= weights[k]
    end
    H = HOWindows(idx, w, unique(cells), centers)
    ho_check_fluid(H, p)
    return H
end

function ho_check_fluid(H, p)
    all(cell -> p.tag[cell] != FV_CELL_SOLID, H.cells) || error("an observation includes a solid cell")
end

function ho_observe(H, U)
    u = Array(U)
    y = zeros(size(H.index, 2))
    for k in eachindex(y), i in axes(H.index, 1)
        y[k] += H.weight[i, k] * u[H.index[i, k]]
    end
    return y
end

function ho_transpose(H, r, n)
    g = zeros(n)
    for k in eachindex(r), i in axes(H.index, 1)
        g[H.index[i, k]] += H.weight[i, k] * r[k]
    end
    return g
end

function ho_check_transpose(H, n)
    rng = Xoshiro(0)
    u, r = randn(rng, n), randn(rng, size(H.index, 2))
    left, right = dot(ho_observe(H, u), r), dot(u, ho_transpose(H, r, n))
    isapprox(left, right; atol = 1e-11, rtol = 1e-12) || error("window transpose identity failed")
    return abs(left - right)
end

struct HOMisfit
    H::HOWindows
    data::Vector{Float64}
    norm2::Float64
end
ho_loss(m, y) = sum(abs2, y .- m.data) / (2m.norm2)

Base.@kwdef mutable struct HOFit
    case::Any
    p::Any = nothing
    s::Any = nothing
    map::Any = nothing
    ws::Any = nothing
    U::Any = nothing
    Uacc::Vector{Float64} = Float64[]
    accepted_solver::Int = 0
    m::Union{Nothing,HOMisfit} = nothing
    y::Vector{Float64} = Float64[]
    xlast::Vector{Float64} = Float64[]
    Jlast::Float64 = Inf
    layout::Symbol = :invalid
    n_eval::Int = 0
    n_invalid::Int = 0
    n_fail::Int = 0
    n_solver::Int = 0
    n_reuse::Int = 0
    t_setup::Float64 = 0.0
end

function ho_set_geometry!(F, θ)
    c = F.case
    p = ho_try_problem(c, θ)
    p === nothing && return :invalid, nothing
    if F.s !== nothing
        reused = try
            fv_set_params!(F.s, F.map, θ)
            true
        catch e
            e isa Union{ArgumentError,DimensionMismatch} || rethrow()
            false
        end
        if reused
            F.n_reuse += 1
            return :reused, p
        end
    end
    F.t_setup += @elapsed begin
        to = c.backend.to
        F.s = fv_newton_solver(p; to, linsolve = c.backend.linsolve)
        F.map = FVShapeMap(θx -> fv_adapt(to, ho_problem(c, θx)), p, 9)
        F.ws = nothing
    end
    F.n_solver += 1
    return :new, p
end

function ho_map_state(Uprev, p)
    U = zeros(fv_nunknowns(p))
    isempty(Uprev) && return U
    nc = fv_nunknowns(p.grid)
    U[1:nc] .= @view Uprev[1:nc]
    for cell in findall(tag -> tag == FV_CELL_SOLID, p.tag), comp in 1:3
        U[fv_index(p.grid, Tuple(cell)..., comp)] = 0
    end
    return U
end

ho_accepted(st, atol) = st.converged || (st.stagnated && !isempty(st.inf) && last(st.inf) <= 100atol)

# Preserve the showcase's Newton fallback sequence.
function ho_newton!(s, U, atol, sync)
    U0 = copy(U)
    for a in (:warm, :warm_ptc, :rest_ptc, :rest_ptc_small)
        a in (:warm, :warm_ptc) ? copyto!(U, U0) : fill!(U, 0)
        kw = a === :warm ? (; maxit = 30) :
             a === :rest_ptc_small ? (; maxit = 400, dtau0 = 0.01, dtau_max = 1e4) :
                                     (; maxit = 250, dtau0 = 0.1, dtau_max = 1e4)
        st = fv_newton!(s, U; atol, rtol = 1e-14, kw...)
        sync()
        ho_accepted(st, atol) && return true
        @printf("Newton %s failed after %d iterations (residual %.2e)\n", a, st.iterations,
                isempty(st.inf) ? NaN : last(st.inf))
    end
    return false
end

function ho_fval!(F, θ)
    F.n_eval += 1
    F.xlast, F.Jlast = copy(θ), Inf
    F.layout, p = ho_set_geometry!(F, θ)
    if F.layout === :invalid
        F.n_invalid += 1
        return Inf
    end
    F.m === nothing || ho_check_fluid(F.m.H, p)
    U0 = F.n_solver == F.accepted_solver ? copy(F.Uacc) : ho_map_state(F.Uacc, p)
    F.U = F.case.backend.to(U0)
    if !ho_newton!(F.s, F.U, F.case.atol, F.case.backend.sync)
        F.n_fail += 1
        return Inf
    end
    F.p = p
    if F.m === nothing
        F.Jlast = 0.0
    else
        F.y = ho_observe(F.m.H, F.U)
        F.Jlast = ho_loss(F.m, F.y)
    end
    return F.Jlast
end

function ho_grad!(F, θ)
    F.xlast == θ && isfinite(F.Jlast) || error("gradient requested away from the converged state")
    F.ws === nothing && (F.ws = fv_adjoint_workspace(F.s, F.map; chunk = 3))
    r = (F.y .- F.m.data) ./ F.m.norm2
    gU = ho_transpose(F.m.H, r, length(F.U))
    cot, st = fv_steady_adjoint(F.s, F.U, gU; params = F.map, θ, ws = F.ws)
    F.case.backend.sync()
    return Vector{Float64}(Array(cot)), st.transpose_relres
end

# A frozen-layout difference must pass fv_set_params! before Newton runs.
function ho_fd_observe!(F, θ)
    ho_valid(F.case, θ) || return nothing
    try
        fv_set_params!(F.s, F.map, θ)
    catch e
        e isa Union{ArgumentError,DimensionMismatch} || rethrow()
        return nothing
    end
    V = copy(F.U)
    st = fv_newton!(F.s, V; atol = F.case.atol, rtol = 1e-14, maxit = 20)
    F.case.backend.sync()
    return ho_accepted(st, F.case.atol) ? ho_observe(F.m.H, V) : nothing
end

function ho_shift(θ, k, d)
    trial = copy(θ)
    trial[k] += d
    return trial
end

function ho_generate_data(c, out, noise_seed, start_seed)
    fine = ho_case(2c.n, c.backend)
    F = HOFit(; case = fine)
    isfinite(ho_fval!(F, HO_THETA_TRUE)) || error("fine-grid truth solve failed")
    HF = ho_windows(fine, F.p)
    d_fine = ho_observe(HF, F.U)
    fine_dot_error = ho_check_transpose(HF, length(F.U))
    F = nothing
    GC.gc()

    p = ho_problem(c, HO_THETA_TRUE)
    H = ho_windows(c, p)
    H.centers == HF.centers || error("fine and coarse observation windows differ")
    coarse_dot_error = ho_check_transpose(H, fv_nunknowns(p))
    sigma = HO_NOISE * maximum(abs, d_fine)
    sigma > 0 || error("noise scale is zero")
    noise = sigma .* randn(Xoshiro(noise_seed), length(d_fine))
    d = d_fine .+ noise
    m = HOMisfit(H, d, sum(abs2, d))
    base = HOFit(; case = c, m)
    J_ref = ho_fval!(base, HO_THETA_TRUE)
    isfinite(J_ref) || error("coarse-grid truth solve failed")

    data = (; n = c.n, fine_n = fine.n, h = c.h, Re = HO_RE, noise_seed, start_seed,
             sigma, names = collect(HO_NAMES), theta_true = HO_THETA_TRUE, starts = ho_starts(c, start_seed),
             bin_size = HO_BIN, window_centers = H.centers, observation_order = ["u", "v"],
             fine = d_fine, noisy = d, coarse_truth = base.y, J_ref, noise_floor = ho_loss(m, d_fine),
             fine_transpose_dot_error = fine_dot_error, coarse_transpose_dot_error = coarse_dot_error)
    ho_toml(joinpath(out, "data.toml"), pairs(data))
    return data, base
end

function ho_read_data(c, out, noise_seed, start_seed)
    data = TOML.parsefile(joinpath(out, "stage0", "data.toml"))
    data["n"] == c.n && data["noise_seed"] == noise_seed && data["start_seed"] == start_seed ||
        error("grid or seeds differ from Stage 0")
    H = ho_windows(c, ho_problem(c, HO_THETA_TRUE))
    d = Float64.(data["noisy"])
    H.centers == data["window_centers"] && size(H.index, 2) == length(d) ||
        error("Stage 0 observations do not match the current windows")
    return HOMisfit(H, d, sum(abs2, d)), data["starts"], data["J_ref"]
end

# Use an independent probe solver. Restore the base layout after a rebuild so
# each event classifies the trial against the base, even after the opposite sign.
function ho_gradient_gate(base, θ, label, params, data, out)
    g, transpose_relres = ho_grad!(base, θ)
    c = base.case
    steps = (HO_FD_STEP, 1e-4, 1e-3, 1e-2, c.h / 2, c.h)
    probe = HOFit(; case = c, m = base.m, Uacc = Array(base.U))
    layout, _ = ho_set_geometry!(probe, θ)
    layout === :invalid && error("could not initialize gradient probe at $label")
    probe.accepted_solver = probe.n_solver
    rows = Dict{String,Any}[]
    checks = Dict{String,Any}[]
    column = 0
    open(joinpath(out, "gate_$(label)_windows.bin"), "w") do io
        function evaluate(trial)
            J = ho_fval!(probe, trial)
            status = string(probe.layout)
            idx = 0
            values = probe.y
            if isfinite(J)
                column += 1
                idx = column
                write(io, values)
            end
            if probe.layout === :new
                layout, _ = ho_set_geometry!(probe, θ)
                layout === :invalid && error("could not restore the gradient probe at $label")
                probe.accepted_solver = probe.n_solver
            end
            return (; J, status, idx, values)
        end

        for k in params
            first_pair = length(rows) + 1
            for d in steps
                plus = evaluate(ho_shift(θ, k, d))
                minus = evaluate(ho_shift(θ, k, -d))
                valid = isfinite(plus.J) && isfinite(minus.J)
                changes = plus.status == "new" || minus.status == "new"
                frozen = valid && plus.status == minus.status == "reused"
                slope = frozen ? (plus.J - minus.J) / (2d) : NaN
                delta_J = valid && changes ? abs(plus.J - minus.J) : NaN
                delta_windows = valid && changes ? norm(plus.values - minus.values) : NaN
                window_J = delta_windows^2 / (2base.m.norm2)
                push!(rows, Dict("parameter" => HO_NAMES[k], "step" => d,
                                 "plus_layout" => plus.status, "minus_layout" => minus.status,
                                 "plus_J" => plus.J, "minus_J" => minus.J,
                                 "plus_column" => plus.idx, "minus_column" => minus.idx,
                                 "layout_changed" => changes, "frozen_pair" => frozen,
                                 "adjoint" => g[k], "central_slope" => slope,
                                 "abs_gradient_error" => abs(slope - g[k]),
                                 "jump_J" => delta_J, "jump_window_l2" => delta_windows,
                                 "jump_window_J" => window_J,
                                 "jump_J_over_ref" => delta_J / data.J_ref,
                                 "jump_J_over_floor" => delta_J / data.noise_floor,
                                 "jump_window_J_over_ref" => window_J / data.J_ref,
                                 "jump_window_J_over_floor" => window_J / data.noise_floor))
            end
            pairs_k = @view rows[first_pair:end]
            smallest = findfirst(row -> row["frozen_pair"] && row["step"] <= 1e-3, pairs_k)
            test = smallest === nothing ? nothing : pairs_k[smallest]
            ok = test !== nothing && isfinite(g[k]) &&
                 isapprox(test["central_slope"], g[k]; atol = HO_GATE_ATOL, rtol = HO_GATE_RTOL)
            jumps = [row for row in pairs_k if isfinite(row["jump_J"])]
            push!(checks, Dict("parameter" => HO_NAMES[k], "pass" => ok,
                               "test_step" => test === nothing ? NaN : test["step"],
                               "test_error" => test === nothing ? NaN : test["abs_gradient_error"],
                               "frozen_pairs" => count(row -> row["frozen_pair"], pairs_k),
                               "layout_changing_pairs" => count(row -> row["layout_changed"], pairs_k),
                               "unmeasurable_pairs" => count(row -> !isfinite(row["plus_J"]) ||
                                                                  !isfinite(row["minus_J"]), pairs_k),
                               "max_jump_J" => maximum((row["jump_J"] for row in jumps); init = 0.0),
                               "max_jump_window_J" => maximum((row["jump_window_J"] for row in jumps); init = 0.0)))
        end
    end
    ho_toml(joinpath(out, "gate_$label.toml"),
            Dict("theta" => θ, "J" => base.Jlast, "rows_per_binary_column" => length(base.y),
                 "transpose_relres" => transpose_relres, "checks" => checks, "pairs" => rows))
    return checks, transpose_relres
end

function ho_local_diagnostics(base, data, params, out)
    θ = HO_THETA_TRUE
    G = zeros(length(base.y), length(params))
    try
        for (i, k) in enumerate(params)
            yp = ho_fd_observe!(base, ho_shift(θ, k, HO_FD_STEP))
            ym = ho_fd_observe!(base, ho_shift(θ, k, -HO_FD_STEP))
            if yp === nothing || ym === nothing
                return "no converged frozen central pair for $(HO_NAMES[k]) at step $HO_FD_STEP", nothing
            end
            G[:, i] .= (yp .- ym) ./ (2HO_FD_STEP * data.sigma)
        end
    finally
        fv_set_params!(base.s, base.map, θ)
    end
    S = svd(G)
    rank = count(s -> s > max(size(G)...) * eps(Float64) * first(S.S), S.S)
    # SVD of G = H'(theta)/sigma. The whitened grid difference uses the same
    # sigma. Retain the resolved subspace if the linear system loses rank.
    V = S.V[:, 1:rank]
    inv_s = 1 ./ S.S[1:rank]
    delta = (data.fine - data.coarse_truth) / data.sigma
    bias = V * (inv_s .* (S.U[:, 1:rank]' * delta))
    sd = sqrt.(vec(sum(abs2, V .* inv_s'; dims = 2)))
    for i in eachindex(sd)
        sum(abs2, @view S.V[i, (rank + 1):end]) > 16eps(Float64) && (sd[i] = Inf)
    end
    weak = max(1, length(params) - 1):length(params)
    result = (; parameters = collect(HO_NAMES)[params], units = "length; unscaled",
              whitened_by = data.sigma, finite_difference_step = HO_FD_STEP, rank,
              singular_values = S.S, weakest_right_vectors = [S.V[:, k] for k in weak],
              weakest_bias_components = (S.V' * bias)[weak],
              local_noise_only_sd = sd, local_linear_grid_bias = bias)
    ho_toml(joinpath(out, "local.toml"), pairs(result))
    ho_wbin(joinpath(out, "jacobian.bin"), G)
    return nothing, result
end

function ho_fields(path, p, U)
    u, v, _ = fv_fields(p, U)
    solid = Float64.(p.tag .== FV_CELL_SOLID)
    ho_wbin(path, vcat(vec(u), vec(v), vec(solid)))
end

function ho_cyl_errors(x)
    pos = [hypot(x[3k - 2] - HO_THETA_TRUE[3k - 2], x[3k - 1] - HO_THETA_TRUE[3k - 1]) for k in 1:3]
    rad = [abs(x[3k] - HO_THETA_TRUE[3k]) for k in 1:3]
    return pos, rad
end

function ho_with_record(work, out, record)
    t = time_ns()
    record["status"] = "running"
    ho_toml(joinpath(out, "run_record.toml"), record)
    try
        value = work()
        record["status"] = "complete"
        return value
    catch e
        record["status"] = "error"
        record["error"] = sprint(showerror, e)
        rethrow()
    finally
        record["wall_seconds"] = ho_elapsed(t)
        ho_toml(joinpath(out, "run_record.toml"), record)
    end
end

function ho_fit(c, m, starts, arm, start, niter, J_ref, out, record)
    parent = mkpath(joinpath(out, "arm_$arm"))
    dest = joinpath(parent, @sprintf("start_%02d", start))
    mkdir(dest)
    return ho_with_record(dest, merge(record, Dict("arm" => arm, "start" => start))) do
        ho_fit_run(c, m, starts[start + 1], arm, start, niter, J_ref, dest)
    end
end

function ho_fit_run(c, m, θ0, arm, start, niter, J_ref, out)
    F = HOFit(; case = c, m)
    t = time_ns()
    # Smoke exercises the restart with a one-iteration first stage.
    n1 = arm == "A" ? 0 : (niter <= 3 ? 1 : 15)
    stage, off = 1, 0
    stages = NamedTuple[]
    θf = copy(θ0)
    Jf = Inf
    stop = :initial_solve_failed
    accepted_p = nothing
    names = join(HO_NAMES, ',')
    open(joinpath(out, "evaluations.csv"), "w") do ev
        open(joinpath(out, "iterations.csv"), "w") do hist
            println(ev, "evaluation,stage,layout,status,J,", names)
            println(hist, "iteration,stage,J,grad_inf,step_inf,alpha,backtracks,seconds,", names)

            function fval(x)
                F.xlast == x && isfinite(F.Jlast) && return F.Jlast
                J = ho_fval!(F, x)
                status = isfinite(J) ? "ok" : (F.layout === :invalid ? "invalid_geometry" : "solve_failed")
                println(ev, join((F.n_eval, stage, F.layout, status, J, x...), ','))
                flush(ev)
                return J
            end

            function callback(rec)
                F.Uacc = Array(F.U)
                F.accepted_solver = F.n_solver
                accepted_p = F.p
                stage == 2 && rec.iter == 0 && return
                println(hist, join((rec.iter + off, stage, rec.f, rec.gnorm, rec.step, rec.alpha,
                                    rec.backtracks, ho_elapsed(t), rec.x...), ','))
                flush(hist)
            end

            J0 = fval(θ0)
            if !isfinite(J0)
                println(hist, join((0, stage, J0, NaN, 0.0, NaN, 0, ho_elapsed(t), θ0...), ','))
                return
            end
            ho_fields(joinpath(out, "start_fields.bin"), F.p, Array(F.U))
            caps = repeat([0.2, 0.2, 0.05], 3)
            kw = (; ftarget = -Inf, gtol_rel = 0.0, xtol = 1e-7, ftol = 1e-9)
            θs = copy(θ0)
            if n1 > 0
                ip = arm == "B" ? [1, 2, 4, 5, 7, 8] : collect(1:9)
                function full(z)
                    x = copy(θ0)
                    x[ip] .= z
                    return x
                end
                r1 = gc_bfgs(z -> fval(full(z)), z -> first(ho_grad!(F, full(z)))[ip], θ0[ip];
                             maxiter = n1, max_step = caps[ip], kw...,
                             callback = rec -> callback((; rec..., x = full(rec.x))))
                push!(stages, (; stop = string(r1.stop), iterations = r1.iterations, J = r1.f))
                θs = full(r1.x)
                off, stage = r1.iterations, 2
            end
            res = gc_bfgs(fval, x -> first(ho_grad!(F, x)), θs; maxiter = niter - off,
                          max_step = caps, callback, kw...)
            push!(stages, (; stop = string(res.stop), iterations = res.iterations, J = res.f))
            θf, Jf, stop = res.x, res.f, res.stop
        end
    end
    fit_seconds = ho_elapsed(t)
    iterations = sum(s -> s.iterations, stages; init = 0)
    accepted_p === nothing || ho_fields(joinpath(out, "final_fields.bin"), accepted_p, F.Uacc)
    start_pos, start_rad = ho_cyl_errors(θ0)
    pos, rad = ho_cyl_errors(θf)
    result = (; arm, start, theta_start = θ0, theta_final = θf, theta_true = HO_THETA_TRUE,
              names = collect(HO_NAMES), start_centre_error = start_pos, start_radius_error = start_rad,
              centre_error = pos, radius_error = rad, J = Jf, J_ref, J_over_J_ref = Jf / J_ref,
              reached_reference = Jf <= HO_REACH * J_ref, stop = string(stop), iterations,
              stages = [Dict(pairs(s)) for s in stages], stage1_end = arm == "A" ? -1 : off,
              solvers_built = F.n_solver, layout_rebuilds = max(0, F.n_solver - 1), reused = F.n_reuse,
              evaluations = F.n_eval, invalid_geometries = F.n_invalid, failed_solves = F.n_fail,
              failed_line_searches = count(s -> s.stop == "linesearch", stages),
              fit_seconds, seconds_per_iteration = iterations == 0 ? NaN : fit_seconds / iterations,
              solver_setup_seconds = F.t_setup, c.Nx, c.Ny, c.h,
              field_order = ["u", "v", "solid"], field_format = "native Float64, Julia column-major")
    ho_toml(joinpath(out, "summary.toml"), pairs(result))
    @printf("Fit %s/%02d  %s  %d iterations  %.3g s/iter  J=%.6g  J/J_ref=%.4g\n",
            arm, start, stop, iterations, result.seconds_per_iteration, Jf, result.J_over_J_ref)
    return result
end

ho_numbers(x) = join((@sprintf("%.3g", v) for v in x), " ")

function ho_gate_text(io, truth, legacy, data)
    @printf(io, "Transpose relative residual (truth/start 0): %.2e / %.2e\n", truth[2], legacy[2])
    println(io, "Each point: status, slope error, same/changed/unmeasurable pairs,",
            " max |J+ - J-| / ref and floor")
    println(io, "     Truth                                 Start 0")
    for (a, b) in zip(truth[1], legacy[1])
        @printf(io, "%4s ", a["parameter"])
        for row in (a, b)
            jump = row["max_jump_J"]
            @printf(io, "%4s %8.1e %d/%d/%d %7.2g/%-7.2g   ",
                    row["pass"] ? "pass" : "FAIL", row["test_error"],
                    row["frozen_pairs"], row["layout_changing_pairs"], row["unmeasurable_pairs"],
                    jump / data.J_ref, jump / data.noise_floor)
        end
        println(io)
    end
end

function ho_evidence(c, out, step, noise_seed, start_seed, params, record)
    folder = mkdir(joinpath(out, step))
    return ho_with_record(folder, record) do
        data, base = ho_generate_data(c, folder, noise_seed, start_seed)
        truth = ho_gradient_gate(base, HO_THETA_TRUE, "truth", params, data, folder)
        start = HOFit(; case = c, m = base.m)
        isfinite(ho_fval!(start, HO_THETA_START)) || error("start-0 solve failed before the gate")
        legacy = ho_gradient_gate(start, HO_THETA_START, "start0", params, data, folder)
        start = nothing
        GC.gc()
        local_error, diagnostics = ho_local_diagnostics(base, data, params, folder)
        m = base.m
        base = nothing
        GC.gc()
        gate_pass = all(row -> row["pass"], truth[1]) && all(row -> row["pass"], legacy[1])
        summary = joinpath(folder, "summary.txt")
        open(summary, "w") do io
            @printf(io, "Fig. 4 %s n=%d/%d | J_ref=%.8g noise_floor=%.8g sigma=%.6g\n",
                    step, data.n, data.fine_n, data.J_ref, data.noise_floor, data.sigma)
            @printf(io, "Gate %s | smallest frozen pair at step <= 1e-3, atol %.0e or rtol %.0e\n",
                    gate_pass ? "PASS" : "FAIL", HO_GATE_ATOL, HO_GATE_RTOL)
            ho_gate_text(io, truth, legacy, data)
            if local_error === nothing
                println(io, "G whitened by sigma; parameters in length units: ", join(diagnostics.parameters, " "))
                println(io, "Singular values: ", ho_numbers(diagnostics.singular_values))
                for (v, b) in zip(diagnostics.weakest_right_vectors, diagnostics.weakest_bias_components)
                    println(io, "Weak direction: ", ho_numbers(v), " | bias along it: ", @sprintf("%.3g", b))
                end
                println(io, "Local noise-only SD: ", ho_numbers(diagnostics.local_noise_only_sd))
                println(io, "Local linear grid bias: ", ho_numbers(diagnostics.local_linear_grid_bias))
            else
                println(io, "Local diagnostics unavailable: ", local_error)
            end
        end
        if !gate_pass || local_error !== nothing
            open(io -> println(io, "Timed fit skipped pending diagnosis."), summary, "a")
            error("Stage 0 checks failed; see $summary")
        end

        arms = step == "smoke" ? ("A", "B", "C") : ("A",)
        indices = step == "smoke" ? (0:1) : (0:0)
        niter = step == "smoke" ? 3 : 80
        timed = nothing
        failed_starts = String[]
        for arm in arms, idx in indices
            fit = ho_fit(c, m, data.starts, arm, idx, niter, data.J_ref, out, record)
            isfinite(fit.J) || push!(failed_starts, "$arm/$idx")
            if arm == "A" && idx == 0
                timed = fit
                open(summary, "a") do io
                    @printf(io, "Timed A/0: %d iterations, %.4g s/iteration, J=%.8g, %s\n",
                            fit.iterations, fit.seconds_per_iteration, fit.J, fit.stop)
                    println(io, "Final centre errors: ", ho_numbers(fit.centre_error),
                            " | radius errors: ", ho_numbers(fit.radius_error))
                end
            end
            GC.gc()
        end
        if !isempty(failed_starts)
            message = "Start solves failed: " * join(failed_starts, ", ")
            open(io -> println(io, message), summary, "a")
            error(message)
        end
        if step == "stage0"
            isfinite(timed.seconds_per_iteration) || error("Stage 0 did not measure an accepted iteration")
            ho_toml(joinpath(folder, "ready.toml"),
                    Dict("gate_passed" => true, "seconds_per_iteration" => timed.seconds_per_iteration,
                         "krakenn_commit" => record["krakenn_commit"], "bfgs_sha256" => record["bfgs_sha256"]))
        end
    end
end

function ho_record(c, step, noise_seed, start_seed)
    source = realpath(joinpath(dirname(pathof(KrakeNN)), ".."))
    haskey(ENV, "KRAKEN_SRC") && realpath(ENV["KRAKEN_SRC"]) != source &&
        error("active KrakeNN package is outside KRAKEN_SRC")
    commit = get(ENV, "KRAKEN_COMMIT", "")
    occursin(r"^[0-9a-f]{7,40}$", commit) || error("set KRAKEN_COMMIT to the source commit hash")
    head = ispath(joinpath(source, ".git")) ? strip(read(`git -C $source rev-parse HEAD`, String)) : ""
    isempty(head) || startswith(head, commit) || error("KRAKEN_COMMIT differs from git HEAD")
    command = get(ENV, "FIG4_COMMAND", join([Base.julia_cmd().exec; abspath(PROGRAM_FILE); ARGS], " "))
    return Dict{String,Any}("step" => step, "n" => c.n, "Re" => HO_RE, "noise_seed" => noise_seed,
                            "start_seed" => start_seed, "backend" => HO_BACKEND, "device" => c.backend.name,
                            "julia_version" => string(VERSION), "julia_threads" => Threads.nthreads(),
                            "krakenn_source" => source, "krakenn_commit" => commit, "git_head" => head,
                            "krakenn_version" => string(pkgversion(KrakeNN)), "command" => command,
                            "bfgs_sha256" => open(bytes2hex ∘ sha256, joinpath(@__DIR__, "bfgs.jl")))
end

function ho_main()
    step = get(ENV, "FIG4_STEP", "")
    step in ("smoke", "stage0", "fits") || error("FIG4_STEP must be smoke, stage0 or fits")
    out = mkpath(abspath(ENV["FIG4_OUT"]))
    noise_seed = ho_int("FIG4_NOISE_SEED", 20261216)
    start_seed = ho_int("FIG4_START_SEED", 20261217)
    c = ho_case(step == "smoke" ? 12 : 32, ho_backend())
    record = ho_record(c, step, noise_seed, start_seed)
    if step != "fits"
        params = collect(1:9)
        if haskey(ENV, "FIG4_CHECK_PARAMS")
            step == "smoke" && HO_BACKEND == "cpu" || error("only CPU smoke may restrict gate parameters")
            params = parse.(Int, split(ENV["FIG4_CHECK_PARAMS"], ','))
            !isempty(params) && all(k -> k in 1:9, params) && allunique(params) ||
                error("FIG4_CHECK_PARAMS must list distinct indices in 1:9")
        end
        ho_evidence(c, out, step, noise_seed, start_seed, params, record)
        return
    end

    ready = TOML.parsefile(joinpath(out, "stage0", "ready.toml"))
    ready["gate_passed"] && all(key -> ready[key] == record[key], ("krakenn_commit", "bfgs_sha256")) ||
        error("fits require matching successful Stage 0")
    m, starts, J_ref = ho_read_data(c, out, noise_seed, start_seed)
    arms = get(ENV, "FIG4_ARMS", "")
    lo, hi = ho_int("FIG4_FIRST", -1), ho_int("FIG4_LAST", -1)
    if arms == "A"
        1 <= lo <= hi <= 20 || error("arm A batches must select starts in 1:20")
    elseif arms == "BC"
        0 <= lo <= hi <= 5 || error("arm BC batches must select starts in 0:5")
    else
        error("FIG4_ARMS must be A or BC")
    end
    for start in lo:hi, arm in (arms == "A" ? ("A",) : ("B", "C"))
        ho_fit(c, m, starts, arm, start, 80, J_ref, out, record)
        GC.gc()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    ho_main()
end
