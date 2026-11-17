#!/usr/bin/env julia
# Home-page hero animation of the KrakeNN.jl docs: "hidden obstacles found from
# the flow". Illustration, not a validation result; every key frame is one real
# accepted iteration of the fit below (render_hidden_obstacles.jl interpolates
# between them).
#
# Case. 2D channel [0, 10] x [0, 4], no-slip walls at y = 0 and y = 4,
# parabolic inlet at x = 0 (mean speed U = 1), outlet at x = 10. Three solid
# circular cylinders as curved immersed walls (fv_immersed_boundary: quadratic
# ghost closure, M3 mass treatment, linear pressure). Steady Navier-Stokes,
# finite volumes, Newton (fv_newton!), first-order upwind convection,
# kinematic viscosity nu = U * 1 / Re (Re = 20 by default, unit length = one
# typical cylinder diameter). Grid h = 1/HO_N (32: 320 x 128 cells).
#
# Truth and data. Truth = three cylinders (cx, cy, R) at HO_THETA_TRUE. Data =
# u and v of the truth solve at every cell of the same grid (synthetic, no
# noise, same solver: an inverse crime accepted for an illustration).
#
# Unknowns theta = (cx1, cy1, R1, cx2, cy2, R2, cx3, cy3, R3). Start
# HO_THETA_START: every cylinder about one diameter off, radius +-30 %, same
# left-to-right order as the truth.
#
# Misfit J = 1/2 sum_cells [(u - u*)^2 + (v - v*)^2] / sum_cells (u*^2 + v*^2)
# over all cells (solid cells have u = v = 0).
#
# Each evaluation rebuilds the immersed geometry from theta. When the cell
# layout (tags, cut links, M3 pairs) is unchanged, the parameters are written
# into the existing Newton solver (fv_set_params! with an FVShapeMap: same
# sparsity pattern and cuDSS analysis); otherwise a new solver is built and the
# cell part of the previous accepted state is used as the warm start (newly
# solid cells zeroed, M3 multipliers restarted from 0). Newton attempts: warm,
# then pseudo-transient continuation from the warm state, then from rest.
#
# Gradient (HO_GRAD):
#   adjoint (default)  discrete adjoint through FVShapeMap (fv_steady_adjoint:
#                 one refactorisation + one transposed solve + parameter-dual
#                 residual evaluations). Valid for the frozen cell layout of
#                 the current geometry, i.e. the local derivative. This is the
#                 point of the showcase: the shape gradient comes from the
#                 solver itself.
#   fd            central finite differences on theta (step HO_FD_STEP, warm
#                 Newton re-solves in the same solver, 18 per gradient). Kept
#                 only as a cross-check: HO_GRAD_CHECK=1 computes both at the
#                 start point and prints them side by side. Known risks for the
#                 adjoint: issue #136 (intermittent wrong immersed adjoint
#                 values on Julia 1.12) and native AVX-512 code on Aqua CPUs
#                 (hence -C x86-64-v3 in the PBS script).
#
# Optimiser: gc_bfgs (benchmarks/validation/gnf_calibration/bfgs.jl, the BFGS of
# the other FV fits), Armijo backtracking, step capped per variable at
# HO_MAX_MOVE for centres and HO_MAX_DR for radii (a cylinder moves at most
# about 0.2 diameter per iteration: smooth animation). Invalid geometry
# (overlap, too close to a wall, resolution contract of fv_immersed_boundary)
# returns Inf and the line search shortens the step. One snapshot per accepted
# iteration.
#
# Output (HO_OUT, default <this folder>/output):
#   static.toml, static_truth.bin           case, truth theta, start theta, truth u, v
#   snapshots/iter_<k>.toml / .bin          theta, misfit, u, v, solid mask per iteration
#   summary.toml                            final theta, errors, stop reason, timings
#   hidden_obstacles.mp4 / .gif / _frame.png  (render_hidden_obstacles.jl)
#
# Environment:
#   HO_CASE (sizes)   sizes | default   (true and start geometries, see HO_CASES)
#   HO_STAGE1 (15 for sizes, else 0) iterations with the radii frozen (centres only) before the full fit
#   HO_SMOKE=1        coarse grid (HO_N = 12), 3 iterations, fast first run
#   HO_BACKEND        cuda (default) | cpu
#   HO_N (32)         cells per unit length (Nx = 10 HO_N, Ny = 4 HO_N)
#   HO_RE (20)        Reynolds number U * 1 / nu
#   HO_ITERS (60)     maximum BFGS iterations
#   HO_GRAD (adjoint) adjoint | fd
#   HO_GRAD_CHECK (0) 1 = compare adjoint and fd at the start point
#   HO_FD_STEP (1e-5) finite-difference step on theta (length units)
#   HO_MAX_MOVE (0.2), HO_MAX_DR (0.05)   BFGS step caps
#   HO_FTARGET (1e-8) stop when the misfit is below this value
#   HO_ATOL_REL (1e-10) Newton tolerance ||R||inf <= HO_ATOL_REL h^2
#   HO_RENDER (1)     0 = compute only (render later with render_hidden_obstacles.jl)
#   HO_OUT            output folder

const HO_SMOKE = get(ENV, "HO_SMOKE", "0") == "1"
const HO_BACKEND = lowercase(get(ENV, "HO_BACKEND", "cuda"))
HO_BACKEND in ("cuda", "cpu") || error("HO_BACKEND must be cuda or cpu, got $HO_BACKEND")
if HO_BACKEND == "cuda"
    # top-level imports only: `@eval using CUDA` inside a function hits the world-age trap
    using CUDA
    CUDA.functional() || error("CUDA not functional")
    using CUDSS
end
using KrakeNN, LinearAlgebra, Printf, Random, TOML
const HO_REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
isdefined(@__MODULE__, :gc_bfgs) ||
    include(joinpath(HO_REPO, "benchmarks", "validation", "gnf_calibration", "bfgs.jl"))
get(ENV, "HO_RENDER", "1") == "1" && include(joinpath(@__DIR__, "render_hidden_obstacles.jl"))

ho_int(name, d) = parse(Int, get(ENV, name, string(d)))
ho_float(name, d) = parse(Float64, get(ENV, name, string(d)))
ho_outdir() = abspath(get(ENV, "HO_OUT", joinpath(@__DIR__, "output")))

const HO_LX = 10.0
const HO_LY = 4.0
const HO_UMEAN = 1.0
# (cx, cy, R) per cylinder, left to right
# HO_CASE=default: radii close to each other, start radii +-30 %.
# HO_CASE=sizes: three clearly different radii (0.25, 0.65, 0.40); the fit
# starts from three equal radii (0.45), so the cylinders must move AND resize.
const HO_CASES = Dict(
    "default" => ([2.0, 2.5, 0.45, 4.3, 1.4, 0.55, 6.5, 2.5, 0.40],
                  [1.45, 1.7, 0.585, 5.1, 2.3, 0.385, 7.1, 1.8, 0.52]),
    # sizes: each start circle overlaps its true circle (centre about 0.5 off).
    # A start one diameter off (1.5, 1.8 | 5.1, 2.4 | 7.2, 1.7) stalled on Aqua
    # 2026-11-17: a cylinder that does not overlap its target shrinks to the
    # minimum radius instead of moving (false minimum of the misfit).
    "sizes" => ([2.0, 2.6, 0.25, 4.4, 1.5, 0.65, 6.7, 2.5, 0.40],
                [1.65, 2.25, 0.45, 4.85, 1.85, 0.45, 7.05, 2.1, 0.45]))
const HO_CASE = get(ENV, "HO_CASE", "sizes")
haskey(HO_CASES, HO_CASE) || error("HO_CASE must be one of $(keys(HO_CASES)), got $HO_CASE")
const HO_THETA_TRUE, HO_THETA_START = HO_CASES[HO_CASE]
const HO_NAMES = ("cx1", "cy1", "R1", "cx2", "cy2", "R2", "cx3", "cy3", "R3")

function ho_backend()
    HO_BACKEND == "cuda" || return (; name = "cpu", to = Array, linsolve = CPUBackendTag(), sync = () -> nothing)
    CUDA.allowscalar(false)
    return (; name = "cuda", to = CUDA.CuArray, linsolve = CUDABackendTag(), sync = () -> CUDA.synchronize())
end

function ho_case(n, Re, backend)
    h = 1 / n
    Nx, Ny = round(Int, HO_LX * n), round(Int, HO_LY * n)
    return (; n, h, Nx, Ny, Re, nu = HO_UMEAN * 1.0 / Re, backend,
            atol = ho_float("HO_ATOL_REL", 1e-10) * h^2)
end

"""Geometry checks before building (Inf in the fit): radii, wall gaps, inlet/outlet margins, pair gaps."""
function ho_valid(c, θ)
    all(isfinite, θ) || return false
    gap = max(4c.h, 0.2)
    for k in 1:3
        x, y, r = θ[3k - 2], θ[3k - 1], θ[3k]
        max(2.5c.h, 0.2) <= r <= 0.9 || return false
        (y - r >= gap && HO_LY - y - r >= gap) || return false
        (x - r >= 0.8 && HO_LX - x - r >= 2.0) || return false
    end
    for k in 1:3, l in (k + 1):3
        d = hypot(θ[3k - 2] - θ[3l - 2], θ[3k - 1] - θ[3l - 1]) - θ[3k] - θ[3l]
        d >= gap || return false
    end
    return true
end

"""Host problem at θ (generic in the element type of θ: duals for the adjoint)."""
function ho_problem(c, θ)
    circles = ntuple(k -> (θ[3k - 2], θ[3k - 1], θ[3k]), 3)
    ib = fv_immersed_boundary(c.Nx, c.Ny; h = c.h, circles, closure = :quadratic, mass = :M3,
                              pressure = :linear)
    Ly = c.Ny * c.h
    inlet(y) = 6HO_UMEAN * (y / Ly) * (1 - y / Ly)
    return fv_steady_problem(c.Nx, c.Ny; h = c.h, nu = c.nu, conv = true, immersed = ib, wall_flux = 0.0,
                             bc = (W = :inlet, E = :outlet, S = :wall, N = :wall),
                             boundary_velocity = (s, x, y) -> s === :W ? (inlet(y), 0.0) : (0.0, 0.0))
end

# ------------------------------------------------------------------ misfit
struct HOMisfit
    index::Vector{Int}
    data::Vector{Float64}
    norm2::Float64
end
function ho_misfit(c, prob, Ustar)
    g = prob.grid
    idx = Int[]
    for j in 1:c.Ny, i in 1:c.Nx
        push!(idx, fv_index(g, i, j, 1), fv_index(g, i, j, 2))
    end
    d = Vector{Float64}(Array(Ustar)[idx])
    return HOMisfit(idx, d, sum(abs2, d))
end
function ho_loss(m::HOMisfit, U)
    r = Vector{Float64}(Array(U))[m.index] .- m.data
    return sum(abs2, r) / (2m.norm2), r
end

# ------------------------------------------------------------------ fit state
mutable struct HOFit
    case::Any
    p::Any             # host problem of the last fval (snapshot fields, solid mask)
    s::Any             # Newton solver (problem on the backend)
    map::Any           # FVShapeMap of the solver's layout
    ws::Any            # adjoint workspace (lazy, per solver)
    U::Any             # state on the backend (converged at xlast when oklast)
    Uacc::Vector{Float64}  # host copy of the last accepted state (warm start)
    m::Union{Nothing,HOMisfit}
    xlast::Vector{Float64}
    oklast::Bool
    Jlast::Float64
    n_eval::Int
    n_invalid::Int
    n_fail::Int
    n_solver::Int
    n_reuse::Int
    n_grad::Int
    n_fd_onesided::Int
    newton_its::Int
    t_newton::Float64
    t_grad::Float64
    t_setup::Float64
    errlog::Int
end
HOFit(c) = HOFit(c, nothing, nothing, nothing, nothing, nothing, Float64[], nothing, Float64[], false, Inf,
                 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0)

function ho_note_error(F, what, e)
    F.errlog += 1
    F.errlog <= 8 && (println("   [", what, "] ", first(sprint(showerror, e), 300)); flush(stdout))
    return nothing
end

"""
Put the geometry θ into the solver: reuse it when the cell layout is unchanged,
otherwise build a new one. Returns :reused, :new or :invalid (and the host problem).
"""
function ho_set_geometry!(F, θ)
    c = F.case
    ho_valid(c, θ) || return :invalid, nothing
    p = try
        ho_problem(c, θ)
    catch e
        e isa InterruptException && rethrow()
        ho_note_error(F, "geometry", e)
        return :invalid, nothing
    end
    if F.s !== nothing
        reused = try
            fv_set_params!(F.s, F.map, θ)
            true
        catch e
            e isa InterruptException && rethrow()
            false
        end
        if reused
            F.n_reuse += 1
            return :reused, p
        end
    end
    t = @elapsed begin
        to = c.backend.to
        F.s = fv_newton_solver(p; to, linsolve = c.backend.linsolve)
        F.map = FVShapeMap(θx -> fv_adapt(to, ho_problem(c, θx)), p, 9)
        F.ws = nothing
    end
    F.t_setup += t
    F.n_solver += 1
    return :new, p
end

"""Warm start for problem p from a host state of any layout: cell part copied, solid cells and M3 multipliers zeroed."""
function ho_map_state(Uprev::Vector{Float64}, p)
    n = fv_nunknowns(p)
    nc = fv_nunknowns(p.grid)
    U = zeros(n)
    isempty(Uprev) && return U
    U[1:nc] .= Uprev[1:nc]
    g = p.grid
    for cell in findall(==(FV_CELL_SOLID), Array(p.tag)), comp in 1:3
        U[fv_index(g, Tuple(cell)..., comp)] = 0
    end
    return U
end

ho_accepted(st, atol) = st.converged || (st.stagnated && !isempty(st.inf) && last(st.inf) <= 100atol)

"""Newton in place: warm, PTC from warm, PTC from rest (two pseudo-steps). Returns (ok, iterations)."""
function ho_newton!(s, U, atol; sync = () -> nothing, quiet = false)
    U0 = copy(U)
    its = 0
    for a in (:warm, :warm_ptc, :rest_ptc, :rest_ptc_small)
        a in (:warm, :warm_ptc) ? copyto!(U, U0) : fill!(U, 0)
        kw = a === :warm ? (; maxit = 30) :
             a === :rest_ptc_small ? (; maxit = 400, dtau0 = 0.01, dtau_max = 1e4) :
                                     (; maxit = 250, dtau0 = 0.1, dtau_max = 1e4)
        st = fv_newton!(s, U; atol, rtol = 1e-14, kw...)
        sync()
        its += st.iterations
        ho_accepted(st, atol) && return true, its
        quiet || @printf("   newton attempt %s failed after %d iterations (||R||inf %.2e)\n", a, st.iterations,
                         isempty(st.inf) ? NaN : last(st.inf))
        flush(stdout)
    end
    copyto!(U, U0)
    return false, its
end

"""Objective at x (Inf when x is invalid or Newton fails); leaves F.U converged at x."""
function ho_fval!(F, x)
    F.n_eval += 1
    F.xlast = copy(x); F.oklast = false; F.Jlast = Inf
    st, p = ho_set_geometry!(F, x)
    if st === :invalid
        F.n_invalid += 1
        return Inf
    end
    U0 = (st === :reused && length(F.Uacc) == fv_nunknowns(p)) ? copy(F.Uacc) : ho_map_state(F.Uacc, p)
    F.U = F.case.backend.to(U0)
    t = @elapsed ok, its = ho_newton!(F.s, F.U, F.case.atol; sync = F.case.backend.sync)
    F.t_newton += t; F.newton_its += its
    if !ok
        F.n_fail += 1
        return Inf
    end
    F.p = p
    F.m === nothing && return 0.0
    J, _ = ho_loss(F.m, F.U)
    F.oklast = isfinite(J); F.Jlast = J
    return J
end

"""Misfit at a perturbed θ in the current solver (same layout), warm from Ubase; NaN when not admissible."""
function ho_fd_eval!(F, θ, Ubase)
    ho_valid(F.case, θ) || return NaN
    try
        fv_set_params!(F.s, F.map, θ)
    catch e
        e isa InterruptException && rethrow()
        return NaN
    end
    V = copy(Ubase)
    st = fv_newton!(F.s, V; atol = F.case.atol, rtol = 1e-14, maxit = 20)
    F.case.backend.sync()
    F.newton_its += st.iterations
    ho_accepted(st, F.case.atol) || return NaN
    return first(ho_loss(F.m, V))
end

"""Central finite differences on θ (one-sided when a side changes the cell layout)."""
function ho_grad_fd!(F, x)
    δ = ho_float("HO_FD_STEP", 1e-5)
    Ubase = copy(F.U)
    J0 = F.Jlast
    g = zeros(length(x))
    for k in eachindex(x)
        done = false
        for d in (δ, δ / 10)
            tp = copy(x); tp[k] += d
            tm = copy(x); tm[k] -= d
            Jp = ho_fd_eval!(F, tp, Ubase)
            Jm = ho_fd_eval!(F, tm, Ubase)
            if isfinite(Jp) && isfinite(Jm)
                g[k] = (Jp - Jm) / (2d); done = true
            elseif isfinite(Jp)
                g[k] = (Jp - J0) / d; done = true; F.n_fd_onesided += 1
            elseif isfinite(Jm)
                g[k] = (J0 - Jm) / d; done = true; F.n_fd_onesided += 1
            end
            done && break
        end
        done || @printf("   fd: no admissible perturbation for %s, component set to 0\n", HO_NAMES[k])
    end
    fv_set_params!(F.s, F.map, x)       # back to the base problem; F.U untouched
    return g
end

"""Discrete adjoint through FVShapeMap at the converged state F.U (local, frozen layout)."""
function ho_grad_adjoint!(F, x)
    F.ws === nothing && (F.ws = fv_adjoint_workspace(F.s, F.map; chunk = 3))
    J, r = ho_loss(F.m, F.U)
    gU = zeros(length(F.U))
    gU[F.m.index] .= r ./ F.m.norm2
    cot, st = fv_steady_adjoint(F.s, F.U, gU; params = F.map, θ = x, ws = F.ws)
    F.case.backend.sync()
    return Vector{Float64}(Array(cot))
end

function ho_fgrad!(F, x, mode)
    (F.oklast && F.xlast == x) || (isfinite(ho_fval!(F, x)) || error("gradient requested at a failed point"))
    t = @elapsed g = mode == "adjoint" ? ho_grad_adjoint!(F, x) : ho_grad_fd!(F, x)
    F.t_grad += t; F.n_grad += 1
    return g
end

# ------------------------------------------------------------------ output
ho_wbin(path, x) = open(io -> write(io, Vector{Float64}(x)), path, "w")

function ho_fields(F)
    u, v, _ = fv_fields(F.p, Array(F.U))
    solid = Float64.(Array(F.p.tag) .== FV_CELL_SOLID)
    return u, v, solid
end

function ho_cyl_errors(x)
    pos = [hypot(x[3k - 2] - HO_THETA_TRUE[3k - 2], x[3k - 1] - HO_THETA_TRUE[3k - 1]) for k in 1:3]
    rad = [abs(x[3k] - HO_THETA_TRUE[3k]) for k in 1:3]
    return pos, rad
end

function ho_snapshot(out, k, F, x, J, extra)
    u, v, solid = ho_fields(F)
    ho_wbin(joinpath(out, "snapshots", @sprintf("iter_%03d.bin", k)), vcat(vec(u), vec(v), vec(solid)))
    pos, rad = ho_cyl_errors(x)
    d = Dict{String,Any}("iter" => k, "theta" => Vector{Float64}(x), "misfit" => J,
                         "pos_err" => pos, "rad_err" => rad)
    merge!(d, extra)
    open(io -> TOML.print(io, d; sorted = true), joinpath(out, "snapshots", @sprintf("iter_%03d.toml", k)), "w")
end

"""Nudge θ by 1e-3 steps until fv_immersed_boundary accepts it (a cut exactly on a link is rejected)."""
function ho_admissible(F, θ, name)
    for q in 0:6
        t = θ .+ q * 1e-3 .* repeat([1.0, 0.7, 0.0], 3)
        st, _ = ho_set_geometry!(F, t)
        st === :invalid || (q > 0 && @printf("   %s nudged by %.0e\n", name, q * 1e-3); return t)
    end
    error("$name geometry rejected: $θ")
end

function ho_main()
    t_all = time()
    out = ho_outdir(); mkpath(joinpath(out, "snapshots"))
    foreach(f -> rm(joinpath(out, "snapshots", f)), readdir(joinpath(out, "snapshots")))
    n = HO_SMOKE ? ho_int("HO_N", 12) : ho_int("HO_N", 32)
    Re = ho_float("HO_RE", 20.0)
    niter = HO_SMOKE ? ho_int("HO_ITERS", 3) : ho_int("HO_ITERS", 60)
    mode = lowercase(get(ENV, "HO_GRAD", "adjoint"))
    mode in ("fd", "adjoint") || error("HO_GRAD must be fd or adjoint, got $mode")
    c = ho_case(n, Re, ho_backend())
    @printf("hidden_obstacles%s [case %s]: grid %d x %d (h = 1/%d), Re %.1f, nu %.4g, backend %s, gradient %s, max iterations %d, julia %s\n",
            HO_SMOKE ? " (smoke)" : "", HO_CASE, c.Nx, c.Ny, n, Re, c.nu, c.backend.name, mode, niter, VERSION)
    flush(stdout)
    F = HOFit(c)

    # ---------------------------------------------------------------- truth
    θt = ho_admissible(F, HO_THETA_TRUE, "truth")
    t_truth = @elapsed ok = isfinite(ho_fval!(F, θt))
    ok || error("truth solve did not converge")
    Ustar = Vector{Float64}(Array(F.U))
    ut, vt, solt = ho_fields(F)
    umax = maximum(sqrt.(ut .^ 2 .+ vt .^ 2))
    F.m = ho_misfit(c, F.p, Ustar)
    F.Uacc = Ustar
    @printf("   truth solved in %.1f s, max |u| %.3f, %d unknowns\n", t_truth, umax, length(Ustar))
    flush(stdout)

    # ---------------------------------------------------------------- start
    θ0 = ho_admissible(F, HO_THETA_START, "start")
    J0 = ho_fval!(F, θ0)
    isfinite(J0) || error("start solve did not converge")
    F.Uacc = Vector{Float64}(Array(F.U))
    @printf("   start misfit %.4e\n", J0); flush(stdout)

    gcheck = Dict{String,Any}()
    if get(ENV, "HO_GRAD_CHECK", "0") == "1"
        tf = @elapsed gf = ho_grad_fd!(F, θ0)
        ta = @elapsed ga = try
            ho_grad_adjoint!(F, θ0)
        catch e
            e isa InterruptException && rethrow()
            ho_note_error(F, "adjoint", e); fill(NaN, 9)
        end
        println("GRADCHECK  name   fd             adjoint        rel.diff")
        for k in 1:9
            @printf("GRADCHECK  %-4s  % .6e  % .6e  %.2e\n", HO_NAMES[k], gf[k], ga[k],
                    abs(ga[k] - gf[k]) / max(abs(gf[k]), 1e-300))
        end
        rel = norm(ga .- gf, Inf) / norm(gf, Inf)
        @printf("GRADCHECK  max |adjoint - fd| / max |fd| = %.3e   (fd %.1f s, adjoint %.1f s)\n", rel, tf, ta)
        flush(stdout)
        gcheck = Dict{String,Any}("fd" => gf, "adjoint" => ga, "rel_inf" => rel, "t_fd" => tf, "t_adjoint" => ta)
    end

    st = Dict{String,Any}(
        "Nx" => c.Nx, "Ny" => c.Ny, "h" => c.h, "Lx" => HO_LX, "Ly" => HO_LY, "Re" => Re, "nu" => c.nu,
        "case" => HO_CASE, "u_mean" => HO_UMEAN, "u_max" => umax, "theta_true" => θt, "theta_start" => θ0,
        "names" => collect(HO_NAMES), "gradient" => mode, "optimizer" => "BFGS", "max_iterations" => niter,
        "smoke" => HO_SMOKE, "backend" => c.backend.name, "julia" => string(VERSION),
        "bin_layout" => "Float64 little-endian; u (Nx x Ny), v (Nx x Ny), solid (Nx x Ny, 1 = solid), column-major, cell centres ((i-1/2)h, (j-1/2)h)")
    isempty(gcheck) || (st["grad_check"] = gcheck)
    open(io -> TOML.print(io, st; sorted = true), joinpath(out, "static.toml"), "w")
    ho_wbin(joinpath(out, "static_truth.bin"), vcat(vec(ut), vec(vt), vec(solt)))

    # ---------------------------------------------------------------- fit
    caps = repeat([ho_float("HO_MAX_MOVE", 0.2), ho_float("HO_MAX_MOVE", 0.2), ho_float("HO_MAX_DR", 0.05)], 3)
    t_fit = time()
    cb = rec -> begin
        F.Uacc = Vector{Float64}(Array(F.U))          # fgrad just ran at rec.x: F.U is converged there
        ho_snapshot(out, rec.iter, F, rec.x, rec.f,
                    Dict{String,Any}("grad_inf" => rec.gnorm, "step_inf" => rec.step,
                                     "alpha" => isnan(rec.alpha) ? 0.0 : rec.alpha,
                                     "backtracks" => rec.backtracks, "wall" => time() - t_all))
        pos, rad = ho_cyl_errors(rec.x)
        @printf("ITER %3d  misfit %.4e  |g|inf %.3e  step %.3e  bt %d  pos err %.3f %.3f %.3f  R err %.3f %.3f %.3f  solvers %d reuse %d  t %.0f s\n",
                rec.iter, rec.f, rec.gnorm, rec.step, rec.backtracks, pos[1], pos[2], pos[3], rad[1], rad[2], rad[3], F.n_solver, F.n_reuse,
                time() - t_fit)
        flush(stdout)
    end
    bfgs_kw = (; ftarget = ho_float("HO_FTARGET", 1e-8), gtol_rel = 0.0, xtol = 1e-7, ftol = 1e-12)
    # Stage 1 (optional): centres only, radii frozen at the start values. A
    # misplaced cylinder then has to move instead of shrinking.
    n1 = min(ho_int("HO_STAGE1", HO_CASE == "sizes" ? 15 : 0), niter)
    θs = copy(θ0); off = 0
    if n1 > 0
        ip = [1, 2, 4, 5, 7, 8]
        full = z -> (t = copy(θ0); t[ip] .= z; t)
        r1 = gc_bfgs(z -> ho_fval!(F, full(z)), z -> ho_fgrad!(F, full(z), mode)[ip], θ0[ip]; maxiter = n1,
                     max_step = caps[ip], callback = rec -> cb((; rec..., x = full(rec.x))), bfgs_kw...)
        θs = full(r1.x); off = r1.iterations
        @printf("STAGE1 stop %s after %d iterations, misfit %.4e\n", r1.stop, r1.iterations, r1.f); flush(stdout)
    end
    res = gc_bfgs(x -> ho_fval!(F, x), x -> ho_fgrad!(F, x, mode), θs; maxiter = niter - off,
                  max_step = caps, callback = rec -> (n1 > 0 && rec.iter == 0) || cb((; rec..., iter = rec.iter + off)),
                  bfgs_kw...)
    res = (; res..., iterations = res.iterations + off)
    pos, rad = ho_cyl_errors(res.x)
    @printf("SUMMARY stop %s after %d iterations, misfit %.4e, max centre error %.4f, max radius error %.4f (h = %.4f)\n",
            res.stop, res.iterations, res.f, maximum(pos), maximum(rad), c.h)
    @printf("SUMMARY evals %d (invalid %d, Newton failed %d), solvers built %d, reused %d, gradients %d, one-sided fd %d, Newton its %d\n",
            F.n_eval, F.n_invalid, F.n_fail, F.n_solver, F.n_reuse, F.n_grad, F.n_fd_onesided, F.newton_its)
    t_fitall = time() - t_fit
    @printf("TIMINGS fit %.1f s (%.1f s per iteration): newton %.1f s, gradient %.1f s, solver setup %.1f s\n",
            t_fitall, t_fitall / max(res.iterations, 1), F.t_newton, F.t_grad, F.t_setup)
    flush(stdout)
    open(joinpath(out, "summary.toml"), "w") do io
        TOML.print(io, Dict{String,Any}("stop" => string(res.stop), "iterations" => res.iterations,
                                        "misfit" => res.f, "theta" => res.x, "theta_true" => θt,
                                        "pos_err" => pos, "rad_err" => rad, "n_eval" => F.n_eval,
                                        "n_invalid" => F.n_invalid, "n_fail" => F.n_fail,
                                        "n_solver" => F.n_solver, "n_reuse" => F.n_reuse, "n_grad" => F.n_grad,
                                        "n_fd_onesided" => F.n_fd_onesided, "newton_its" => F.newton_its,
                                        "t_fit" => t_fitall, "t_newton" => F.t_newton, "t_grad" => F.t_grad,
                                        "t_setup" => F.t_setup, "gradient" => mode); sorted = true)
    end
    F = nothing
    GC.gc()

    if get(ENV, "HO_RENDER", "1") == "1"
        t_r = @elapsed render_hidden_obstacles(out)
        @printf("TIMINGS render %.1f s\n", t_r)
    end
    @printf("TIMINGS wall total %.1f s\n", time() - t_all)
    println("outputs in ", out)
    println("PASS hidden_obstacles")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(ho_main())
end
