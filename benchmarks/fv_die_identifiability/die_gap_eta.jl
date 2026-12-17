# Identifiability twin on the 2D extrusion die (isothermal, steady FV Newton):
# what does a measurement determine when both the viscosity level and the
# outlet-land gap are uncertain?
#
# Parameters theta = (log s, log h/h0):
#   s  multiplies the whole viscosity law (eta_0 and eta_inf of a Carreau law,
#      lambda unchanged),
#   h  outlet-land gap; h0 = G/4 cells is the drawing value.
# Truth: s = 1, h = (1 + KRAKEN_DIEID_HOFF) h0 (default +3 %).
# Observations (R5), at every prescribed inlet flow rate (Q imposed, not measured):
#   dp       mean pressure of the inlet column minus that of the outlet column
#            (fv_pressure_drop), noise 0.5 % of dp, Gaussian, independent;
#   profile  axial velocity at FIXED physical ordinates y = yc + eta_k h0 of the
#            land column i_obs = Nx - G/8 (eta_k not rescaled by the candidate h),
#            linear between fluid cell centres, quadratic through the wall
#            (u = 0) next to it; a point outside the fluid is excluded and
#            counted; noise 1 % of max |u| of the true profile.
# Fits: (i) h only, law frozen (conditional interval); (ii) s and h from dp only
# (subsets: all flow rates, power-law flow rates only, one flow rate);
# (iii) s and h from dp + profile. Read-out: Gauss-Newton Hessian H = J' S^-1 J
# (2 x 2) at the optimum, its eigenpairs, the per-flow-rate exponent
# m = -(dlnDp/dlnh)/(dlnDp/dlns), and the nonlinear objective on a grid of the
# (log s, log h) plane.
#
# Geometry (lattice units, cell h = 1, as benchmarks/fv_thermal/die_ib.jl):
# inlet gap G between y = m and m + G (m = 4 solid cells), Ny = G + 2m,
# Nx = 7G/2, two FVProfileWall walls through fv_immersed_walls (quadratic ghost,
# M3 mass, linear pressure). Wall half-gap G/2 up to x = 0.75G, linear taper to
# the land, land to the outlet.
#   KRAKEN_DIEID_GEOM=land  (default) the taper ends at the drawing gap h0 at
#       x = 2.25G, a short ramp (max(2, G/32) cells) goes to h, the land keeps h.
#       The land walls of the drawing lie on cell faces (yc +- G/8), so no cell
#       centre is crossed while |h - h0|/2 < 0.5 cell: the topology is frozen
#       for h/h0 in (1 - 4/G, 1 + 4/G): +-6.25 % at G = 64, +-4.2 % at G = 96,
#       +-3.1 % at G = 128 (the truth then sits on the edge).
#   KRAKEN_DIEID_GEOM=taper the taper itself ends at h (die_ib.jl's geometry):
#       the taper wall moves by t(x) (h - h0)/2, so cell centres along the taper
#       cross the wall for changes of h well below 3 % (kinks; R1).
# Flow: Stokes by default (KRAKEN_DIEID_CONV=0): a polymer melt has Re << 1e-3.
# Then the discrete problem scales exactly: dp(s, h) = s dp(1, h), profile
# independent of s (viscous flux and Rhie-Chow coefficient h^2/(4 nu_f) both
# scale with s); the contour mode uses this and checks it at sample points.
# KRAKEN_DIEID_CONV=1 keeps inertia at lattice Re = KRAKEN_DIEID_RE.
# Law per flow rate: Carreau (a = 2) with eta_0 = KRAKEN_DIEID_ETA0,
# n = KRAKEN_DIEID_N (0.3), lambda = KRAKEN_DIEID_LAMBDA (0.4 s); in lattice
# units nu = s nu_ref (1 + (lambda ss gdot)^2)^((n-1)/2), ss = U/(dx U_lat) the
# shear scale of the flow rate U (physical units of die_learned.jl: half inlet
# gap 4 mm). One FV Newton solver per topology serves every flow rate and
# every theta (fv_set_params! through an FVShapeMap with theta_full =
# (log s, log h/h0, lambda_lattice)).
#
# Modes (first argument or KRAKEN_DIEID_MODE, comma list, "all" = every mode):
#   sweep      R1: dp(h) and profile(h) over h/h0 in KRAKEN_DIEID_SWEEP_RANGE for
#              each geometry, topology id per point            -> sweep*.csv
#   gradcheck  R1: adjoint and tangent vs central FD, several steps, steps that
#              keep / change the topology flagged              -> gradcheck*.csv
#   fit        data at the truth, exponents m per flow rate, fits (i)-(iii),
#              Hessians and eigenpairs   -> data.csv, profile_data.csv, sens.csv,
#                                           fit_iterations.csv, fit_summary.toml
#   contour    R3: objective components on a (log s, log h) grid -> contour.csv
#   finegrid   R2: dp/profile change from +3 % h on finer grids, inertia check
#                                              -> finegrid*.csv, inertia.csv
# Environment (defaults in brackets): KRAKEN_DIEID_BACKEND cpu|cuda [cpu],
# KRAKEN_DIEID_OUT [./die_gap_eta_out], KRAKEN_DIEID_G [64], _GEOM [land],
# _CONV [0], _SPEEDS (mm/s, increasing) [0.01,...,12], _HOFF [0.03],
# _SIG_DP [0.005], _SIG_U [0.01], _SEED [20261116], _WI_PL [10] (power-law
# subset: outlet Weissenberg lambda*6*U_out/h_out >= WI_PL), _PROFILE_K [19],
# _PROFILE_SPAN [0.45], _MAXIT [60]; mode-specific keys in the README.
#
# Run (repository root): KRAKEN_DIEID_BACKEND=cuda julia --project=<env> \
#     benchmarks/fv_die_identifiability/die_gap_eta.jl all
module DieGapEta

using KrakeNN, LinearAlgebra, Printf, Random, Statistics, TOML
import ForwardDiff

const BACKEND = lowercase(get(ENV, "KRAKEN_DIEID_BACKEND", "cpu"))
BACKEND in ("cpu", "cuda") || error("KRAKEN_DIEID_BACKEND must be cpu or cuda, got $BACKEND")
if BACKEND == "cuda"
    using CUDA, CUDSS      # top level, never inside a function (world age)
end

tools() = BACKEND == "cuda" ? (to = CUDA.CuArray, linsolve = CUDABackendTag()) :
                              (to = Array, linsolve = CPUBackendTag())
reclaim() = (GC.gc(); BACKEND == "cuda" && CUDA.reclaim(); nothing)

envs(k, d) = get(ENV, k, d)
envf(k, d) = parse(Float64, get(ENV, k, string(d)))
envi(k, d) = parse(Int, get(ENV, k, string(d)))
envv(k, d) = parse.(Float64, split(get(ENV, k, d), ","; keepempty = false))
pv(x) = x isa ForwardDiff.Dual ? pv(ForwardDiff.value(x)) : x

# ------------------------------------------------------------------ case
const H_PHYS = 4.0e-3      # m, half inlet gap (die_learned.jl): inlet 8 mm, land 2 mm, length 28 mm
const SPEEDS = "0.01,0.03,0.1,0.3,1,1.43,2.03,2.9,4.14,5.9,8.42,12"

function die_config(; G = envi("KRAKEN_DIEID_G", 64), geom = Symbol(envs("KRAKEN_DIEID_GEOM", "land")),
                    conv = envi("KRAKEN_DIEID_CONV", 0) == 1, speeds = envv("KRAKEN_DIEID_SPEEDS", SPEEDS),
                    eta_obs = nothing, margin = envi("KRAKEN_DIEID_MARGIN", 4))
    G % 4 == 0 || error("G must be a multiple of 4 (land gap G/4 cells)")
    geom in (:land, :taper) || error("geometry must be land or taper, got $geom")
    issorted(speeds) || error("speeds must be increasing (continuation order)")
    H = G ÷ 2
    nu_ref = envf("KRAKEN_DIEID_NUREF", 1.0)
    U_lat = conv ? envf("KRAKEN_DIEID_RE", 0.02) * nu_ref / H : envf("KRAKEN_DIEID_ULAT", 0.1)
    if eta_obs === nothing
        span = envf("KRAKEN_DIEID_PROFILE_SPAN", 0.45)
        eta_obs = collect(range(-span, span; length = envi("KRAKEN_DIEID_PROFILE_K", 19)))
    end
    Ny = G + 2margin
    return (; G, H, Nx = 7H, Ny, margin, yc = Ny / 2, h0 = G / 4, xs = 0.75G, xe = 2.25G,
            ramp = max(2, G ÷ 32), geom, conv, nu_ref, U_lat,
            n = envf("KRAKEN_DIEID_N", 0.3), lam = envf("KRAKEN_DIEID_LAMBDA", 0.4),
            eta0 = envf("KRAKEN_DIEID_ETA0", 2000.0), rho = envf("KRAKEN_DIEID_RHO", 1000.0),
            dx = H_PHYS / H, speeds = Float64.(speeds), eta_obs = Float64.(eta_obs),
            i_obs = 7H - G ÷ 8, hoff = envf("KRAKEN_DIEID_HOFF", 0.03),
            sig_dp = envf("KRAKEN_DIEID_SIG_DP", 0.005), sig_u = envf("KRAKEN_DIEID_SIG_U", 0.01),
            seed = envi("KRAKEN_DIEID_SEED", 20261116), wi_pl = envf("KRAKEN_DIEID_WI_PL", 10.0),
            maxit = envi("KRAKEN_DIEID_MAXIT", 60))
end

shear_scale(c, U_mm) = U_mm * 1e-3 / (c.dx * c.U_lat)            # 1/s per lattice shear rate
lam_lat(c, U_mm) = c.lam * shear_scale(c, U_mm)
dp_pascal(c, U_mm, dp) = dp * c.eta0 * shear_scale(c, U_mm) / c.nu_ref
"""Outlet Weissenberg number lambda * 6 U_out / h_out of the drawing land (Newtonian wall-shear estimate)."""
wi_out(c, U_mm) = c.lam * 6 * (U_mm * 1e-3 * c.G / c.h0) / (c.h0 * c.dx)
"""Physical Reynolds number rho U_out h_out / eta(gdot_wall) in the land (estimate)."""
function re_phys(c, U_mm)
    Uo = U_mm * 1e-3 * c.G / c.h0; ho = c.h0 * c.dx; gw = 6Uo / ho
    return c.rho * Uo * ho / (c.eta0 * (1 + (c.lam * gw)^2)^((c.n - 1) / 2))
end

# ------------------------------------------------------------------ geometry and problem
"""(lower, upper) die walls for a land gap of `hc` cells (any number type: duals for shape derivatives)."""
function die_walls(c, hc)
    if c.geom === :land
        xs = [0.0, c.xs, c.xe, c.xe + c.ramp, Float64(c.Nx)]
        half = [c.G / 2, c.G / 2, c.h0 / 2, hc / 2, hc / 2]
    else
        xs = [0.0, c.xs, c.xe, Float64(c.Nx)]
        half = [c.G / 2, c.G / 2, hc / 2, hc / 2]
    end
    return (FVProfileWall(xs, c.yc .- half; solid = :below), FVProfileWall(xs, c.yc .+ half; solid = :above))
end

die_geometry(c, lh; frozen_tag = nothing) =
    fv_immersed_walls(c.Nx, c.Ny; walls = die_walls(c, c.h0 * exp(lh)), h = 1.0, frozen_tag,
                      closure = :quadratic, mass = :M3, pressure = :linear)

u_inlet(c, y) = (r = (y - c.margin) / c.G; 0 <= r <= 1 ? 6c.U_lat * r * (1 - r) : 0.0)

"""Problem at theta_full = (log s, log h/h0, lambda_lattice); host arrays unless `to` is a device constructor."""
function die_problem(c, θ; frozen_tag = nothing, to = Array)
    sc = exp(θ[1])
    ib = die_geometry(c, θ[2]; frozen_tag)
    law = CarreauYasuda(sc * c.nu_ref, zero(sc), θ[3], 2.0, c.n)
    prob = fv_steady_problem(c.Nx, c.Ny; h = 1.0, nu = c.nu_ref, conv = c.conv,
        bc = (W = :inlet, E = :outlet, S = :wall, N = :wall), immersed = ib, wall_flux = 0.0,
        boundary_velocity = (side, x, y) -> (side === :W ? u_inlet(c, y) : 0.0, 0.0),
        viscosity = FVGNFViscosity(law, 0.0; warn = false))
    return to === Array ? prob : fv_adapt(to, prob)
end

function initial_state(c, hp)
    fluid = Array(hp.tag) .!= FV_CELL_SOLID
    q = sum(u_inlet(c, j - 0.5) for j in 1:c.Ny)
    u = [fluid[i, j] ? q / max(count(view(fluid, i, :)), 1) : 0.0 for i in 1:c.Nx, j in 1:c.Ny]
    z = zeros(c.Nx, c.Ny)
    return fv_state(hp, u, z, z)
end

"""Topology key (cell tags + cut links) of the geometry at log h/h0 = lh, and the lowered geometry."""
function topology(c, lh)
    ib = die_geometry(c, Float64(lh))
    return hash((Array(ib.tag), Array(ib.qcut) .> 0)), ib
end

"""Interval of log h/h0 around 0 with the drawing topology (scan step `step`)."""
function topology_window(c; step = 1e-3, maxr = 0.2)
    k0 = topology(c, 0.0)[1]
    lo = 0.0; while lo > -maxr && topology(c, lo - step)[1] == k0; lo -= step; end
    hi = 0.0; while hi < maxr && topology(c, hi + step)[1] == k0; hi += step; end
    return lo, hi
end

# ------------------------------------------------------------------ solver context
mutable struct Slot
    key::UInt
    solver::Any
    map::Any
    hprob::Any     # host problem of this topology (tags, functionals)
    dpf::Any       # FVLinearFunctional of the pressure drop
end

mutable struct Ctx
    c::Any
    slots::Vector{Slot}
    states::Dict{Int,Any}
    cache::Dict{Tuple{Float64,Float64,Int},Any}
    nsolves::Int
    nfail::Int
    nsolvers::Int
    newton_its::Int
    t_solve::Float64
end
Ctx(c) = Ctx(c, Slot[], Dict{Int,Any}(), Dict{Tuple{Float64,Float64,Int},Any}(), 0, 0, 0, 0, 0.0)

function get_slot!(ctx, θ)
    c = ctx.c
    key, _ = topology(c, θ[2])
    k = findfirst(s -> s.key == key, ctx.slots)
    if k !== nothing
        slot = ctx.slots[k]
        k != 1 && (deleteat!(ctx.slots, k); pushfirst!(ctx.slots, slot))
        return slot
    end
    while length(ctx.slots) >= 2
        pop!(ctx.slots)
    end
    reclaim()
    tl = tools()
    hp = die_problem(c, θ)
    s = fv_newton_solver(hp; to = tl.to, linsolve = tl.linsolve)
    base_tag = copy(hp.tag)
    map = FVShapeMap(t -> die_problem(c, t; frozen_tag = base_tag, to = tl.to), hp, 3)
    slot = Slot(key, s, map, hp, fv_pressure_drop(hp, 1, c.Nx))
    pushfirst!(ctx.slots, slot)
    ctx.nsolvers += 1
    return slot
end

_ok(st) = st.converged || (st.stagnated && !isempty(st.inf) && last(st.inf) <= 1e-9)

"""Converged state at (log s, log h/h0) for flow rate index k, or nothing."""
function solve!(ctx, θ2, k)
    c = ctx.c
    θ = [Float64(θ2[1]), Float64(θ2[2]), lam_lat(c, c.speeds[k])]
    slot = get_slot!(ctx, θ)
    s = slot.solver
    fv_set_params!(s, slot.map, θ)
    to = tools().to
    n = fv_nunknowns(s.prob)
    starts = Any[]
    for kk in (k, k - 1, k + 1)
        U0 = get(ctx.states, kk, nothing)
        U0 !== nothing && length(U0) == n && push!(starts, (U0, nothing))
    end
    cold = initial_state(c, slot.hprob)
    push!(starts, (cold, nothing), (cold, 1.0))
    t0 = time()
    for (U0, dtau0) in starts
        U = U0 isa Array ? to(copy(U0)) : copy(U0)
        st = fv_newton!(s, U; maxit = c.maxit, dtau0)
        ctx.newton_its += st.iterations
        if _ok(st)
            ctx.states[k] = U; ctx.nsolves += 1; ctx.t_solve += time() - t0
            return (; U, θ, slot, its = st.iterations, res = isempty(st.inf) ? NaN : last(st.inf))
        end
    end
    ctx.nfail += 1; ctx.t_solve += time() - t0
    @warn "Newton failed" G = c.G geom = c.geom speed = c.speeds[k] logs = θ[1] logh = θ[2]
    return nothing
end

# ------------------------------------------------------------------ observation operator (R5)
"""(state indices, weights) of profile point m for land gap `hc` (cells), or nothing outside the fluid."""
function profile_stencil(c, tag, g, hc, m)
    i = c.i_obs; y = c.yc + c.eta_obs[m] * c.h0
    ylo = c.yc - hc / 2; yhi = c.yc + hc / 2          # land walls at column i_obs
    (y <= pv(ylo) || y >= pv(yhi)) && return nothing
    js = [j for j in 1:c.Ny if tag[i, j] != FV_CELL_SOLID]
    jlo, jhi = first(js), last(js)
    yj(j) = j - 0.5
    if y < yj(jlo)            # between the lower wall (u = 0) and the first centre: quadratic
        y1, y2 = yj(jlo), yj(jlo + 1)
        w = [(y - ylo) * (y - y2) / ((y1 - ylo) * (y1 - y2)), (y - ylo) * (y - y1) / ((y2 - ylo) * (y2 - y1))]
        jj = [jlo, jlo + 1]
    elseif y > yj(jhi)
        y1, y2 = yj(jhi), yj(jhi - 1)
        w = [(y - yhi) * (y - y2) / ((y1 - yhi) * (y1 - y2)), (y - yhi) * (y - y1) / ((y2 - yhi) * (y2 - y1))]
        jj = [jhi, jhi - 1]
    else
        j = clamp(floor(Int, y + 0.5), jlo, jhi - 1); t = y - yj(j)
        w = [one(hc) * (1 - t), one(hc) * t]
        jj = [j, j + 1]
    end
    return [fv_index(g, i, j, 1) for j in jj], w
end

"""Profile values (0 outside) and inside flags, for a host state or tangent `U`."""
function profile_values(c, U, hp, hc)
    tag = Array(hp.tag); K = length(c.eta_obs)
    v = zeros(promote_type(eltype(U), typeof(hc)), K); inside = falses(K)
    for m in 1:K
        st = profile_stencil(c, tag, hp.grid, hc, m)
        st === nothing && continue
        idx, w = st
        v[m] = sum(w[l] * U[idx[l]] for l in eachindex(idx)); inside[m] = true
    end
    return v, inside
end

function observe(ctx, sol)
    c = ctx.c; hp = sol.slot.hprob
    Uh = Vector{Float64}(Array(sol.U))
    prof, inside = profile_values(c, Uh, hp, c.h0 * exp(sol.θ[2]))
    return (; dp = fv_objective(sol.slot.dpf, Uh, hp), prof, inside, its = sol.its, res = sol.res)
end

"""Tangent sensitivities d(dp)/d(log s, log h) and d(profile)/d(log s, log h): two
tangent solves with the Newton factors, plus the explicit wall-position term of
the profile interpolation (zero for points between two fluid centres)."""
function tangents(ctx, sol)
    c = ctx.c; s = sol.slot.solver; hp = sol.slot.hprob
    hc = c.h0 * exp(sol.θ[2])
    ddp = zeros(2); dprof = zeros(length(c.eta_obs), 2)
    for a in 1:2
        e = zeros(3); e[a] = 1.0
        dU = Vector{Float64}(Array(fv_steady_tangent(s, sol.U, sol.θ, e; params = sol.slot.map,
                                                     finalize = a == 1)))
        ddp[a] = fv_objective(sol.slot.dpf, dU, hp)
        dprof[:, a] = profile_values(c, dU, hp, hc)[1]
    end
    Uh = Vector{Float64}(Array(sol.U))
    dprof[:, 2] .+= ForwardDiff.derivative(x -> profile_values(c, Uh, hp, x)[1], hc) .* hc
    return (; ddp, dprof)
end

"""Adjoint gradient of dp with respect to (log s, log h)."""
function adjoint_dp(ctx, sol)
    r = fv_steady_gradient(sol.slot.solver, sol.U, sol.θ, sol.slot.dpf; params = sol.slot.map)
    return r.grad[1:2], r.residual_inf
end

"""Adjoint gradient of profile point m (residual part by the adjoint, explicit wall-position part added)."""
function adjoint_profile(ctx, sol, m)
    c = ctx.c; hp = sol.slot.hprob; tag = Array(hp.tag); hc = c.h0 * exp(sol.θ[2])
    st = profile_stencil(c, tag, hp.grid, hc, m)
    st === nothing && return [NaN, NaN]
    r = fv_steady_gradient(sol.slot.solver, sol.U, sol.θ, FVLinearFunctional(st[1], Float64.(st[2]));
                           params = sol.slot.map)
    Uh = Vector{Float64}(Array(sol.U))
    val(x) = (q = profile_stencil(c, tag, hp.grid, x, m); sum(q[2][l] * Uh[q[1][l]] for l in eachindex(q[1])))
    return [r.grad[1], r.grad[2] + ForwardDiff.derivative(val, hc) * hc]
end

"""Observables (and sensitivities if J) at (log s, log h/h0) and flow rate k; cached; nothing on failure."""
function evaluate(ctx, θ, k; J = false)
    key = (Float64(θ[1]), Float64(θ[2]), k)
    e = get(ctx.cache, key, nothing)
    e !== nothing && (!J || e.ddp !== nothing) && return e
    sol = solve!(ctx, θ, k)
    sol === nothing && return nothing
    e = merge(observe(ctx, sol), J ? tangents(ctx, sol) : (ddp = nothing, dprof = nothing))
    ctx.cache[key] = e
    return e
end

# ------------------------------------------------------------------ output helpers
fmt(x::AbstractFloat) = @sprintf("%.15g", x)
fmt(x::Bool) = x ? "1" : "0"
fmt(x) = string(x)
function csvio(path, header)
    io = open(path, "w"); println(io, join(header, ",")); flush(io); return io
end
row(io, vals...) = (println(io, join(fmt.(vals), ",")); flush(io))
counters(ctx) = Dict{String,Any}("solves" => ctx.nsolves, "failures" => ctx.nfail, "solvers" => ctx.nsolvers,
                                 "newton_iterations" => ctx.newton_its, "solve_seconds" => ctx.t_solve)
nanmax(v) = isempty(v) ? NaN : maximum(v)

# ------------------------------------------------------------------ data at the truth
function make_data(ctx, out)
    c = ctx.c; θt = [0.0, log1p(c.hoff)]
    rng = MersenneTwister(c.seed)
    K = length(c.eta_obs); nk = length(c.speeds)
    D = (θt = θt, dp_true = zeros(nk), dp_obs = zeros(nk), sig_dp = zeros(nk), u_true = zeros(K, nk),
         u_obs = zeros(K, nk), sig_u = zeros(nk), inside = falses(K, nk), ddp = zeros(nk, 2),
         dprof = zeros(K, nk, 2))
    for k in 1:nk
        e = evaluate(ctx, θt, k; J = true)
        e === nothing && error("truth solve failed at $(c.speeds[k]) mm/s")
        D.dp_true[k] = e.dp; D.sig_dp[k] = c.sig_dp * e.dp; D.dp_obs[k] = e.dp + D.sig_dp[k] * randn(rng)
        D.inside[:, k] = e.inside; D.sig_u[k] = c.sig_u * maximum(abs, e.prof[e.inside])
        D.u_true[:, k] = e.prof; D.u_obs[:, k] = e.prof .+ D.sig_u[k] .* randn(rng, K)
        D.ddp[k, :] = e.ddp; D.dprof[:, k, :] = e.dprof
    end
    io = csvio(joinpath(out, "data.csv"), ["k", "speed_mm_s", "wi_out", "re_phys", "lambda_lat", "dp_true_lat",
        "dp_obs_lat", "sig_dp_lat", "dp_true_pa", "sig_u_lat", "newton_its"])
    for k in 1:nk
        U = c.speeds[k]
        row(io, k, U, wi_out(c, U), re_phys(c, U), lam_lat(c, U), D.dp_true[k], D.dp_obs[k], D.sig_dp[k],
            dp_pascal(c, U, D.dp_true[k]), D.sig_u[k], ctx.cache[(θt[1], θt[2], k)].its)
    end
    close(io)
    io = csvio(joinpath(out, "profile_data.csv"), ["k", "speed_mm_s", "m", "eta", "y_lat", "inside", "u_true",
        "u_obs", "sig_u", "du_dlogs", "du_dlogh"])
    for k in 1:nk, m in 1:K
        row(io, k, c.speeds[k], m, c.eta_obs[m], c.yc + c.eta_obs[m] * c.h0, D.inside[m, k], D.u_true[m, k],
            D.u_obs[m, k], D.sig_u[k], D.dprof[m, k, 1], D.dprof[m, k, 2])
    end
    close(io)
    io = csvio(joinpath(out, "sens.csv"), ["k", "speed_mm_s", "wi_out", "dlnDp_dlns", "dlnDp_dlnh", "m_exponent",
        "profile_dlnh_inf_over_umax", "profile_dlns_inf_over_umax"])
    for k in 1:nk
        a, b = D.ddp[k, :] ./ D.dp_true[k]
        umax = D.sig_u[k] / c.sig_u
        row(io, k, c.speeds[k], wi_out(c, c.speeds[k]), a, b, -b / a,
            maximum(abs, D.dprof[D.inside[:, k], k, 2]) / umax, maximum(abs, D.dprof[D.inside[:, k], k, 1]) / umax)
    end
    close(io)
    return D
end

# ------------------------------------------------------------------ fits
function fit_specs(c)
    all = collect(1:length(c.speeds))
    pl = [k for k in all if wi_out(c, c.speeds[k]) >= c.wi_pl]
    length(pl) < 2 && @warn "power-law subset has $(length(pl)) flow rate(s)" wi_pl = c.wi_pl
    single = [length(c.speeds)]
    return [(name = "i_dp", free = [2], dp = all, prof = Int[]),
            (name = "i_dp_profile", free = [2], dp = all, prof = all),
            (name = "ii_dp_all", free = [1, 2], dp = all, prof = Int[]),
            (name = "ii_dp_powerlaw", free = [1, 2], dp = pl, prof = Int[]),
            (name = "ii_dp_single", free = [1, 2], dp = single, prof = Int[]),
            (name = "iii_dp_profile", free = [1, 2], dp = all, prof = all)]
end

"""Weighted residuals r, Jacobian dr/d(log s, log h) and number of excluded profile points."""
function residuals(ctx, D, θ, spec; J = true, noiseless = false)
    r = Float64[]; rows = Vector{Float64}[]; nexcl = 0
    for k in sort(union(spec.dp, spec.prof))
        e = evaluate(ctx, θ, k; J)
        e === nothing && return nothing
        if k in spec.dp
            push!(r, (e.dp - (noiseless ? D.dp_true[k] : D.dp_obs[k])) / D.sig_dp[k])
            J && push!(rows, e.ddp ./ D.sig_dp[k])
        end
        if k in spec.prof
            for m in eachindex(c_eta(ctx))
                D.inside[m, k] || continue
                if !e.inside[m]
                    nexcl += 1; continue
                end
                push!(r, (e.prof[m] - (noiseless ? D.u_true[m, k] : D.u_obs[m, k])) / D.sig_u[k])
                J && push!(rows, e.dprof[m, :] ./ D.sig_u[k])
            end
        end
    end
    Jm = J ? permutedims(reduce(hcat, rows)) : nothing
    return r, Jm, nexcl
end
c_eta(ctx) = ctx.c.eta_obs

"""Levenberg-Marquardt on the free parameters; log h clamped to `hb`, log s to [-2, 2]."""
function lm_fit(ctx, D, spec, hb, io; θ0 = [0.0, 0.0], maxit = envi("KRAKEN_DIEID_FIT_MAXIT", 25))
    θ = copy(θ0)
    res = residuals(ctx, D, θ, spec)
    res === nothing && error("fit $(spec.name): start point failed")
    r, J, nexcl = res
    Φ = dot(r, r) / 2; μ = 1e-3; converged = false; it = 0
    row(io, spec.name, 0, θ[1], θ[2], Φ, μ, true, nexcl)
    for outer it in 1:maxit
        Jf = J[:, spec.free]; A = Jf' * Jf; g = Jf' * r
        norm(g) <= 1e-12 * max(1.0, Φ) && (converged = true; break)
        d = max.(diag(A), 1e-12 * max(maximum(diag(A)), 1e-300))
        δ = -((A + μ * Diagonal(d)) \ g)
        θt = copy(θ); θt[spec.free] .+= δ
        θt[1] = clamp(θt[1], -2.0, 2.0); θt[2] = clamp(θt[2], hb[1], hb[2])
        rt = residuals(ctx, D, θt, spec)
        Φt = rt === nothing ? Inf : dot(rt[1], rt[1]) / 2
        accepted = Φt <= Φ
        row(io, spec.name, it, θt[1], θt[2], Φt, μ, accepted, rt === nothing ? -1 : rt[3])
        if accepted
            small = norm(θt - θ) < 1e-9 || (Φ - Φt) <= 1e-13 * max(Φ, 1.0)
            θ = θt; r, J, nexcl = rt; Φ = Φt; μ = max(μ / 3, 1e-12)
            small && (converged = true; break)
        else
            μ *= 4
            μ > 1e10 && break
        end
    end
    return (; θ, r, J, nexcl, Φ, converged, iterations = it)
end

function hessian_summary(f, spec, D)
    H = f.J' * f.J
    E = eigen(Symmetric(H)); λ = E.values; V = E.vectors
    for a in 1:2
        V[2, a] < 0 && (V[:, a] .*= -1)          # sign convention: positive log h component
    end
    ratio = λ[1] / λ[2]
    cov = ratio > 1e-13 ? inv(H) : fill(Inf, 2, 2)
    weak = V[:, 1]
    d = Dict{String,Any}(
        "free" => spec.free, "dp_speed_indices" => spec.dp, "profile_speed_indices" => spec.prof,
        "n_residuals" => length(f.r), "n_excluded_profile_points" => f.nexcl,
        "converged" => f.converged, "iterations" => f.iterations,
        "logs_hat" => f.θ[1], "logh_hat" => f.θ[2], "s_hat" => exp(f.θ[1]), "h_over_h0_hat" => exp(f.θ[2]),
        "logs_truth" => D.θt[1], "logh_truth" => D.θt[2], "Phi_hat" => f.Φ,
        "H" => [H[1, :], H[2, :]], "eigenvalues" => λ, "eigvec_weak" => weak, "eigvec_stiff" => V[:, 2],
        "eig_ratio_min_over_max" => ratio,
        "classification" => ratio <= 1e-10 ? "undetermined_to_roundoff" : "determined_local",
        "sigma_weak_direction" => λ[1] > 0 ? 1 / sqrt(λ[1]) : Inf,
        "sigma_stiff_direction" => 1 / sqrt(λ[2]),
        "sigma_conditional_logh" => 1 / sqrt(H[2, 2]), "sigma_conditional_logs" => 1 / sqrt(H[1, 1]),
        "sigma_marginal_logs" => sqrt(max(cov[1, 1], 0.0)), "sigma_marginal_logh" => sqrt(max(cov[2, 2], 0.0)),
        "corr_marginal" => isfinite(cov[1, 2]) ? cov[1, 2] / sqrt(cov[1, 1] * cov[2, 2]) : NaN,
        # valley: log s - m log h = const; with log s horizontal its slope is 1/m
        "valley_m" => weak[1] / weak[2], "valley_slope_logh_per_logs" => weak[2] / weak[1])
    return d
end

function run_fit(ctx, D, out)
    c = ctx.c
    hb = if c.geom === :land && envi("KRAKEN_DIEID_FIT_FREEZE", 1) == 1
        lo, hi = topology_window(c); (lo + 2e-3, hi - 2e-3)
    else
        (-0.08, 0.08)
    end
    io = csvio(joinpath(out, "fit_iterations.csv"), ["fit", "iteration", "logs", "logh", "Phi", "mu", "accepted",
                                                     "n_excluded"])
    summary = Dict{String,Any}("logh_bounds" => collect(hb), "speeds_mm_s" => c.speeds,
        "wi_out" => [wi_out(c, U) for U in c.speeds], "wi_powerlaw_threshold" => c.wi_pl,
        "m_exponent_truth" => [-D.ddp[k, 2] / D.ddp[k, 1] for k in eachindex(c.speeds)],
        "G" => c.G, "geometry" => string(c.geom), "conv" => c.conv)
    # (i) is a conditional statement (s frozen at its true value): its nonlinear
    # profile along log h at log s = 0, not an ellipse in the plane (R6)
    cio = csvio(joinpath(out, "conditional.csv"), ["logh", "h_over_h0", "phi_dp", "phi_dp_profile", "phi_dp_nf",
                                                   "phi_dp_profile_nf", "n_excluded", "failed"])
    for lh in range(hb[1], hb[2]; length = envi("KRAKEN_DIEID_COND_N", 21))
        es = [evaluate(ctx, [0.0, lh], k) for k in eachindex(c.speeds)]
        if any(isnothing, es)
            row(cio, lh, exp(lh), NaN, NaN, NaN, NaN, -1, true); continue
        end
        p = phi_parts(c, D, [e.dp for e in es], [e.prof for e in es], [e.inside for e in es])
        row(cio, lh, exp(lh), p.dp_all, p.dp_all + p.profile, p.dp_all_nf, p.dp_all_nf + p.profile_nf,
            p.n_excluded, false)
    end
    close(cio)
    for spec in fit_specs(c)
        t0 = time()
        f = lm_fit(ctx, D, spec, hb, io)
        d = hessian_summary(f, spec, D)
        nf = residuals(ctx, D, f.θ, spec; J = false, noiseless = true)
        d["Phi_hat_noiseless_data"] = nf === nothing ? NaN : dot(nf[1], nf[1]) / 2
        d["seconds"] = time() - t0
        summary[spec.name] = d
        @info "fit" spec.name logs = f.θ[1] logh = f.θ[2] Phi = f.Φ eig = d["eigenvalues"] m = d["valley_m"]
        open(joinpath(out, "fit_summary.toml"), "w") do fio
            TOML.print(fio, summary; sorted = true)
        end
    end
    close(io)
    summary["counters"] = counters(ctx)
    open(joinpath(out, "fit_summary.toml"), "w") do fio
        TOML.print(fio, summary; sorted = true)
    end
    return summary
end

# ------------------------------------------------------------------ contour (R3)
function phi_parts(c, D, dps, profs, insides)
    nk = length(c.speeds); all = 1:nk
    pl = [k for k in all if wi_out(c, c.speeds[k]) >= c.wi_pl]
    dpphi(ks, obs) = sum(((dps[k] - obs[k]) / D.sig_dp[k])^2 for k in ks; init = 0.0) / 2
    nexcl = 0; pp = 0.0; ppn = 0.0
    for k in all, m in eachindex(c.eta_obs)
        D.inside[m, k] || continue
        insides[k][m] || (nexcl += 1; continue)
        pp += ((profs[k][m] - D.u_obs[m, k]) / D.sig_u[k])^2 / 2
        ppn += ((profs[k][m] - D.u_true[m, k]) / D.sig_u[k])^2 / 2
    end
    return (dp_all = dpphi(all, D.dp_obs), dp_powerlaw = dpphi(pl, D.dp_obs), dp_single = dpphi([nk], D.dp_obs),
            profile = pp, dp_all_nf = dpphi(all, D.dp_true), dp_powerlaw_nf = dpphi(pl, D.dp_true),
            dp_single_nf = dpphi([nk], D.dp_true), profile_nf = ppn, n_excluded = nexcl)
end

function run_contour(ctx, D, out)
    c = ctx.c; nk = length(c.speeds)
    sl = envv("KRAKEN_DIEID_CONTOUR_LOGS", "-0.3,0.2"); hl = envv("KRAKEN_DIEID_CONTOUR_LOGH", "-0.055,0.055")
    if c.geom === :land
        lo, hi = topology_window(c)
        (hl[1] < lo || hl[2] > hi) && @warn "contour log h range clipped to the frozen-topology window" lo hi
        hl = [max(hl[1], lo + 1e-3), min(hl[2], hi - 1e-3)]
    end
    ls_g = collect(range(sl[1], sl[2]; length = envi("KRAKEN_DIEID_CONTOUR_NS", 21)))
    lh_g = collect(range(hl[1], hl[2]; length = envi("KRAKEN_DIEID_CONTOUR_NH", 21)))
    full = envs("KRAKEN_DIEID_CONTOUR_FULL", "auto")
    scaled = !c.conv && full != "1"
    base = Dict{Tuple{Int,Int},Any}()
    if scaled
        for (ih, lh) in enumerate(lh_g), k in 1:nk
            base[(ih, k)] = evaluate(ctx, [0.0, lh], k)
        end
        sio = csvio(joinpath(out, "contour_scaling.csv"), ["logs", "logh", "speed_mm_s", "dp_full", "dp_scaled",
                                                          "dp_rel_err", "profile_err_inf_over_umax"])
        worst = 0.0
        for (ls, ih) in ((ls_g[1], 1), (ls_g[end], length(lh_g)), (ls_g[1], cld(length(lh_g), 2))), k in (1, nk)
            e = evaluate(ctx, [ls, lh_g[ih]], k); b = base[(ih, k)]
            (e === nothing || b === nothing) && continue
            rel = abs(e.dp - exp(ls) * b.dp) / abs(e.dp)
            perr = maximum(abs, e.prof .- b.prof) / maximum(abs, b.prof)
            worst = max(worst, rel, perr)
            row(sio, ls, lh_g[ih], c.speeds[k], e.dp, exp(ls) * b.dp, rel, perr)
        end
        close(sio)
        @info "contour s-scaling check" worst
        if worst > 1e-8
            full == "auto" || error("s-scaling check failed ($worst) and KRAKEN_DIEID_CONTOUR_FULL=0")
            @warn "s-scaling check failed, solving every grid point" worst
            scaled = false
        end
    end
    io = csvio(joinpath(out, "contour.csv"), ["logs", "logh", "phi_dp_all", "phi_dp_powerlaw", "phi_dp_single",
        "phi_profile", "phi_dp_all_nf", "phi_dp_powerlaw_nf", "phi_dp_single_nf", "phi_profile_nf", "n_excluded",
        "failed"])
    for (ih, lh) in enumerate(lh_g), ls in ls_g
        dps = zeros(nk); profs = Vector{Vector{Float64}}(undef, nk); ins = Vector{BitVector}(undef, nk)
        failed = false
        for k in 1:nk
            e = scaled ? base[(ih, k)] : evaluate(ctx, [ls, lh], k)
            if e === nothing
                failed = true; break
            end
            dps[k] = scaled ? exp(ls) * e.dp : e.dp; profs[k] = e.prof; ins[k] = e.inside
        end
        if failed
            row(io, ls, lh, fill(NaN, 8)..., -1, true); continue
        end
        p = phi_parts(c, D, dps, profs, ins)
        row(io, ls, lh, p.dp_all, p.dp_powerlaw, p.dp_single, p.profile, p.dp_all_nf, p.dp_powerlaw_nf,
            p.dp_single_nf, p.profile_nf, p.n_excluded, false)
    end
    close(io)
    return Dict{String,Any}("scaled" => scaled, "logs_range" => sl, "logh_range" => hl, "counters" => counters(ctx))
end

# ------------------------------------------------------------------ sweep (R1)
function run_sweep(out)
    geoms = Symbol.(split(envs("KRAKEN_DIEID_SWEEP_GEOMS", "land,taper"), ","))
    speeds = envv("KRAKEN_DIEID_SWEEP_SPEEDS", "0.03,1,12")
    rng = envv("KRAKEN_DIEID_SWEEP_RANGE", "0.9,1.1")
    hoff = envf("KRAKEN_DIEID_HOFF", 0.03)
    lhs = sort(unique(vcat(collect(range(log(rng[1]), log(rng[2]); length = envi("KRAKEN_DIEID_SWEEP_N", 41))),
                           0.0, log1p(hoff))))
    io = csvio(joinpath(out, "sweep.csv"), ["geom", "G", "h_over_h0", "logh", "topology_id", "n_solid", "n_cut",
        "speed_mm_s", "wi_out", "converged", "newton_its", "dp_lat", "dp_pa"])
    iop = csvio(joinpath(out, "sweep_profile.csv"), ["geom", "h_over_h0", "speed_mm_s", "m", "eta", "inside", "u_lat"])
    info = Dict{String,Any}()
    for geom in geoms
        c = die_config(; geom, speeds); ctx = Ctx(c)
        ids = Dict{UInt,Int}()
        for lh in lhs
            topo = try
                topology(c, lh)
            catch err
                @warn "geometry rejected" geom h_over_h0 = exp(lh) exception = err
                nothing
            end
            if topo === nothing
                for U in c.speeds
                    row(io, geom, c.G, exp(lh), lh, -1, -1, -1, U, wi_out(c, U), false, -1, NaN, NaN)
                end
                continue
            end
            key, ib = topo
            id = get!(ids, key, length(ids) + 1)
            ns = count(==(FV_CELL_SOLID), Array(ib.tag)); ncut = count(>(0), Array(ib.qcut))
            for k in eachindex(c.speeds)
                e = try
                    evaluate(ctx, [0.0, lh], k)
                catch err
                    @warn "sweep point failed" geom h_over_h0 = exp(lh) exception = err
                    nothing
                end
                U = c.speeds[k]
                if e === nothing
                    row(io, geom, c.G, exp(lh), lh, id, ns, ncut, U, wi_out(c, U), false, -1, NaN, NaN); continue
                end
                row(io, geom, c.G, exp(lh), lh, id, ns, ncut, U, wi_out(c, U), true, e.its, e.dp, dp_pascal(c, U, e.dp))
                for m in eachindex(c.eta_obs)
                    row(iop, geom, exp(lh), U, m, c.eta_obs[m], e.inside[m], e.prof[m])
                end
            end
        end
        info[string(geom)] = merge(counters(ctx), Dict{String,Any}("topologies" => length(ids)))
        reclaim()
    end
    close(io); close(iop)
    return info
end

# ------------------------------------------------------------------ gradient check (R1)
relerr(a, b, ref) = abs(a - b) / max(abs(b), 1e-6 * abs(ref))

function run_gradcheck(out)
    geoms = Symbol.(split(envs("KRAKEN_DIEID_GRAD_GEOMS", "land,taper"), ","))
    speeds = envv("KRAKEN_DIEID_GRAD_SPEEDS", "0.03,1,12")
    steps = envv("KRAKEN_DIEID_GRAD_STEPS", "1e-1,3e-2,1e-2,3e-3,1e-3,1e-4,1e-5,1e-6")
    hoff = envf("KRAKEN_DIEID_HOFF", 0.03)
    points = (("drawing", 0.0), ("truth", log1p(hoff)))
    io = csvio(joinpath(out, "gradcheck.csv"), ["geom", "point", "speed_mm_s", "param", "quantity", "step",
        "topology_fixed", "adjoint", "tangent", "fd", "err_adjoint_fd", "err_tangent_fd", "err_adjoint_tangent",
        "residual_inf"])
    info = Dict{String,Any}()
    for geom in geoms
        c = die_config(; geom, speeds); ctx = Ctx(c)
        mc = argmin(abs.(c.eta_obs))
        for (pname, lh) in points, k in eachindex(c.speeds)
            θ = [0.0, lh]
            sol = solve!(ctx, θ, k)
            sol === nothing && (@warn "gradcheck base solve failed" geom pname k; continue)
            ob = observe(ctx, sol); tn = tangents(ctx, sol)
            adp, rinf = adjoint_dp(ctx, sol)
            me = findlast(m -> ob.inside[m], eachindex(c.eta_obs))     # outermost upper point inside
            apc = adjoint_profile(ctx, sol, mc); ape = adjoint_profile(ctx, sol, me)
            umax = maximum(abs, ob.prof[ob.inside])
            key0 = topology(c, lh)[1]
            U = c.speeds[k]
            for a in 1:2, δ in steps
                θp = copy(θ); θp[a] += δ; θm = copy(θ); θm[a] -= δ
                fixed = a == 1 || (topology(c, θp[2])[1] == key0 && topology(c, θm[2])[1] == key0)
                ep = evaluate(ctx, θp, k); em = evaluate(ctx, θm, k)
                (ep === nothing || em === nothing) && continue
                fdp = (ep.dp - em.dp) / (2δ)
                row(io, geom, pname, U, a, "dp", δ, fixed, adp[a], tn.ddp[a], fdp, relerr(adp[a], fdp, ob.dp),
                    relerr(tn.ddp[a], fdp, ob.dp), relerr(adp[a], tn.ddp[a], ob.dp), rinf)
                both = ob.inside .& ep.inside .& em.inside
                fdv = (ep.prof .- em.prof) ./ (2δ)
                tinf = maximum(abs, tn.dprof[both, a]); finf = maximum(abs, fdv[both])
                row(io, geom, pname, U, a, "profile_all", δ, fixed, NaN, tinf, finf, NaN,
                    maximum(abs, tn.dprof[both, a] .- fdv[both]) / max(tinf, 1e-6 * umax), NaN, rinf)
                for (q, m, adj) in (("profile_centre", mc, apc), ("profile_edge", me, ape))
                    both[m] || continue
                    row(io, geom, pname, U, a, q, δ, fixed, adj[a], tn.dprof[m, a], fdv[m],
                        relerr(adj[a], fdv[m], umax), relerr(tn.dprof[m, a], fdv[m], umax),
                        relerr(adj[a], tn.dprof[m, a], umax), rinf)
                end
            end
        end
        info[string(geom)] = counters(ctx)
        reclaim()
    end
    close(io)
    gradcheck_summary(out)
    return info
end

"""Per (geom, point, speed, param, quantity): best error over fixed-topology steps and the step range below 1e-6."""
function gradcheck_summary(out)
    lines = readlines(joinpath(out, "gradcheck.csv"))
    hdr = split(lines[1], ","); col(n) = findfirst(==(n), hdr)
    groups = Dict{NTuple{5,String},Vector{Vector{String}}}()
    for l in lines[2:end]
        f = split(l, ","); key = (f[col("geom")], f[col("point")], f[col("speed_mm_s")], f[col("param")], f[col("quantity")])
        push!(get!(groups, key, Vector{String}[]), String.(f))
    end
    io = csvio(joinpath(out, "gradcheck_summary.csv"), ["geom", "point", "speed_mm_s", "param", "quantity",
        "best_err_tangent_fd_fixed", "best_step_fixed", "min_step_ok", "max_step_ok", "err_adjoint_tangent",
        "n_steps_crossing", "best_err_tangent_fd_crossing"])
    for key in sort(collect(keys(groups)))
        rs = groups[key]
        step(r) = parse(Float64, r[col("step")]); err(r) = parse(Float64, r[col("err_tangent_fd")])
        fixed = filter(r -> r[col("topology_fixed")] == "1", rs); cross = filter(r -> r[col("topology_fixed")] != "1", rs)
        ok = filter(r -> err(r) <= 1e-6, fixed)
        best = isempty(fixed) ? nothing : fixed[argmin(err.(fixed))]
        row(io, key..., best === nothing ? NaN : err(best), best === nothing ? NaN : step(best),
            isempty(ok) ? NaN : minimum(step.(ok)), isempty(ok) ? NaN : maximum(step.(ok)),
            parse(Float64, rs[1][col("err_adjoint_tangent")]), length(cross),
            isempty(cross) ? NaN : minimum(err.(cross)))
    end
    close(io)
end

# ------------------------------------------------------------------ finer grid (R2) and inertia (R4)
function run_finegrid(out)
    grids = Int.(envv("KRAKEN_DIEID_FINE_GRIDS", "64,96"))
    hoff = envf("KRAKEN_DIEID_HOFF", 0.03); lt = log1p(hoff)
    io = csvio(joinpath(out, "finegrid.csv"), ["G", "speed_mm_s", "wi_out", "dp_draw_pa", "dp_truth_pa",
        "dp_rel_change", "profile_change_inf_over_umax", "profile_change_rms_over_umax", "sig_dp_rel",
        "sig_u_rel", "n_profile_inside"])
    iop = csvio(joinpath(out, "finegrid_profile.csv"), ["G", "speed_mm_s", "m", "eta", "u_draw", "u_truth"])
    info = Dict{String,Any}()
    for G in grids
        c = die_config(; G); ctx = Ctx(c)
        if c.geom === :land
            lo, hi = topology_window(c)
            hi <= lt && @warn "truth outside the frozen-topology window at this grid" G hi lt
        end
        for k in eachindex(c.speeds)
            ed = evaluate(ctx, [0.0, 0.0], k); et = evaluate(ctx, [0.0, lt], k)
            (ed === nothing || et === nothing) && continue
            U = c.speeds[k]; both = ed.inside .& et.inside
            umax = maximum(abs, et.prof[both]); d = et.prof[both] .- ed.prof[both]
            row(io, G, U, wi_out(c, U), dp_pascal(c, U, ed.dp), dp_pascal(c, U, et.dp), et.dp / ed.dp - 1,
                maximum(abs, d) / umax, sqrt(mean(abs2, d)) / umax, c.sig_dp, c.sig_u, count(both))
            for m in eachindex(c.eta_obs)
                row(iop, G, U, m, c.eta_obs[m], both[m] ? ed.prof[m] : NaN, both[m] ? et.prof[m] : NaN)
            end
        end
        info["G$G"] = counters(ctx)
        reclaim()
    end
    close(io); close(iop)
    if envi("KRAKEN_DIEID_INERTIA", 1) == 1
        G = first(grids)
        cs = die_config(; G, conv = false); ci = die_config(; G, conv = true)
        xs = Ctx(cs); xi = Ctx(ci)
        iio = csvio(joinpath(out, "inertia.csv"), ["speed_mm_s", "re_lattice", "re_phys_estimate", "dp_stokes_pa",
                                                   "dp_inertia_pa", "dp_rel_change", "profile_change_inf_over_umax"])
        for k in eachindex(cs.speeds)
            es = evaluate(xs, [0.0, lt], k); ei = evaluate(xi, [0.0, lt], k)
            (es === nothing || ei === nothing) && continue
            U = cs.speeds[k]; a = dp_pascal(cs, U, es.dp); b = dp_pascal(ci, U, ei.dp)
            # profiles in units of the inlet mean speed of each run
            pu = es.prof ./ cs.U_lat; pi = ei.prof ./ ci.U_lat; both = es.inside .& ei.inside
            row(iio, U, ci.U_lat * ci.H / ci.nu_ref, re_phys(cs, U), a, b, b / a - 1,
                maximum(abs, pu[both] .- pi[both]) / maximum(abs, pu[both]))
        end
        close(iio)
        info["inertia"] = counters(xi)
    end
    return info
end

# ------------------------------------------------------------------ main
function main(args = ARGS)
    spec = isempty(args) ? get(ENV, "KRAKEN_DIEID_MODE", "all") : args[1]
    modes = spec == "all" ? ["sweep", "gradcheck", "fit", "contour", "finegrid"] : String.(split(spec, ","))
    out = get(ENV, "KRAKEN_DIEID_OUT", joinpath(pwd(), "die_gap_eta_out")); mkpath(out)
    c = die_config()
    run = Dict{String,Any}("backend" => BACKEND, "julia" => string(VERSION), "modes" => modes,
        "commit" => get(ENV, "KRAKEN_DIEID_COMMIT", "unknown"),
        "config" => Dict{String,Any}(string(k) => (v isa Symbol ? string(v) : v) for (k, v) in pairs(c)),
        "env" => Dict{String,Any}(k => v for (k, v) in ENV if startswith(k, "KRAKEN_DIEID_")))
    BACKEND == "cuda" && (run["device"] = CUDA.name(CUDA.device()))
    wrun() = open(io -> TOML.print(io, run; sorted = true), joinpath(out, "run.toml"), "w")
    wrun()
    ctx = nothing; D = nothing
    getdata() = (ctx === nothing && (ctx = Ctx(c)); D === nothing && (D = make_data(ctx, out)); (ctx, D))
    failures = 0
    for mode in modes
        t0 = time(); rc = "ok"
        try
            r = if mode == "sweep"
                run_sweep(out)
            elseif mode == "gradcheck"
                run_gradcheck(out)
            elseif mode == "fit"
                x, d = getdata(); run_fit(x, d, out)
            elseif mode == "contour"
                x, d = getdata(); run_contour(x, d, out)
            elseif mode == "finegrid"
                run_finegrid(out)
            else
                error("unknown mode $mode")
            end
            run[mode] = r
        catch err
            failures += 1; rc = "FAIL"
            @error "mode failed" mode exception = (err, catch_backtrace())
        end
        t = time() - t0
        run["seconds_$mode"] = t
        open(io -> println(io, "$mode $rc t=$(round(Int, t))s"), joinpath(out, "status_modes.txt"), "a")
        wrun()
    end
    return failures
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    exit(DieGapEta.main() == 0 ? 0 : 1)
end
