#!/usr/bin/env julia
# Docs example "Wall slip length fitted from a velocity profile"
# (docs/src/examples/fv_slip_length_fit.md): the Navier slip length of one wall
# of a channel is fitted to a few noisy points of the velocity profile.
# Illustration, not a validation result. CPU only, Float64, small grid.
#
# Case. 2D steady finite-volume channel of height H = 1, Nx × Ny = 4 × SL_NY
# cells (h = 1/SL_NY), periodic along x (W, E), walls at y = 0 (S) and y = 1
# (N), uniform body force G along x (SL_FORCE), Newtonian viscosity ν (SL_NU).
# Navier slip on the sides listed in SL_SIDES (default "S": the bottom wall
# slips, the top wall does not): slip velocity s = b τ_w, slip length
# ℓ = b ν (FVNavierSlip(b), mobility b; density 1). The flow is fully developed
# (u depends on y only), so the inertial term vanishes: Stokes residual
# (conv = false). Steady Newton solve (fv_newton!), CPU direct solver.
# Same set-up as test/analytical/incns_fv_slip_helpers.jl (_sl_channel) and
# test/analytical/incns_fv_slip_derivatives.jl ("adjoint, plane channel flow
# rate"), with the slip on one wall only.
#
# Truth and data. Truth ℓ = SL_ELL. Data = u at SL_NOBS cell centres across the
# channel (column i = 1), plus Gaussian noise of standard deviation
# SL_NOISE × max u, seed SL_SEED. Same solver and grid for truth and fit
# (synthetic data). Exact profile for slip on S only (for the CSV):
# u = G/(2ν) (−y² + c1 y + ℓ c1), c1 = H²/(H + ℓ).
#
# Unknown. x = ln b (so b stays positive); start ℓ = SL_ELL_START.
#
# Misfit. FVStateObs on a LineProfile of u, scaled by 1/σ:
# J = 1/2 Σ_k ((u_k − d_k)/σ)², so 2J/N ≈ 1 when the fit reaches the noise.
#
# Gradient. fv_steady_gradient with FVProblemMap(fv_with_slip_parameters, 1)
# (discrete adjoint: one transposed linear solve on the converged flow), times b
# for the chain rule to x = ln b. SL_GRAD_CHECK=1 (default) compares it at the
# start with a central finite difference (GRADCHECK line).
#
# Optimiser. gc_bfgs (benchmarks/validation/gnf_calibration/bfgs.jl), step
# capped at 0.5 in ln b. A failed Newton solve returns Inf.
#
# Scan. SL_SCAN (41) values of ℓ between ℓ_true/20 and 5 ℓ_true, misfit at
# each (for the figure; the fit does not use it).
#
# Output (SL_OUT, default <this folder>/output):
#   fv_slip_fit_iterations.csv  iter, J, misfit_per_obs, grad_inf, step_inf,
#                               alpha, backtracks, ell
#   fv_slip_fit_profile.csv     y, u_exact, u_true, u_start, u_fit
#   fv_slip_fit_data.csv        y, u_data, sigma
#   fv_slip_fit_scan.csv        ell, misfit_per_obs
#   fv_slip_fit_summary.toml    case, truth, fit, gradient check, timings
#   Figure: plot_fv_slip_fit.py (Python, krakendark) reads these files.
#
# Environment (defaults in brackets):
#   SL_NY (64)  SL_NU (0.1)  SL_FORCE (1.0)  SL_ELL (0.08)  SL_ELL_START (0.005)
#   SL_SIDES ("S")  SL_NOBS (16)  SL_NOISE (0.01)  SL_SEED (1)  SL_ITERS (50)
#   SL_SCAN (41)  SL_ATOL (1e-13)  SL_GRAD_CHECK (1)  SL_OUT

using KrakeNN, LinearAlgebra, Printf, Random, TOML
const SL_REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
isdefined(@__MODULE__, :gc_bfgs) ||
    include(joinpath(SL_REPO, "benchmarks", "validation", "gnf_calibration", "bfgs.jl"))

sl_int(name, d) = parse(Int, get(ENV, name, string(d)))
sl_float(name, d) = parse(Float64, get(ENV, name, string(d)))

const SL_NX = 4

sl_problem(Ny, ν, G, b, sides) =
    fv_steady_problem(SL_NX, Ny; h = 1 / Ny, nu = ν, conv = false,
                      bc = (W = :periodic, E = :periodic, S = :wall, N = :wall),
                      source = (x, y) -> (G, 0.0, 0.0),
                      slip = FVSlipWalls(FVNavierSlip(b); sides))

sl_accepted(st, atol) = st.converged || (st.stagnated && !isempty(st.inf) && last(st.inf) <= 100atol)

"Newton in place from the warm state, then from rest. Returns ok; U unchanged on failure."
function sl_newton!(s, U, atol)
    U0 = copy(U)
    for start in (:warm, :rest)
        start === :warm ? copyto!(U, U0) : fill!(U, 0)
        st = try
            fv_newton!(s, U; atol, rtol = 0.0, maxit = 30)
        catch e
            e isa InterruptException && rethrow()
            println("   [newton] ", first(sprint(showerror, e), 200))
            nothing
        end
        st !== nothing && sl_accepted(st, atol) && all(isfinite, U) && return true
    end
    copyto!(U, U0)
    return false
end

sl_ucol(prob, U) = vec(fv_fields(prob, Vector{Float64}(U))[1][1, :])

mutable struct SLFit
    s::Any
    map::FVProblemMap
    obs::FVStateObs
    U::Vector{Float64}
    Uacc::Vector{Float64}
    xlast::Vector{Float64}
    oklast::Bool
    atol::Float64
    n_eval::Int
    n_fail::Int
    n_grad::Int
    t_newton::Float64
    t_grad::Float64
end

"Misfit at x = [ln b] (Inf on a failed Newton solve); leaves F.U converged at x."
function sl_fval!(F, x)
    F.n_eval += 1
    F.xlast = copy(x); F.oklast = false
    all(isfinite, x) || return Inf
    fv_set_params!(F.s, F.map, [exp(x[1])])
    copyto!(F.U, F.Uacc)
    t = @elapsed ok = sl_newton!(F.s, F.U, F.atol)
    F.t_newton += t
    if !ok
        F.n_fail += 1
        return Inf
    end
    J = fv_objective(F.obs, F.U, F.s.prob)
    F.oklast = isfinite(J)
    return J
end

"Adjoint gradient of the misfit with respect to x = ln b."
function sl_fgrad!(F, x)
    (F.oklast && F.xlast == x) || (isfinite(sl_fval!(F, x)) || error("gradient requested at a failed point"))
    b = exp(x[1])
    t = @elapsed r = fv_steady_gradient(F.s, F.U, [b], F.obs; params = F.map)
    F.t_grad += t; F.n_grad += 1
    return [b * r.grad[1]]                    # dJ/d(ln b) = b dJ/db
end

function sl_csv(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join([x isa AbstractFloat ? @sprintf("%.10g", x) : string(x) for x in r], ","))
        end
    end
end

function sl_main()
    t_all = time()
    out = abspath(get(ENV, "SL_OUT", joinpath(@__DIR__, "output")))
    mkpath(out)
    Ny = sl_int("SL_NY", 64)
    ν = sl_float("SL_NU", 0.1)
    G = sl_float("SL_FORCE", 1.0)
    ℓt = sl_float("SL_ELL", 0.08)
    ℓs = sl_float("SL_ELL_START", 0.005)
    sides = Tuple(Symbol.(split(get(ENV, "SL_SIDES", "S"), ',')))
    nobs_req = sl_int("SL_NOBS", 16)
    noise = sl_float("SL_NOISE", 0.01)
    niter = sl_int("SL_ITERS", 50)
    atol = sl_float("SL_ATOL", 1e-13)
    h = 1 / Ny
    yc = ((1:Ny) .- 0.5) .* h
    @printf("fv_slip_fit: grid %d x %d (h = 1/%d), nu %.3g, body force %.3g, slip sides %s, true slip length %.4g, %d data points, noise %.3g x max u, max iterations %d, julia %s\n",
            SL_NX, Ny, Ny, ν, G, join(string.(sides), ","), ℓt, nobs_req, noise, niter, VERSION)
    flush(stdout)

    # ---------------------------------------------------------------- truth
    pt = sl_problem(Ny, ν, G, ℓt / ν, sides)
    stt = fv_newton_solver(pt)
    Ut = zeros(fv_nunknowns(pt))
    t_truth = @elapsed ok = sl_newton!(stt, Ut, atol)
    ok || error("truth solve did not converge")
    ut = sl_ucol(pt, Ut)
    c1 = 1 / (1 + ℓt)                          # H = 1
    uex = [G / (2ν) * (-y^2 + c1 * y + ℓt * c1) for y in yc]
    @printf("   truth: %.2f s, max u %.4f, u in the first cell %.4f, max |u - exact (slip on S only)| %.2e\n",
            t_truth, maximum(ut), ut[1], maximum(abs.(ut .- uex)))
    flush(stdout)

    # ---------------------------------------------------------------- data
    rng = MersenneTwister(sl_int("SL_SEED", 1))
    jobs = unique(round.(Int, range(3, Ny - 2; length = nobs_req)))
    nobs = length(jobs)
    σ = noise * maximum(ut)
    data = ut[jobs] .+ σ .* randn(rng, nobs)

    # ---------------------------------------------------------------- fit set-up
    p = sl_problem(Ny, ν, G, ℓs / ν, sides)
    s = fv_newton_solver(p)
    map = FVProblemMap(fv_with_slip_parameters, 1)
    obs = FVStateObs(p, LineProfile(:u, [(1, j) for j in jobs]), data ./ σ; scale = 1 / σ)
    F = SLFit(s, map, obs, zeros(fv_nunknowns(p)), zeros(fv_nunknowns(p)), Float64[], false, atol,
              0, 0, 0, 0.0, 0.0)
    x0 = [log(ℓs / ν)]
    J0 = sl_fval!(F, x0)
    isfinite(J0) || error("start solve did not converge")
    F.Uacc .= F.U
    ustart = sl_ucol(p, F.U)
    @printf("   start slip length %.4g, misfit 2J/N %.4e\n", ℓs, 2J0 / nobs)
    flush(stdout)

    gcheck = Dict{String,Any}()
    if get(ENV, "SL_GRAD_CHECK", "1") == "1"
        ga = sl_fgrad!(F, x0)[1]
        δ = 1e-4
        Jp = sl_fval!(F, x0 .+ δ)
        Jm = sl_fval!(F, x0 .- δ)
        fd = (Jp - Jm) / (2δ)
        rel = abs(fd - ga) / max(abs(ga), eps(Float64))
        @printf("GRADCHECK d misfit / d ln b: adjoint % .8e  finite differences % .8e  rel.diff %.2e\n", ga, fd, rel)
        flush(stdout)
        gcheck = Dict{String,Any}("rel_diff" => [rel], "step" => δ, "directions" => 1)
        sl_fval!(F, x0)
    end

    # ---------------------------------------------------------------- fit
    rows = Vector{Vector{Any}}()
    t_fit = time()
    cb = rec -> begin
        F.Uacc .= F.U
        α = isnan(rec.alpha) ? 0.0 : rec.alpha
        ℓ = exp(rec.x[1]) * ν
        push!(rows, Any[rec.iter, rec.f, 2rec.f / nobs, rec.gnorm, rec.step, α, rec.backtracks, ℓ])
        @printf("ITER %3d  misfit 2J/N %.4e  slip length %.6g  |g|inf %.3e  step %.3e  bt %d  t %.1f s\n",
                rec.iter, 2rec.f / nobs, ℓ, rec.gnorm, rec.step, rec.backtracks, time() - t_fit)
        flush(stdout)
    end
    res = gc_bfgs(x -> sl_fval!(F, x), x -> sl_fgrad!(F, x), copy(x0); maxiter = niter, gtol_rel = 1e-8,
                  ftol = 1e-12, xtol = 1e-10, max_step = 0.5, callback = cb)
    t_fitall = time() - t_fit
    Jf = sl_fval!(F, res.x)
    isfinite(Jf) || error("final solve failed")
    ufit = sl_ucol(p, F.U)
    ℓf = exp(res.x[1]) * ν
    @printf("SUMMARY stop %s after %d iterations, misfit 2J/N %.4e, slip length %.6g (true %.6g, rel.err %+.3e)\n",
            res.stop, res.iterations, 2Jf / nobs, ℓf, ℓt, ℓf / ℓt - 1)
    @printf("SUMMARY evals %d (Newton failed %d), gradients %d\n", F.n_eval, F.n_fail, F.n_grad)
    @printf("TIMINGS fit %.1f s: newton %.1f s, gradient %.1f s\n", t_fitall, F.t_newton, F.t_grad)
    flush(stdout)

    # ---------------------------------------------------------------- scan (figure only)
    nscan = sl_int("SL_SCAN", 41)
    scan = Vector{Vector{Any}}()
    if nscan > 0
        for ℓ in exp.(range(log(ℓt / 20), log(5ℓt); length = nscan))
            J = sl_fval!(F, [log(ℓ / ν)])
            push!(scan, Any[ℓ, 2J / nobs])
        end
        @printf("   scan: %d slip lengths, smallest misfit 2J/N %.4e at %.4g\n", nscan,
                minimum(r[2] for r in scan), scan[argmin([r[2] for r in scan])][1])
    end

    # ---------------------------------------------------------------- output
    sl_csv(joinpath(out, "fv_slip_fit_iterations.csv"),
           ["iter", "J", "misfit_per_obs", "grad_inf", "step_inf", "alpha", "backtracks", "ell"], rows)
    sl_csv(joinpath(out, "fv_slip_fit_profile.csv"), ["y", "u_exact", "u_true", "u_start", "u_fit"],
           [Any[yc[j], uex[j], ut[j], ustart[j], ufit[j]] for j in 1:Ny])
    sl_csv(joinpath(out, "fv_slip_fit_data.csv"), ["y", "u_data", "sigma"],
           [Any[yc[j], data[k], σ] for (k, j) in enumerate(jobs)])
    sl_csv(joinpath(out, "fv_slip_fit_scan.csv"), ["ell", "misfit_per_obs"], scan)
    summary = Dict{String,Any}(
        "case" => Dict{String,Any}("Nx" => SL_NX, "Ny" => Ny, "h" => h, "nu" => ν, "body_force" => G,
                                   "slip_sides" => string.(collect(sides)), "n_obs" => nobs,
                                   "noise_sigma" => σ, "noise_rel" => noise, "seed" => sl_int("SL_SEED", 1),
                                   "u_max" => maximum(ut), "u_slip_true" => ut[1]),
        "truth" => Dict{String,Any}("ell" => ℓt, "b" => ℓt / ν),
        "fit" => Dict{String,Any}("optimizer" => "BFGS (gc_bfgs) on ln b", "stop" => string(res.stop),
                                  "iterations" => res.iterations, "ell_start" => ℓs, "ell" => ℓf,
                                  "ell_rel_err" => ℓf / ℓt - 1, "misfit_start" => 2J0 / nobs,
                                  "misfit_final" => 2Jf / nobs, "n_eval" => F.n_eval, "n_fail" => F.n_fail,
                                  "n_grad" => F.n_grad),
        "timings" => Dict{String,Any}("truth" => t_truth, "fit" => t_fitall, "newton" => F.t_newton,
                                      "gradient" => F.t_grad, "wall_total" => time() - t_all),
        "julia" => string(VERSION))
    isempty(gcheck) || (summary["grad_check"] = gcheck)
    open(io -> TOML.print(io, summary; sorted = true), joinpath(out, "fv_slip_fit_summary.toml"), "w")
    @printf("TIMINGS wall total %.1f s\n", time() - t_all)
    println("outputs in ", out)
    println("PASS fv_slip_fit")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(sl_main())
end
