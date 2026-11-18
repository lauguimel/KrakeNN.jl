#!/usr/bin/env julia
# Docs example "Viscosity law fitted in a 2D channel" (docs/src/examples/
# fv_channel_viscosity_fit.md): a small neural network learns a viscosity law
# from a few noisy points of a velocity profile. Illustration, not a validation
# result. CPU only, Float64, small grid.
#
# Case. 2D steady finite-volume channel of height H = 1, Nx × Ny = 4 × FC_NY
# cells (h = 1/FC_NY), periodic along x (W, E), no-slip walls at y = 0 and
# y = 1 (S, N), uniform body force G along x (FC_FORCE). The flow is fully
# developed (u depends on y only), so the inertial term vanishes: Stokes
# residual (conv = false). Steady Newton solve (fv_newton!), CPU direct solver.
#
# Truth and data. Truth = Carreau–Yasuda law FC_TRUTH (in FVLawViscosity
# through ClassicalLaw, same shear-rate regularisation eps as the fit). Data =
# u at FC_NOBS cell centres across the channel (column i = 1), plus Gaussian
# noise of standard deviation FC_NOISE × max u, fixed seed FC_SEED. Same solver
# and grid for truth and fit (synthetic data, inverse crime accepted for an
# illustration).
#
# Unknown. The weights of DenseNet(1, (FC_H,); activation = :tanh,
# output = :exp, scale = (γ_ref,)): ν(γ̇) = exp(network(γ̇ / γ_ref)), one input
# (the shear rate), positive by construction. γ_ref = 6 Ū / H, Ū = mean of the
# measured velocities (the Newtonian wall shear rate of the measured flow), so
# the input stays of order one; no truth value is used. Start: small random
# weights (law_init) and output bias ln ν_start, i.e. a Newtonian law
# ν_start = FC_NU_START × η0 (twice the true low-shear viscosity by default).
# Why DenseNet and not LearnedViscosity: test/analytical/lbm_law_test.jl
# (b, d) runs this exact set-up (one-input DenseNet in FVLawViscosity,
# periodic channel, body force, fv_newton!, fv_steady_gradient with
# FVLawParameters); test/analytical/incns_fv_densenet_test.jl checks the 2D FV
# weight gradient against central differences. LearnedViscosity is tested in
# 2D FV only with two inputs (shear rate + a cell field).
#
# Misfit. FVStateObs on a LineProfile of u, scaled by 1/σ:
# J = 1/2 Σ_k ((u_k − d_k)/σ)², so 2J/N ≈ 1 when the fit reaches the noise.
#
# Gradient. fv_steady_gradient (discrete adjoint: one transposed linear solve
# on the converged flow per gradient, all weights at once). FC_GRAD_CHECK=1
# (default) compares it at the start with central finite differences along
# three random directions (GRADCHECK lines); the fit itself uses the adjoint.
#
# Optimiser. gc_bfgs (benchmarks/validation/gnf_calibration/bfgs.jl, the BFGS
# of the other FV fits: Armijo backtracking, step capped at FC_MAX_STEP per
# weight). A law that leaves [1e-3, 1e3] × ν_start on the shear rates
# 0..3 γ_ref, or a failed Newton solve, returns Inf: the line search shortens
# the step. Each solve is warm-started from the last accepted state.
#
# Output (FC_OUT, default <this folder>/output):
#   fv_channel_fit_iterations.csv  iter, J, misfit_per_obs (2J/N), grad_inf,
#                                  step_inf, alpha, backtracks, law_err_max,
#                                  law_err_rms, nu_s1..nu_s5 (fitted ν at the 5
#                                  sample shear rates listed in the summary)
#   fv_channel_fit_law.csv         gamma, nu_true, nu_start, nu_fit, in_flow
#                                  (1 inside the band of shear rates of the flow)
#   fv_channel_fit_profile.csv     y, u_true, u_start, u_fit (cell centres)
#   fv_channel_fit_data.csv        y, u_data, sigma
#   fv_channel_fit_summary.toml    case, band, stop reason, final misfit, law
#                                  errors, gradient check, timings
#   Figure: plot_fv_channel_fit.py (Python, krakendark) reads these files.
#
# Environment (defaults in brackets):
#   FC_NY (64)  FC_FORCE (1.0)  FC_NOBS (16)  FC_NOISE (0.01)  FC_SEED (1)
#   FC_H (6)  FC_NET_SEED (3)  FC_NU_START (2.0)  FC_ITERS (300)
#   FC_MAX_STEP (0.5)  FC_ATOL (1e-13)  FC_GRAD_CHECK (1)  FC_OUT

using KrakeNN, LinearAlgebra, Printf, Random, TOML
const FC_REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
isdefined(@__MODULE__, :gc_bfgs) ||
    include(joinpath(FC_REPO, "benchmarks", "validation", "gnf_calibration", "bfgs.jl"))

fc_int(name, d) = parse(Int, get(ENV, name, string(d)))
fc_float(name, d) = parse(Float64, get(ENV, name, string(d)))

const FC_NX = 4                 # cells along the channel (the flow does not depend on x)
const FC_EPS = 1e-3             # shear-rate regularisation of FVLawViscosity (truth and fit)
const FC_ETA0 = 0.1
# Hidden law: CarreauYasuda(eta_0, eta_inf, lambda, a, n). With G = 1 the wall
# shear rate is about 28, so the flow spans the plateau and the thinning part.
const FC_TRUTH = CarreauYasuda(FC_ETA0, 0.005, 1.0, 2.0, 0.4)

fc_problem(Ny, G, visc) = fv_steady_problem(FC_NX, Ny; h = 1 / Ny, conv = false,
                                            bc = (W = :periodic, E = :periodic, S = :wall, N = :wall),
                                            source = (x, y) -> (G, 0.0, 0.0), viscosity = visc)

fc_accepted(st, atol) = st.converged || (st.stagnated && !isempty(st.inf) && last(st.inf) <= 100atol)

"""Newton in place: warm, PTC from warm, PTC from rest. Returns (ok, iterations); U unchanged on failure."""
function fc_newton!(s, U, atol)
    U0 = copy(U)
    its = 0
    for (start, kw) in ((:warm, (; maxit = 30)),
                        (:warm, (; maxit = 300, dtau0 = 0.1, dtau_max = 1e4)),
                        (:rest, (; maxit = 300, dtau0 = 0.1, dtau_max = 1e4)))
        start === :warm ? copyto!(U, U0) : fill!(U, 0)
        st = try
            fv_newton!(s, U; atol, rtol = 0.0, kw...)
        catch e
            e isa InterruptException && rethrow()
            println("   [newton] ", first(sprint(showerror, e), 200))
            nothing
        end
        st === nothing && continue
        its += st.iterations
        fc_accepted(st, atol) && all(isfinite, U) && return true, its
    end
    copyto!(U, U0)
    return false, its
end

"""|du/dy| on the Ny + 1 horizontal faces of one cell column (walls: u = 0 at h/2)."""
function fc_face_shear(ucol, h)
    Ny = length(ucol)
    g = zeros(Ny + 1)
    g[1] = abs(ucol[1]) / (h / 2)
    g[Ny + 1] = abs(ucol[Ny]) / (h / 2)
    for j in 1:(Ny - 1)
        g[j + 1] = abs(ucol[j + 1] - ucol[j]) / h
    end
    return g
end

fc_ucol(prob, U) = vec(fv_fields(prob, Vector{Float64}(U))[1][1, :])

mutable struct FCFit
    law::Any
    s::Any                      # Newton solver of the fit problem
    map::FVLawParameters
    obs::FVStateObs
    ws::Any                     # adjoint workspace (created at the first gradient)
    U::Vector{Float64}          # state of the last evaluation
    Uacc::Vector{Float64}       # last accepted state (warm start)
    xlast::Vector{Float64}
    oklast::Bool
    atol::Float64
    nus::Float64
    γcheck::Vector{Float64}
    n_eval::Int
    n_invalid::Int
    n_fail::Int
    n_grad::Int
    newton_its::Int
    t_newton::Float64
    t_grad::Float64
end

fc_nu(F, x, γ) = law_value(F.law, (γ,), x)
fc_valid(F, x) = all(isfinite, x) &&
                 all(γ -> (ν = fc_nu(F, x, γ); isfinite(ν) && 1e-3 * F.nus <= ν <= 1e3 * F.nus), F.γcheck)

"""Misfit at x (Inf when the law is out of range or Newton fails); leaves F.U converged at x."""
function fc_fval!(F, x)
    F.n_eval += 1
    F.xlast = copy(x); F.oklast = false
    if !fc_valid(F, x)
        F.n_invalid += 1
        return Inf
    end
    try
        fv_set_params!(F.s, F.map, x)
    catch e
        e isa InterruptException && rethrow()
        F.n_invalid += 1
        println("   [set_params] ", first(sprint(showerror, e), 200))
        return Inf
    end
    copyto!(F.U, F.Uacc)
    t = @elapsed ok, its = fc_newton!(F.s, F.U, F.atol)
    F.t_newton += t; F.newton_its += its
    if !ok
        F.n_fail += 1
        return Inf
    end
    J = fv_objective(F.obs, F.U, F.s.prob)
    F.oklast = isfinite(J)
    return J
end

"""Adjoint gradient of the misfit with respect to every weight, at the converged state of x."""
function fc_fgrad!(F, x)
    (F.oklast && F.xlast == x) || (isfinite(fc_fval!(F, x)) || error("gradient requested at a failed point"))
    F.ws === nothing && (F.ws = fv_adjoint_workspace(F.s, F.map))
    t = @elapsed r = fv_steady_gradient(F.s, F.U, x, F.obs; params = F.map, ws = F.ws)
    F.t_grad += t; F.n_grad += 1
    return Vector{Float64}(r.grad)
end

function fc_csv(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join([x isa AbstractFloat ? @sprintf("%.10g", x) : string(x) for x in r], ","))
        end
    end
end

function fc_main()
    t_all = time()
    out = abspath(get(ENV, "FC_OUT", joinpath(@__DIR__, "output")))
    mkpath(out)
    Ny = fc_int("FC_NY", 64)
    G = fc_float("FC_FORCE", 1.0)
    nobs_req = fc_int("FC_NOBS", 16)
    noise = fc_float("FC_NOISE", 0.01)
    H = fc_int("FC_H", 6)
    niter = fc_int("FC_ITERS", 300)
    atol = fc_float("FC_ATOL", 1e-13)
    h = 1 / Ny
    yc = ((1:Ny) .- 0.5) .* h
    @printf("fv_channel_fit: grid %d x %d (h = 1/%d), body force %.3g, %d data points, noise %.3g x max u, DenseNet(1, (%d,)), max iterations %d, julia %s\n",
            FC_NX, Ny, Ny, G, nobs_req, noise, H, niter, VERSION)
    flush(stdout)

    # ---------------------------------------------------------------- truth
    tlaw = ClassicalLaw(FC_TRUTH)
    tθ = law_init(tlaw)
    pt = fc_problem(Ny, G, FVLawViscosity(tlaw, tθ; eps = FC_EPS))
    stt = fv_newton_solver(pt)
    Ut = zeros(fv_nunknowns(pt))
    t_truth = @elapsed ok, its = fc_newton!(stt, Ut, atol)
    ok || error("truth solve did not converge")
    ufield = fv_fields(pt, Ut)[1]
    ut = vec(ufield[1, :])
    xdev = maximum(abs.(ufield .- ufield[1:1, :]))
    γt = fc_face_shear(ut, h)
    γs = sort(γt)
    γlo = γs[max(1, ceil(Int, 0.05 * length(γs)))]      # 5 % quantile: the centre-line faces see almost no shear
    γhi = maximum(γt)
    @printf("   truth: %d Newton iterations in %.2f s, max u %.4f, x-variation %.1e, face shear rates %.3g-%.3g (band from the 5 %% quantile %.3g)\n",
            its, t_truth, maximum(ut), xdev, minimum(γt), γhi, γlo)
    flush(stdout)

    # ---------------------------------------------------------------- data
    rng = MersenneTwister(fc_int("FC_SEED", 1))
    jobs = unique(round.(Int, range(3, Ny - 2; length = nobs_req)))
    nobs = length(jobs)
    σ = noise * maximum(ut)
    data = ut[jobs] .+ σ .* randn(rng, nobs)

    # ---------------------------------------------------------------- network law
    Ub = sum(data) / nobs                     # mean measured velocity
    γref = 6Ub                                # Newtonian wall shear rate of that mean velocity, H = 1
    νs = fc_float("FC_NU_START", 2.0) * FC_ETA0
    law = DenseNet(1, (H,); activation = :tanh, output = :exp, scale = (γref,))
    θ0 = law_init(law; rng = MersenneTwister(fc_int("FC_NET_SEED", 3)))
    θ0[end] = log(νs)                         # output bias: ν ≈ ν_start at the start
    nθ = law_nparams(law)
    @printf("   %d weights, gamma_ref %.4g, start: Newtonian nu %.4g\n", nθ, γref, νs)
    flush(stdout)

    p = fc_problem(Ny, G, FVLawViscosity(law, copy(θ0); eps = FC_EPS))
    s = fv_newton_solver(p)
    map = FVLawParameters(nθ)
    obs = FVStateObs(p, LineProfile(:u, [(1, j) for j in jobs]), data ./ σ; scale = 1 / σ)
    γcheck = collect(range(FC_EPS, 3γref; length = 61))
    F = FCFit(law, s, map, obs, nothing, zeros(fv_nunknowns(p)), zeros(fv_nunknowns(p)), Float64[], false,
              atol, νs, γcheck, 0, 0, 0, 0, 0, 0.0, 0.0)

    γband = exp.(range(log(γlo), log(γhi); length = 60))
    ηband = [law_value(tlaw, (γ,), tθ) for γ in γband]
    lawerr(x) = (e = [abs(fc_nu(F, x, γ) / η - 1) for (γ, η) in zip(γband, ηband)];
                 (max = maximum(e), rms = sqrt(sum(abs2, e) / length(e))))
    γsample = exp.(range(log(γlo), log(γhi); length = 5))

    # ---------------------------------------------------------------- start
    J0 = fc_fval!(F, θ0)
    isfinite(J0) || error("start solve did not converge")
    F.Uacc .= F.U
    ustart = fc_ucol(p, F.U)
    @printf("   start misfit 2J/N %.4e, law err max %.3f\n", 2J0 / nobs, lawerr(θ0).max)
    flush(stdout)

    gcheck = Dict{String,Any}()
    if get(ENV, "FC_GRAD_CHECK", "1") == "1"
        ga = fc_fgrad!(F, θ0)
        rngd = MersenneTwister(42)
        δ = 2e-4
        rels = Float64[]
        for k in 1:3
            d = normalize(randn(rngd, nθ))
            Jp = fc_fval!(F, θ0 .+ δ .* d)
            Jm = fc_fval!(F, θ0 .- δ .* d)
            fd = (Jp - Jm) / (2δ)
            ex = dot(ga, d)
            push!(rels, abs(fd - ex) / max(abs(ex), eps(Float64)))
            @printf("GRADCHECK direction %d: adjoint % .8e  finite differences % .8e  rel.diff %.2e\n", k, ex, fd,
                    rels[end])
        end
        flush(stdout)
        gcheck = Dict{String,Any}("rel_diff" => rels, "step" => δ, "directions" => 3)
        fc_fval!(F, θ0)                       # back to the start point (warm state F.Uacc unchanged)
    end

    # ---------------------------------------------------------------- fit
    rows = Vector{Vector{Any}}()
    t_fit = time()
    cb = rec -> begin
        F.Uacc .= F.U                         # gc_bfgs calls back after the gradient at rec.x: F.U is converged there
        le = lawerr(rec.x)
        α = isnan(rec.alpha) ? 0.0 : rec.alpha
        push!(rows, Any[rec.iter, rec.f, 2rec.f / nobs, rec.gnorm, rec.step, α, rec.backtracks, le.max, le.rms,
                        (fc_nu(F, rec.x, γ) for γ in γsample)...])
        @printf("ITER %3d  misfit 2J/N %.4e  law err max %.3f rms %.3f  |g|inf %.3e  step %.3e  bt %d  t %.1f s\n",
                rec.iter, 2rec.f / nobs, le.max, le.rms, rec.gnorm, rec.step, rec.backtracks, time() - t_fit)
        flush(stdout)
    end
    res = gc_bfgs(x -> fc_fval!(F, x), x -> fc_fgrad!(F, x), copy(θ0); maxiter = niter, gtol_rel = 1e-7,
                  ftol = 1e-12, xtol = 1e-10, max_step = fc_float("FC_MAX_STEP", 0.5), callback = cb)
    t_fitall = time() - t_fit
    Jf = fc_fval!(F, res.x)                   # final state at the returned point (the last trial may differ)
    isfinite(Jf) || error("final solve failed")
    ufit = fc_ucol(p, F.U)
    lef = lawerr(res.x)
    @printf("SUMMARY stop %s after %d iterations, misfit 2J/N %.4e, law err max %.3f rms %.3f over shear rates %.3g-%.3g\n",
            res.stop, res.iterations, 2Jf / nobs, lef.max, lef.rms, γlo, γhi)
    @printf("SUMMARY evals %d (law out of range %d, Newton failed %d), gradients %d, Newton iterations %d\n",
            F.n_eval, F.n_invalid, F.n_fail, F.n_grad, F.newton_its)
    @printf("TIMINGS fit %.1f s: newton %.1f s, gradient %.1f s\n", t_fitall, F.t_newton, F.t_grad)
    flush(stdout)

    # ---------------------------------------------------------------- output
    fc_csv(joinpath(out, "fv_channel_fit_iterations.csv"),
           ["iter", "J", "misfit_per_obs", "grad_inf", "step_inf", "alpha", "backtracks", "law_err_max",
            "law_err_rms", ("nu_s$k" for k in 1:5)...], rows)
    γplot = exp.(range(log(γhi / 1e3), log(3γhi); length = 121))
    fc_csv(joinpath(out, "fv_channel_fit_law.csv"), ["gamma", "nu_true", "nu_start", "nu_fit", "in_flow"],
           [Any[γ, law_value(tlaw, (γ,), tθ), fc_nu(F, θ0, γ), fc_nu(F, res.x, γ), Int(γlo <= γ <= γhi)]
            for γ in γplot])
    fc_csv(joinpath(out, "fv_channel_fit_profile.csv"), ["y", "u_true", "u_start", "u_fit"],
           [Any[yc[j], ut[j], ustart[j], ufit[j]] for j in 1:Ny])
    fc_csv(joinpath(out, "fv_channel_fit_data.csv"), ["y", "u_data", "sigma"],
           [Any[yc[j], data[k], σ] for (k, j) in enumerate(jobs)])
    summary = Dict{String,Any}(
        "case" => Dict{String,Any}("Nx" => FC_NX, "Ny" => Ny, "h" => h, "body_force" => G, "eps" => FC_EPS,
                                   "truth" => "CarreauYasuda(eta_0, eta_inf, lambda, a, n)",
                                   "truth_params" => tθ, "n_obs" => nobs, "noise_sigma" => σ,
                                   "noise_rel" => noise, "seed" => fc_int("FC_SEED", 1), "u_max" => maximum(ut)),
        "law" => Dict{String,Any}("type" => "DenseNet(1, ($H,); tanh, exp)", "n_weights" => nθ,
                                  "gamma_ref" => γref, "nu_start" => νs),
        "band" => Dict{String,Any}("gamma_lo" => γlo, "gamma_hi" => γhi, "gamma_samples" => γsample,
                                   "nu_true_samples" => [law_value(tlaw, (γ,), tθ) for γ in γsample]),
        "fit" => Dict{String,Any}("optimizer" => "BFGS (gc_bfgs)", "stop" => string(res.stop),
                                  "iterations" => res.iterations, "misfit_start" => 2J0 / nobs,
                                  "misfit_final" => 2Jf / nobs, "law_err_max" => lef.max,
                                  "law_err_rms" => lef.rms, "theta" => res.x, "n_eval" => F.n_eval,
                                  "n_invalid" => F.n_invalid, "n_fail" => F.n_fail, "n_grad" => F.n_grad,
                                  "newton_its" => F.newton_its),
        "timings" => Dict{String,Any}("truth" => t_truth, "fit" => t_fitall, "newton" => F.t_newton,
                                      "gradient" => F.t_grad, "wall_total" => time() - t_all),
        "julia" => string(VERSION))
    isempty(gcheck) || (summary["grad_check"] = gcheck)
    open(io -> TOML.print(io, summary; sorted = true), joinpath(out, "fv_channel_fit_summary.toml"), "w")
    @printf("TIMINGS wall total %.1f s\n", time() - t_all)
    println("outputs in ", out)
    println("PASS fv_channel_fit")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(fc_main())
end
