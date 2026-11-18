#!/usr/bin/env julia
# Docs example "Carreau law fitted with the lattice Boltzmann solver"
# (docs/src/examples/lbm_carreau_fit.md): the three free parameters of a Carreau
# viscosity law are fitted to noisy velocity fields of a channel narrowed by two
# half-disks. Illustration, not a validation result. CPU, Float64, small grid.
#
# Case. The periodic obstacle channel of test/ad/gnf_adjoint_test.jl and of
# benchmarks/validation/gnf_calibration: domain 8 × 4 units, m nodes per unit
# (grid 8m × 4m, LC_M = 4 → 32 × 16), periodic in x, half-way bounce-back walls
# in y, a disk of radius 1.5 centred on each wall at x = 4, uniform body force
# along x. D2Q9 steady flow by run_gnf_periodic_steady (fused step, distance
# stop rule 1e-10), warm-started from the last accepted state.
#
# Reduced units: length = m nodes, kinematic viscosity ν0 = 0.17 (lattice),
# time L²/ν0. Reduced force G* = G_lat m³/ν0², reduced shear rate
# γ̇* = γ̇_lat m²/ν0, reduced velocity u* = u_lat m/ν0.
#
# Law. CarreauYasuda(eta_0, eta_inf, lambda, a, n) with η0 = ν0 known and
# a = 2 (Carreau). Free parameters θ = (ln η∞*, ln k*, n), η∞* = η∞/η0,
# k* = λ ν0/m² (the parameter map of benchmarks/validation/gnf_calibration,
# gc_closure3). Truth: η∞* = 0.02, k* = 5, n = 0.7 (the reference point of the
# adjoint check).
#
# Data. Three body forces, 0.1, 0.2, 0.3 × G* = 5 (one force samples a narrow
# range of shear rates; three spread it). For each force: both velocity
# components at every fluid node of the converged flow at the true law, plus
# Gaussian noise of standard deviation LC_NOISE × (max fluid speed of that
# force), seed LC_SEED. Same solver and grid for data and fit (synthetic data).
#
# Misfit. GNFVelocityObs with scale 1/σ_s: J = Σ_s ½ Σ ((u − d)/σ_s)², so 2J/M
# ≈ 1 when the fit reaches the noise (M = number of observed values).
#
# Gradient. gnf_steady_gradient (steady discrete adjoint of the lattice
# Boltzmann step, one GMRES solve per force, tolerance 1e-8). No Enzyme.
# LC_GRAD_CHECK=1 (default) compares it at the start with central finite
# differences along three random directions (GRADCHECK lines).
#
# Optimiser. gc_bfgs (benchmarks/validation/gnf_calibration/bfgs.jl), step
# capped at 0.25 in ln η∞*, 0.25 in ln k*, 0.1 in n; n outside (0.05, 2) or a
# forward that does not converge returns Inf and shortens the step.
#
# Output (LC_OUT, default <this folder>/output):
#   lbm_carreau_fit_iterations.csv  iter, J, misfit_per_obs, grad_inf, step_inf,
#                                   alpha, backtracks, eta_inf_star, k_star, n
#   lbm_carreau_fit_law.csv         gamma_star, nu_true, nu_start, nu_fit (ν/ν0),
#                                   in_flow (1 inside the band of shear rates)
#   lbm_carreau_fit_profile.csv     force, x, y, ux_true, ux_data, ux_start, ux_fit
#                                   (column LC_PROFILE_I, reduced units)
#   lbm_carreau_fit_field.csv       x, y, solid, speed_true, speed_fit (largest
#                                   force, reduced units)
#   lbm_carreau_fit_summary.toml    case, truth, start, fit, errors, gradient
#                                   check, timings
#   Figure: plot_lbm_carreau_fit.py (Python, krakendark) reads these files.
#
# Environment (defaults in brackets):
#   LC_M (4)  LC_NOISE (0.01)  LC_SEED (1)  LC_ITERS (100)  LC_PROFILE_I (1)
#   LC_START ("1.5,0.6,1.3": factors on η∞*, k*, n of the truth)
#   LC_GRAD_CHECK (1)  LC_OUT

using KrakeNN, LinearAlgebra, Printf, Random, TOML
const LC_REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
isdefined(@__MODULE__, :gc_bfgs) ||
    include(joinpath(LC_REPO, "benchmarks", "validation", "gnf_calibration", "bfgs.jl"))

lc_int(name, d) = parse(Int, get(ENV, name, string(d)))
lc_float(name, d) = parse(Float64, get(ENV, name, string(d)))

const LC_NU0 = 0.17
const LC_A = 2.0
const LC_GSTAR = 5.0
const LC_GSCALES = (0.1, 0.2, 0.3)
const LC_THETA_TRUE = [log(0.02), log(5.0), 0.7]
const LC_N_RANGE = (0.05, 2.0)
const LC_FWD_TOL = 1e-10
const LC_ADJ_TOL = 1e-8

lc_solid(m) = [(((i - 0.5) / m - 4)^2 + ((j - 0.5) / m)^2 < 1.5^2) ||
               (((i - 0.5) / m - 4)^2 + ((j - 0.5) / m - 4)^2 < 1.5^2) for i in 1:8m, j in 1:4m]

# θ = (ln η∞*, ln k*, n) → Carreau law in lattice units
lc_closure_of(m) = θ -> CarreauYasuda(LC_NU0, exp(θ[1]) * LC_NU0, exp(θ[2]) * m^2 / LC_NU0, LC_A, θ[3])

lc_forward(solid, m, cl, g; init = nothing) =
    run_gnf_periodic_steady(; is_solid = solid, closure = cl, Fx = g, tol = LC_FWD_TOL,
                            check_every = 20, fit_checks = 20, fused = true,
                            f_init = init === nothing ? nothing : init.f,
                            tau_init = init === nothing ? nothing : init.tau,
                            max_steps = max(200_000, 2000 * m^2))

"Both velocity components at every fluid node, targets data/σ, scale 1/σ."
function lc_obs(nodes, dux, duy, σ)
    M = 2 * length(nodes)
    node = zeros(Int, 1, M); w = ones(1, M); comp = zeros(Int, M); tgt = zeros(M)
    for (k, nd) in enumerate(nodes)
        node[1, 2k - 1] = nd; comp[2k - 1] = 1; tgt[2k - 1] = dux[nd] / σ
        node[1, 2k] = nd; comp[2k] = 2; tgt[2k] = duy[nd] / σ
    end
    return GNFVelocityObs(node, w, comp, tgt, 1 / σ)
end

mutable struct LCFit
    solid::Matrix{Bool}
    m::Int
    closure_of::Any
    gs::Vector{Float64}
    obs::Vector{GNFVelocityObs}
    base::Vector{Any}           # accepted states (warm start)
    last::Vector{Any}           # states of the last evaluation
    xlast::Vector{Float64}
    oklast::Bool
    n_eval::Int
    n_domain::Int
    n_fail::Int
    n_grad::Int
    n_adj_unconv::Int
    fwd_steps::Int
    t_fwd::Float64
    t_adj::Float64
end

"Misfit at x (Inf out of the domain or on a failed forward); keeps the states in F.last."
function lc_fval!(F, x)
    F.n_eval += 1
    F.oklast = false
    if !(all(isfinite, x) && LC_N_RANGE[1] < x[3] < LC_N_RANGE[2])
        F.n_domain += 1
        return Inf
    end
    cl = F.closure_of(x)
    states = Any[]
    J = 0.0
    for (s, g) in enumerate(F.gs)
        t = @elapsed r = try
            lc_forward(F.solid, F.m, cl, g; init = F.base[s])
        catch e
            e isa InterruptException && rethrow()
            println("   [forward] ", first(sprint(showerror, e), 200))
            nothing
        end
        F.t_fwd += t
        if r === nothing || !(r.converged && r.finite)
            F.n_fail += 1
            return Inf
        end
        F.fwd_steps += r.steps
        push!(states, r)
        J += gnf_obs_objective(F.obs[s], r.ux, r.uy)
    end
    F.xlast = copy(x); F.last = states; F.oklast = true
    return J
end

"Adjoint gradient of the misfit, summed over the forces, at the states of x."
function lc_fgrad!(F, x)
    (F.oklast && F.xlast == x) || (isfinite(lc_fval!(F, x)) || error("gradient requested at a failed point"))
    grad = zeros(length(x))
    for (s, g) in enumerate(F.gs)
        r = F.last[s]
        t = @elapsed out = gnf_steady_gradient(r.f, r.tau, x, F.obs[s]; is_solid = F.solid,
                                               closure_of = F.closure_of, Fx = g, solver = :gmres,
                                               tol = LC_ADJ_TOL, restart = 1000, maxiter = 20_000)
        F.t_adj += t
        out.info.converged || (F.n_adj_unconv += 1)
        grad .+= out.grad
    end
    F.n_grad += 1
    F.base = F.last                       # accepted point: warm start of the next forwards
    return grad
end

lc_phys(θ) = (eta_inf_star = exp(θ[1]), k_star = exp(θ[2]), n = θ[3])

"ν/ν0 of the law θ at the reduced shear rate γ*."
function lc_nu_star(closure_of, m, θ, γs)
    γlat = γs * LC_NU0 / m^2
    return gnf_viscosity(closure_of(θ), γlat^2 / 2) / LC_NU0     # γ̇ = √(2 I1)
end

function lc_csv(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join([x isa AbstractFloat ? @sprintf("%.10g", x) : string(x) for x in r], ","))
        end
    end
end

function lc_main()
    t_all = time()
    out = abspath(get(ENV, "LC_OUT", joinpath(@__DIR__, "output")))
    mkpath(out)
    m = lc_int("LC_M", 4)
    noise = lc_float("LC_NOISE", 0.01)
    niter = lc_int("LC_ITERS", 100)
    ip = lc_int("LC_PROFILE_I", 1)
    fac = parse.(Float64, split(get(ENV, "LC_START", "1.5,0.6,1.3"), ','))
    length(fac) == 3 || error("LC_START needs three factors")
    Nx, Ny = 8m, 4m
    solid = lc_solid(m)
    nodes = findall(vec(.!solid))
    closure_of = lc_closure_of(m)
    gs = [gsc * LC_GSTAR * LC_NU0^2 / m^3 for gsc in LC_GSCALES]
    uconv = m / LC_NU0                     # lattice velocity → reduced velocity
    @printf("lbm_carreau_fit: grid %d x %d (m = %d), %d fluid nodes, forces G* = %s, noise %.3g x max speed, max iterations %d, julia %s, threads %d\n",
            Nx, Ny, m, length(nodes), join(string.(LC_GSCALES .* LC_GSTAR), ", "), noise, niter, VERSION,
            Threads.nthreads())
    flush(stdout)

    # ---------------------------------------------------------------- truth and data
    rng = MersenneTwister(lc_int("LC_SEED", 1))
    truth = Any[]; obs = GNFVelocityObs[]; sig = Float64[]; dats = Any[]
    γall = Float64[]
    t_truth = @elapsed for (s, g) in enumerate(gs)
        r = lc_forward(solid, m, closure_of(LC_THETA_TRUE), g)
        (r.converged && r.finite) || error("truth forward did not converge (force $s)")
        umax = maximum(sqrt(r.ux[nd]^2 + r.uy[nd]^2) for nd in nodes)
        σ = noise * umax
        dux = copy(r.ux); duy = copy(r.uy)
        for nd in nodes
            dux[nd] += σ * randn(rng); duy[nd] += σ * randn(rng)
        end
        gd = Array(r.gamma_dot)
        append!(γall, gd[nd] * m^2 / LC_NU0 for nd in nodes)
        nu = Array(r.nu)[nodes] ./ LC_NU0
        push!(truth, r); push!(sig, σ); push!(dats, (; ux = dux, uy = duy))
        push!(obs, lc_obs(nodes, dux, duy, σ))
        @printf("   truth force %d: G* %.2f, %d steps, max speed* %.4f, Mach %.3f, nu/nu0 %.3f-%.3f\n",
                s, LC_GSCALES[s] * LC_GSTAR, r.steps, umax * uconv, sqrt(3) * umax, minimum(nu), maximum(nu))
    end
    γsort = sort(γall)
    γlo = γsort[max(1, ceil(Int, 0.05 * length(γsort)))]   # 5 % quantile (stagnation points see almost no shear)
    γhi = maximum(γsort)
    Mobs = sum(length(o.target) for o in obs)
    @printf("   truth %.2f s, %d observed values, reduced shear rates %.3g-%.3g (band from the 5 %% quantile %.3g)\n",
            t_truth, Mobs, minimum(γsort), γhi, γlo)
    flush(stdout)

    # ---------------------------------------------------------------- start
    θt = LC_THETA_TRUE
    θ0 = [log(exp(θt[1]) * fac[1]), log(exp(θt[2]) * fac[2]), θt[3] * fac[3]]
    F = LCFit(solid, m, closure_of, gs, obs, Any[nothing for _ in gs], Any[],Float64[], false, 0, 0, 0, 0, 0, 0, 0.0, 0.0)
    J0 = lc_fval!(F, θ0)
    isfinite(J0) || error("start forward did not converge")
    F.base = F.last
    start_states = F.last
    p0 = lc_phys(θ0)
    @printf("   start eta_inf* %.4g k* %.4g n %.4g, misfit 2J/M %.4e\n", p0.eta_inf_star, p0.k_star, p0.n,
            2J0 / Mobs)
    flush(stdout)

    gcheck = Dict{String,Any}()
    if get(ENV, "LC_GRAD_CHECK", "1") == "1"
        ga = lc_fgrad!(F, θ0)
        rngd = MersenneTwister(42)
        δ = 1e-3
        rels = Float64[]
        for k in 1:3
            d = normalize(randn(rngd, 3))
            Jp = lc_fval!(F, θ0 .+ δ .* d)
            Jm = lc_fval!(F, θ0 .- δ .* d)
            fd = (Jp - Jm) / (2δ)
            ex = dot(ga, d)
            push!(rels, abs(fd - ex) / max(abs(ex), eps(Float64)))
            @printf("GRADCHECK direction %d: adjoint % .8e  finite differences % .8e  rel.diff %.2e\n", k, ex, fd,
                    rels[end])
        end
        flush(stdout)
        gcheck = Dict{String,Any}("rel_diff" => rels, "step" => δ, "directions" => 3)
        F.base = start_states
        lc_fval!(F, θ0)
    end

    # ---------------------------------------------------------------- fit
    rows = Vector{Vector{Any}}()
    t_fit = time()
    cb = rec -> begin
        ph = lc_phys(rec.x)
        α = isnan(rec.alpha) ? 0.0 : rec.alpha
        push!(rows, Any[rec.iter, rec.f, 2rec.f / Mobs, rec.gnorm, rec.step, α, rec.backtracks,
                        ph.eta_inf_star, ph.k_star, ph.n])
        @printf("ITER %3d  misfit 2J/M %.4e  eta_inf* %.4g  k* %.4g  n %.4g  |g|inf %.3e  step %.3e  bt %d  t %.1f s\n",
                rec.iter, 2rec.f / Mobs, ph.eta_inf_star, ph.k_star, ph.n, rec.gnorm, rec.step, rec.backtracks,
                time() - t_fit)
        flush(stdout)
    end
    res = gc_bfgs(x -> lc_fval!(F, x), x -> lc_fgrad!(F, x), copy(θ0); maxiter = niter, gtol_rel = 1e-8,
                  ftol = 1e-12, xtol = 1e-9, max_step = [0.25, 0.25, 0.1], callback = cb)
    t_fitall = time() - t_fit
    Jf = lc_fval!(F, res.x)
    isfinite(Jf) || error("final forward failed")
    fit_states = F.last
    pt = lc_phys(θt); pf = lc_phys(res.x)
    err = Dict("eta_inf_star" => pf.eta_inf_star / pt.eta_inf_star - 1, "k_star" => pf.k_star / pt.k_star - 1,
               "n" => pf.n / pt.n - 1)
    γband = exp.(range(log(γlo), log(γhi); length = 60))
    lerr = [abs(lc_nu_star(closure_of, m, res.x, γ) / lc_nu_star(closure_of, m, θt, γ) - 1) for γ in γband]
    @printf("SUMMARY stop %s after %d iterations, misfit 2J/M %.4e (start %.4e)\n", res.stop, res.iterations,
            2Jf / Mobs, 2J0 / Mobs)
    @printf("SUMMARY fitted eta_inf* %.5g (true %.5g, %+.2e)  k* %.5g (true %.5g, %+.2e)  n %.5g (true %.5g, %+.2e)\n",
            pf.eta_inf_star, pt.eta_inf_star, err["eta_inf_star"], pf.k_star, pt.k_star, err["k_star"], pf.n, pt.n,
            err["n"])
    @printf("SUMMARY law err over the band: max %.3e rms %.3e\n", maximum(lerr), sqrt(sum(abs2, lerr) / length(lerr)))
    @printf("SUMMARY evals %d (out of domain %d, forward failed %d), gradients %d, adjoint not converged %d, forward steps %d\n",
            F.n_eval, F.n_domain, F.n_fail, F.n_grad, F.n_adj_unconv, F.fwd_steps)
    @printf("TIMINGS fit %.1f s: forward %.1f s, adjoint %.1f s\n", t_fitall, F.t_fwd, F.t_adj)
    flush(stdout)

    # ---------------------------------------------------------------- output
    lc_csv(joinpath(out, "lbm_carreau_fit_iterations.csv"),
           ["iter", "J", "misfit_per_obs", "grad_inf", "step_inf", "alpha", "backtracks", "eta_inf_star", "k_star",
            "n"], rows)
    γplot = exp.(range(log(γlo / 30), log(30γhi); length = 121))
    lc_csv(joinpath(out, "lbm_carreau_fit_law.csv"), ["gamma_star", "nu_true", "nu_start", "nu_fit", "in_flow"],
           [Any[γ, lc_nu_star(closure_of, m, θt, γ), lc_nu_star(closure_of, m, θ0, γ),
                lc_nu_star(closure_of, m, res.x, γ), Int(γlo <= γ <= γhi)] for γ in γplot])
    prow = Vector{Vector{Any}}()
    for s in eachindex(gs), j in 1:Ny
        solid[ip, j] && continue
        push!(prow, Any[s, (ip - 0.5) / m, (j - 0.5) / m, truth[s].ux[ip, j] * uconv, dats[s].ux[ip, j] * uconv,
                        start_states[s].ux[ip, j] * uconv, fit_states[s].ux[ip, j] * uconv])
    end
    lc_csv(joinpath(out, "lbm_carreau_fit_profile.csv"), ["force", "x", "y", "ux_true", "ux_data", "ux_start", "ux_fit"],
           prow)
    S = length(gs)
    sp(r, i, j) = solid[i, j] ? 0.0 : sqrt(r.ux[i, j]^2 + r.uy[i, j]^2) * uconv
    lc_csv(joinpath(out, "lbm_carreau_fit_field.csv"), ["x", "y", "solid", "speed_true", "speed_fit"],
           [Any[(i - 0.5) / m, (j - 0.5) / m, Int(solid[i, j]), sp(truth[S], i, j), sp(fit_states[S], i, j)]
            for j in 1:Ny for i in 1:Nx])
    summary = Dict{String,Any}(
        "case" => Dict{String,Any}("Nx" => Nx, "Ny" => Ny, "m" => m, "nu0_lattice" => LC_NU0,
                                   "n_fluid" => length(nodes), "g_star" => collect(LC_GSCALES .* LC_GSTAR),
                                   "noise_rel" => noise, "noise_sigma_lattice" => sig, "n_obs" => Mobs,
                                   "seed" => lc_int("LC_SEED", 1), "profile_column" => ip),
        "truth" => Dict{String,Any}("eta_inf_star" => pt.eta_inf_star, "k_star" => pt.k_star, "n" => pt.n,
                                    "a" => LC_A),
        "start" => Dict{String,Any}("eta_inf_star" => p0.eta_inf_star, "k_star" => p0.k_star, "n" => p0.n,
                                    "factors" => fac),
        "band" => Dict{String,Any}("gamma_star_lo" => γlo, "gamma_star_hi" => γhi),
        "fit" => Dict{String,Any}("optimizer" => "BFGS (gc_bfgs)", "stop" => string(res.stop),
                                  "iterations" => res.iterations, "misfit_start" => 2J0 / Mobs,
                                  "misfit_final" => 2Jf / Mobs, "eta_inf_star" => pf.eta_inf_star,
                                  "k_star" => pf.k_star, "n" => pf.n, "rel_err" => err,
                                  "law_err_max" => maximum(lerr),
                                  "law_err_rms" => sqrt(sum(abs2, lerr) / length(lerr)), "theta" => res.x,
                                  "n_eval" => F.n_eval, "n_domain" => F.n_domain, "n_fail" => F.n_fail,
                                  "n_grad" => F.n_grad, "n_adj_unconverged" => F.n_adj_unconv,
                                  "forward_steps" => F.fwd_steps),
        "timings" => Dict{String,Any}("truth" => t_truth, "fit" => t_fitall, "forward" => F.t_fwd,
                                      "adjoint" => F.t_adj, "wall_total" => time() - t_all),
        "julia" => string(VERSION), "threads" => Threads.nthreads())
    isempty(gcheck) || (summary["grad_check"] = gcheck)
    open(io -> TOML.print(io, summary; sorted = true), joinpath(out, "lbm_carreau_fit_summary.toml"), "w")
    @printf("TIMINGS wall total %.1f s\n", time() - t_all)
    println("outputs in ", out)
    println("PASS lbm_carreau_fit")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(lc_main())
end
