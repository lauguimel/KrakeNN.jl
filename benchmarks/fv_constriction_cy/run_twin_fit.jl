# Twin fit of a Carreau-Yasuda law on the periodic constriction with the steady
# FV Newton solver and its discrete adjoint (case and units: common.jl,
# README.md). Data: FV velocity (u and v) at every fluid cell of the throat
# window |x - 4| <= 1.5, computed at the true law on the same grid (noise-free
# twin) by default; optionally on a finer grid restricted to the fit grid
# (CYFIT_DATA_H) and with additive Gaussian noise (CYFIT_NOISE). Fit variables (ln eta_inf, ln lambda, n, a), eta0 = 1 fixed; with
# CYFIT_FIT_G=1 the body force is a fifth unknown, ln G (data still at the true
# G = CYFIT_G, the fit starts from CYFIT_G_START).
#
#   CYFIT_BACKEND=cuda julia --project=<env> benchmarks/fv_constriction_cy/run_twin_fit.jl
#
# Environment:
#   CYFIT_H        grid spacing, "1/32" (default) or a number; 1/2^k only
#   CYFIT_BACKEND  cpu (default) | cuda (CUDA.jl + CUDSS.jl in the environment)
#   CYFIT_MAXITER  BFGS iterations (60)
#   CYFIT_TAG      output folder name (default h<1/h>_<backend>)
#   CYFIT_OUT      output root (default ./out)
#   CYFIT_START    "eta_inf,lambda,n,a" start law (default 0.2,1.0,0.95,2.0)
#   CYFIT_P        solid padding cells at bottom and top (4)
#   CYFIT_NQ       polyline segments per quarter circle (256)
#   CYFIT_CONV     upwind (default) | central | stokes
#   CYFIT_G        body force of the twin data, the true G (5)
#   CYFIT_FIT_G    0 (default) | 1: fit ln G as a fifth unknown (BFGS step cap 0.3)
#   CYFIT_G_START  start body force when CYFIT_FIT_G=1 (4.0; ignored otherwise)
#   CYFIT_ATOL_REL Newton tolerance ||R||inf <= atol_rel G h^2 (1e-10)
#   CYFIT_STEPS    continuation steps easy law -> truth -> start (8)
#   CYFIT_FTARGET  stop when the loss is below this value (1e-14)
#   CYFIT_GTOL_REL gradient stop relative to the start gradient (0 = off)
#   CYFIT_FTOL     relative loss-decrease stop of BFGS (1e-12)
#   CYFIT_DATA_H   spacing of the data grid (default CYFIT_H: same-grid twin);
#                  h/r with r an integer, e.g. 1/64 for CYFIT_H=1/32: the data
#                  are solved on that grid (padding r P) and restricted to the
#                  fit-grid window cells (common.jl, cy_restrict)
#   CYFIT_NOISE    additive Gaussian noise, standard deviation relative to
#                  max |u, v| of the kept data entries (0)
#   CYFIT_SEED     seed of Random.MersenneTwister for the noise (1)
#   CYFIT_FORCES   comma list of true body forces, e.g. "1.25,5,20": joint fit
#                  on one steady flow per force, same fluid (cyfit_main_multi);
#                  unset or empty: the single-flow run above, unchanged. With
#                  CYFIT_FIT_G=1 every force is its own unknown ln G_k; the
#                  noise of flow k uses seed 1000 CYFIT_SEED + k; CYFIT_G and
#                  CYFIT_G_START are ignored
#   CYFIT_G_START_FACTOR  start of each G_k = factor * G_k true (0.8; with
#                  CYFIT_FORCES and CYFIT_FIT_G=1 only)
# With a finer data grid or noise the loss cannot reach CYFIT_FTARGET; the fit
# then ends on the ftol / step / line-search / maxiter stops, and the summary
# reports the loss floor due to the noise and the loss of the true parameters.
const CYFIT_BACKEND = lowercase(get(ENV, "CYFIT_BACKEND", "cpu"))
CYFIT_BACKEND in ("cpu", "cuda") || error("CYFIT_BACKEND must be cpu or cuda, got $CYFIT_BACKEND")
if CYFIT_BACKEND == "cuda"
    # Plain top-level imports (an `@eval using CUDA` inside a function hits the world-age trap).
    using CUDA, CUDSS
    CUDA.functional() || error("CUDA not functional")
end
using KrakeNN, LinearAlgebra, Printf, Statistics, TOML
isdefined(@__MODULE__, :constriction_problem) || include(joinpath(@__DIR__, "common.jl"))

cyfit_env(k, d) = get(ENV, k, d)
function cyfit_h(s)
    s = strip(s)
    occursin('/', s) || return parse(Float64, s)
    a, b = split(s, '/')
    return parse(Float64, a) / parse(Float64, b)
end

function cyfit_backend()
    CYFIT_BACKEND == "cuda" || return CY_CPU
    CUDA.allowscalar(false)
    return (; name = "cuda", to = CUDA.CuArray, linsolve = CUDABackendTag(), sync = () -> CUDA.synchronize())
end

law_dict(theta) = Dict{String,Any}("eta0" => theta[1], "eta_inf" => theta[2], "lambda" => theta[3],
                                   "a" => theta[4], "n" => theta[5])

"CYFIT_FORCES is set and not empty: run the joint fit on several flows."
cyfit_multi_requested() = !isempty(strip(cyfit_env("CYFIT_FORCES", "")))

function cyfit_main()
    cyfit_multi_requested() && return cyfit_main_multi()
    t_wall = time()
    h = cyfit_h(cyfit_env("CYFIT_H", "1/32"))
    maxiter = parse(Int, cyfit_env("CYFIT_MAXITER", "60"))
    P = parse(Int, cyfit_env("CYFIT_P", "4"))
    nq = parse(Int, cyfit_env("CYFIT_NQ", "256"))
    G = parse(Float64, cyfit_env("CYFIT_G", string(CY_G)))
    atol_rel = parse(Float64, cyfit_env("CYFIT_ATOL_REL", "1e-10"))
    steps = parse(Int, cyfit_env("CYFIT_STEPS", "8"))
    ftarget = parse(Float64, cyfit_env("CYFIT_FTARGET", "1e-14"))
    # gradient stop is relative to |g(x0)|: a start near the truth has a small g0
    # and stopped at loss 2e-10 with eta_inf 8 % off; the twin default leaves the
    # stop to ftarget / ftol / maxiter
    gtol_rel = parse(Float64, cyfit_env("CYFIT_GTOL_REL", "0"))
    ftol = parse(Float64, cyfit_env("CYFIT_FTOL", "1e-12"))
    data_h = cyfit_h(cyfit_env("CYFIT_DATA_H", cyfit_env("CYFIT_H", "1/32")))
    ratio = cy_ratio(h, data_h)
    noise = parse(Float64, cyfit_env("CYFIT_NOISE", "0"))
    (isfinite(noise) && noise >= 0) || error("CYFIT_NOISE must be >= 0, got $noise")
    seed = parse(Int, cyfit_env("CYFIT_SEED", "1"))
    # same-grid noise-free twin: the original path, untouched
    twin_only = ratio == 1 && noise == 0
    convname = lowercase(cyfit_env("CYFIT_CONV", "upwind"))
    convname in ("upwind", "central", "stokes") || error("CYFIT_CONV must be upwind, central or stokes")
    conv = convname != "stokes"
    convection = convname == "central" ? :central : :upwind
    st = parse.(Float64, split(cyfit_env("CYFIT_START", "0.2,1.0,0.95,2.0"), ','))
    length(st) == 4 || error("CYFIT_START must be eta_inf,lambda,n,a")
    fitG_s = strip(cyfit_env("CYFIT_FIT_G", "0"))
    fitG_s in ("0", "1") || error("CYFIT_FIT_G must be 0 or 1, got $fitG_s")
    fit_G = fitG_s == "1"
    G_start = fit_G ? parse(Float64, cyfit_env("CYFIT_G_START", "4.0")) : G
    (isfinite(G_start) && G_start > 0) || error("CYFIT_G_START must be positive, got $G_start")
    x_start = cy_x_of(st...)
    x_true = copy(CY_X_TRUE)
    if fit_G
        push!(x_start, log(G_start))
        push!(x_true, log(G))
    end
    backend = cyfit_backend()
    tag0 = "h$(round(Int, 1 / h))_$(backend.name)"
    twin_only || (tag0 *= "_d$(round(Int, 1 / data_h))" * (noise > 0 ? "_noise$(noise)_seed$(seed)" : ""))
    tag = cyfit_env("CYFIT_TAG", tag0)
    out = joinpath(cyfit_env("CYFIT_OUT", "out"), tag)
    mkpath(out)

    t_build = @elapsed case = constriction_problem(; h, P, law = cy_theta(x_start), G, conv, convection,
                                                    nq, backend)
    t_solver = @elapsed F = cy_fit_setup(case; atol = cy_atol(case; atol_rel), fit_G)
    nfluid = count(.!case.solid)
    @printf("CYFIT grid %d x %d (h = 1/%d, P = %d), fluid cells %d, unknowns %d, backend %s, conv %s, G %.3g\n",
            case.Nx, case.Ny, round(Int, 1 / case.h), P, nfluid, fv_nunknowns(case.prob), backend.name,
            convname, G)
    fit_G && @printf("CYFIT body force fitted: unknowns (ln eta_inf, ln lambda, n, a, ln G), G true %.6g, start %.6g\n",
                     G, G_start)
    @printf("CYFIT build %.1f s, solver %.1f s, Newton atol %.3e\n", t_build, t_solver, F.atol)
    flush(stdout)

    # finer data grid: solved first (its own case and solver, true law and G,
    # same easy-law -> truth continuation), restricted to the fit-grid window
    # on the host, then released before the fit-grid solves
    rd = nothing; t_fine = 0.0; P_data = P; nunk_data = 0
    if ratio > 1
        t0f = time()
        case_f = cy_data_case(case, data_h; law = cy_theta(x_true[1:4]))
        Ff = cy_fit_setup(case_f; atol = cy_atol(case_f; atol_rel))
        P_data = case_f.P; nunk_data = fv_nunknowns(case_f.prob)
        @printf("CYFIT data grid %d x %d (h = 1/%d, P = %d, ratio %d), unknowns %d, Newton atol %.3e\n",
                case_f.Nx, case_f.Ny, round(Int, 1 / case_f.h), case_f.P, ratio, nunk_data, Ff.atol)
        flush(stdout)
        Uf = cy_true_state!(Ff, x_true[1:4]; steps)
        rd = cy_restrict(case, case_f, Uf)
        Ff = nothing; Uf = nothing; case_f = nothing
        GC.gc()
        t_fine = time() - t0f
        @printf("CYFIT data grid solved and restricted in %.1f s: kept %d window cells, dropped %d (a covering fine cell is solid)\n",
                t_fine, rd.kept, rd.dropped)
        flush(stdout)
    end

    # fit grid: true law (same-grid twin, and the "true parameters" state), then the start
    t_data = @elapsed Ustar, _ = cy_twin_data!(F, x_true, x_start; steps)
    dinfo = nothing
    if twin_only
        F.m = cy_misfit(case, Ustar)
    else
        if ratio > 1
            idx, clean, kept, dropped = rd.index, rd.data, rd.kept, rd.dropped
        else
            idx = cy_window(case); clean = Array(Ustar)[idx]; kept = length(idx) ÷ 2; dropped = 0
        end
        noisy, sigma = cy_noisy(clean, noise; seed)
        # same misfit form: J = 1/2 sum (u - d)^2 / sum d^2, normalised by the noisy target d
        F.m = CYWindowMisfit(idx, noisy)
        J_floor = sum(abs2, noisy .- clean) / (2F.m.norm2)       # misfit of the noise-free data
        J_true = first(cy_loss(F.m, Ustar))                        # fit grid at the true parameters
        J_true_clean = first(cy_loss(CYWindowMisfit(idx, clean), Ustar))   # same, noise-free data
        dinfo = (; kept, dropped, sigma, J_floor, J_true, J_true_clean)
        @printf("CYFIT data: %s, ratio %d, kept %d window cells, dropped %d; noise rel sd %.3g (sigma %.3e), seed %d (MersenneTwister, Julia %s)\n",
                ratio > 1 ? "restricted from h = 1/$(round(Int, 1 / data_h))" : "same grid", ratio, kept,
                dropped, noise, sigma, seed, VERSION)
        @printf("CYFIT loss floor (noise only) %.6e, loss at the true parameters on the fit grid %.6e (noise-free data %.6e)\n",
                J_floor, J_true, J_true_clean)
    end
    J0 = first(cy_loss(F.m, F.U))
    @printf("CYFIT twin data in %.1f s: %d observations, loss at start %.6e\n", t_data, length(F.m.index), J0)
    flush(stdout)

    hist = joinpath(out, "history.csv")
    io = open(hist, "w")
    println(io, fit_G ? "iteration,loss,grad_norm,eta_inf,lambda,n,a,G,newton_iterations,seconds" :
                        "iteration,loss,grad_norm,eta_inf,lambda,n,a,newton_iterations,seconds")
    t0 = time(); its_prev = Ref(F.newton_its)
    cb = (rec, F) -> begin
        th = cy_theta(rec.x)
        dits = F.newton_its - its_prev[]; its_prev[] = F.newton_its
        t = time() - t0
        if fit_G
            Gx = cy_G(rec.x)
            @printf(io, "%d,%.12e,%.6e,%.12e,%.12e,%.12e,%.12e,%.12e,%d,%.3f\n", rec.iter, rec.f, rec.gnorm,
                    th[2], th[3], th[5], th[4], Gx, dits, t)
            flush(io)
            @printf("ITER %3d  loss %.6e  |g|inf %.3e  eta_inf %.6g  lambda %.6g  n %.6g  a %.6g  G %.6g  newton %d  evals %d  t %.1f s\n",
                    rec.iter, rec.f, rec.gnorm, th[2], th[3], th[5], th[4], Gx, dits, F.n_eval, t)
        else
            @printf(io, "%d,%.12e,%.6e,%.12e,%.12e,%.12e,%.12e,%d,%.3f\n", rec.iter, rec.f, rec.gnorm,
                    th[2], th[3], th[5], th[4], dits, t)
            flush(io)
            @printf("ITER %3d  loss %.6e  |g|inf %.3e  eta_inf %.6g  lambda %.6g  n %.6g  a %.6g  newton %d  evals %d  t %.1f s\n",
                    rec.iter, rec.f, rec.gnorm, th[2], th[3], th[5], th[4], dits, F.n_eval, t)
        end
        flush(stdout)
    end
    res = try
        fit_cy(F, x_start; maxiter, ftarget, gtol_rel, ftol, callback = cb)
    finally
        close(io)
    end
    t_fit = time() - t0

    th_t = cy_theta(x_true); th_s = cy_theta(x_start); th_f = cy_theta(res.x)
    rel = Dict{String,Any}("eta_inf" => th_f[2] / th_t[2] - 1, "lambda" => th_f[3] / th_t[3] - 1,
                           "n" => th_f[5] / th_t[5] - 1, "a" => th_f[4] / th_t[4] - 1)
    G_f = fit_G ? cy_G(res.x) : G
    fit_G && (rel["G"] = G_f / G - 1)
    le_f = cy_law_error(th_f, th_t)
    le_s = cy_law_error(th_s, th_t)
    result = Dict{String,Any}(
        "true" => law_dict(th_t), "start" => law_dict(th_s), "final" => law_dict(th_f),
        "rel_err" => rel,
        "viscosity_curve" => Dict{String,Any}("gamma_min" => le_f.lo, "gamma_max" => le_f.hi,
            "points" => le_f.npts, "spacing" => "log",
            "max_rel_err" => le_f.max, "median_rel_err" => le_f.median,
            "start_max_rel_err" => le_s.max, "start_median_rel_err" => le_s.median),
        "loss" => Dict{String,Any}("start" => J0, "final" => res.f, "definition" =>
            "0.5 sum (u - u*)^2 / sum (u*)^2 over u and v of the fluid cells with |x - 4| <= 1.5"),
        "optimizer" => Dict{String,Any}("method" => "BFGS (benchmarks/validation/gnf_calibration/bfgs.jl)",
            "stop" => String(res.stop), "iterations" => res.iterations, "n_fval" => res.n_fval,
            "n_fgrad" => res.n_fgrad, "n_fail" => res.n_fail,
            "x_names" => collect(fit_G ? CY_XNAMES_G : CY_XNAMES),
            "x_start" => x_start, "x_final" => res.x, "grad_x_final" => res.g, "maxiter" => maxiter),
        "grid" => Dict{String,Any}("h" => case.h, "Nx" => case.Nx, "Ny" => case.Ny, "P" => P,
            "nq" => nq, "fluid_cells" => nfluid, "unknowns" => fv_nunknowns(case.prob),
            "observations" => length(F.m.index), "domain" => "x in [0, 8] periodic, y in [0, 4 + 2 P h]",
            "walls" => "FVProfileWall y = P h + b(x) and y = P h + 4 - b(x), quadratic ghost, M3"),
        "physics" => Dict{String,Any}("G" => G, "conv" => convname, "eps" => case.eps,
            "newton_atol" => F.atol),
        "backend" => backend.name,
        "timing" => Dict{String,Any}("build" => t_build, "solver" => t_solver, "twin_data" => t_data,
            "fit" => t_fit, "newton" => F.t_newton, "gradient" => F.t_grad, "wall" => time() - t_wall,
            "newton_iterations" => F.newton_its, "evaluations" => F.n_eval, "gradients" => F.n_grad,
            "failed_evaluations" => F.n_fail))
    fit_G && (result["body_force"] = Dict{String,Any}("fitted" => true, "true" => G, "start" => G_start,
                                                      "final" => G_f, "rel_err" => rel["G"]))
    if !twin_only
        result["data"] = Dict{String,Any}(
            "mode" => ratio > 1 ? "finer grid restricted to the fit grid" : "same grid",
            "h_data" => data_h, "ratio" => ratio, "P_data" => P_data, "unknowns_data" => nunk_data,
            "restriction" => "average of the ratio x ratio fine cells covering each fit-grid cell; " *
                             "a window cell is kept if fluid on the fit grid and all its fine cells are fluid",
            "kept_cells" => dinfo.kept, "dropped_cells" => dinfo.dropped,
            "noise_rel_sd" => noise, "noise_sigma" => dinfo.sigma,
            "noise_definition" => "additive Gaussian, independent per u and v entry, sd = noise_rel_sd * max |data|",
            "seed" => seed, "rng" => "Random.MersenneTwister", "julia_version" => string(VERSION),
            "normalisation" => "sum of squares of the noisy target",
            "loss_floor_noise" => dinfo.J_floor, "loss_true_params" => dinfo.J_true,
            "loss_true_params_noise_free" => dinfo.J_true_clean, "seconds_data_grid" => t_fine,
            "ftarget" => ftarget, "ftol" => ftol)
    end
    open(joinpath(out, "result.toml"), "w") do f
        TOML.print(f, result; sorted = true)
    end
    @printf("CYFIT stop %s after %d iterations: loss %.3e -> %.3e\n", res.stop, res.iterations, J0, res.f)
    if fit_G
        @printf("CYFIT final eta_inf %.6g (%+.2e)  lambda %.6g (%+.2e)  n %.6g (%+.2e)  a %.6g (%+.2e)  G %.6g (%+.2e)\n",
                th_f[2], rel["eta_inf"], th_f[3], rel["lambda"], th_f[5], rel["n"], th_f[4], rel["a"],
                G_f, rel["G"])
    else
        @printf("CYFIT final eta_inf %.6g (%+.2e)  lambda %.6g (%+.2e)  n %.6g (%+.2e)  a %.6g (%+.2e)\n",
                th_f[2], rel["eta_inf"], th_f[3], rel["lambda"], th_f[5], rel["n"], th_f[4], rel["a"])
    end
    @printf("CYFIT viscosity curve on gamma in [0.1, 10]: max rel err %.3e, median %.3e (start %.3e / %.3e)\n",
            le_f.max, le_f.median, le_s.max, le_s.median)
    twin_only || @printf("CYFIT final loss %.3e vs loss floor (noise) %.3e and loss at the true parameters %.3e (noise-free data %.3e); dropped cells %d\n",
                         res.f, dinfo.J_floor, dinfo.J_true, dinfo.J_true_clean, dinfo.dropped)
    @printf("CYFIT outputs %s, %s; wall %.0f s\n", hist, joinpath(out, "result.toml"), time() - t_wall)
    flush(stdout)
    return res.stop === :linesearch && res.iterations == 0 ? 1 : 0
end

"""
Joint fit on several flows (CYFIT_FORCES): one flow per true body force G_k,
same fluid, grid, geometry and law start; data of each flow built as in the
single-flow data mode (finer grid restriction, noise seed 1000 seed + k),
misfit of each flow normalised by its own noisy target; total loss = sum.
"""
function cyfit_main_multi()
    t_wall = time()
    h = cyfit_h(cyfit_env("CYFIT_H", "1/32"))
    maxiter = parse(Int, cyfit_env("CYFIT_MAXITER", "60"))
    P = parse(Int, cyfit_env("CYFIT_P", "4"))
    nq = parse(Int, cyfit_env("CYFIT_NQ", "256"))
    atol_rel = parse(Float64, cyfit_env("CYFIT_ATOL_REL", "1e-10"))
    steps = parse(Int, cyfit_env("CYFIT_STEPS", "8"))
    ftarget = parse(Float64, cyfit_env("CYFIT_FTARGET", "1e-14"))
    gtol_rel = parse(Float64, cyfit_env("CYFIT_GTOL_REL", "0"))
    ftol = parse(Float64, cyfit_env("CYFIT_FTOL", "1e-12"))
    data_h = cyfit_h(cyfit_env("CYFIT_DATA_H", cyfit_env("CYFIT_H", "1/32")))
    ratio = cy_ratio(h, data_h)
    noise = parse(Float64, cyfit_env("CYFIT_NOISE", "0"))
    (isfinite(noise) && noise >= 0) || error("CYFIT_NOISE must be >= 0, got $noise")
    seed = parse(Int, cyfit_env("CYFIT_SEED", "1"))
    convname = lowercase(cyfit_env("CYFIT_CONV", "upwind"))
    convname in ("upwind", "central", "stokes") || error("CYFIT_CONV must be upwind, central or stokes")
    conv = convname != "stokes"
    convection = convname == "central" ? :central : :upwind
    st = parse.(Float64, split(cyfit_env("CYFIT_START", "0.2,1.0,0.95,2.0"), ','))
    length(st) == 4 || error("CYFIT_START must be eta_inf,lambda,n,a")
    fitG_s = strip(cyfit_env("CYFIT_FIT_G", "0"))
    fitG_s in ("0", "1") || error("CYFIT_FIT_G must be 0 or 1, got $fitG_s")
    fit_G = fitG_s == "1"
    forces = parse.(Float64, split(strip(cyfit_env("CYFIT_FORCES", "")), ','))
    (!isempty(forces) && all(g -> isfinite(g) && g > 0, forces)) ||
        error("CYFIT_FORCES must be a comma list of positive forces, got $(cyfit_env("CYFIT_FORCES", ""))")
    K = length(forces)
    factor = parse(Float64, cyfit_env("CYFIT_G_START_FACTOR", "0.8"))
    (isfinite(factor) && factor > 0) || error("CYFIT_G_START_FACTOR must be positive, got $factor")
    G_start = fit_G ? factor .* forces : copy(forces)
    xlaw_start = cy_x_of(st...)
    x_start = fit_G ? vcat(xlaw_start, log.(G_start)) : copy(xlaw_start)
    x_true = fit_G ? vcat(CY_X_TRUE, log.(forces)) : copy(CY_X_TRUE)
    backend = cyfit_backend()
    tag0 = "h$(round(Int, 1 / h))_$(backend.name)_flows$(K)" * (fit_G ? "_fitG" : "")
    (ratio == 1 && noise == 0) ||
        (tag0 *= "_d$(round(Int, 1 / data_h))" * (noise > 0 ? "_noise$(noise)_seed$(seed)" : ""))
    tag = cyfit_env("CYFIT_TAG", tag0)
    out = joinpath(cyfit_env("CYFIT_OUT", "out"), tag)
    mkpath(out)

    t_build = @elapsed cases = [constriction_problem(; h, P, law = cy_theta(xlaw_start), G = Gk, conv,
                                                     convection, nq, backend) for Gk in forces]
    t_solver = @elapsed M = cy_multi_setup(cases; atol_rel, fit_G)
    case = cases[1]
    nfluid = count(.!case.solid)
    @printf("CYFIT grid %d x %d (h = 1/%d, P = %d), fluid cells %d, unknowns %d per flow, backend %s, conv %s, %d flows\n",
            case.Nx, case.Ny, round(Int, 1 / case.h), P, nfluid, fv_nunknowns(case.prob), backend.name,
            convname, K)
    @printf("CYFIT body forces %s: true %s, start %s (factor %.3g)\n",
            fit_G ? "fitted, unknowns (ln eta_inf, ln lambda, n, a, ln G_1..ln G_$K)" :
                    "known (unknowns ln eta_inf, ln lambda, n, a)",
            join((@sprintf("%.6g", g) for g in forces), ", "), join((@sprintf("%.6g", g) for g in G_start), ", "),
            fit_G ? factor : 1.0)
    @printf("CYFIT build %.1f s, solvers %.1f s, Newton atol %s\n", t_build, t_solver,
            join((@sprintf("%.3e", F.atol) for F in M.flows), ", "))
    flush(stdout)

    # finer data grid, one flow after the other (true law, true G_k), each
    # restricted on the host and released before the next
    rds = Vector{Any}(nothing, K); t_fine = 0.0; P_data = P; nunk_data = 0
    if ratio > 1
        prevf = nothing
        for k in 1:K
            t0f = time()
            case_f = cy_data_case(cases[k], data_h; law = cy_theta(CY_X_TRUE))
            Ff = cy_fit_setup(case_f; atol = cy_atol(case_f; atol_rel), fit_G = true)
            P_data = case_f.P; nunk_data = fv_nunknowns(case_f.prob)
            @printf("CYFIT data grid k=%d (G %.6g): %d x %d (h = 1/%d, P = %d, ratio %d), unknowns %d, Newton atol %.3e\n",
                    k, forces[k], case_f.Nx, case_f.Ny, round(Int, 1 / case_f.h), case_f.P, ratio, nunk_data, Ff.atol)
            flush(stdout)
            xt = vcat(CY_X_TRUE, log(forces[k]))
            Uf = cy_true_state_from!(Ff, xt; steps, from = prevf)
            rds[k] = cy_restrict(cases[k], case_f, Uf)
            prevf = (Array(Uf), xt)
            Ff = nothing; Uf = nothing; case_f = nothing
            GC.gc()
            dt = time() - t0f; t_fine += dt
            @printf("CYFIT data grid k=%d solved and restricted in %.1f s: kept %d window cells, dropped %d\n",
                    k, dt, rds[k].kept, rds[k].dropped)
            flush(stdout)
        end
        prevf = nothing; GC.gc()
    end

    # fit grid: true state of every flow, then its start
    t_data = @elapsed Ustars = cy_multi_twin_data!(M, x_true, x_start; steps)
    dinfo = Vector{Any}(undef, K)
    for k in 1:K
        F = M.flows[k]
        if ratio > 1
            idx, clean, kept, dropped = rds[k].index, rds[k].data, rds[k].kept, rds[k].dropped
        else
            idx = cy_window(cases[k]); clean = Array(Ustars[k])[idx]; kept = length(idx) ÷ 2; dropped = 0
        end
        seed_k = cy_flow_seed(seed, k)
        noisy, sigma = cy_noisy(clean, noise; seed = seed_k)
        F.m = CYWindowMisfit(idx, noisy)
        J_floor = sum(abs2, noisy .- clean) / (2F.m.norm2)
        J_true = first(cy_loss(F.m, Ustars[k]))
        J_true_clean = first(cy_loss(CYWindowMisfit(idx, clean), Ustars[k]))
        # shear rate of the true flow (fit grid, true law and G_k) at the kept window cells
        gamma, gmethod = cy_cell_shear_rate(cases[k], Ustars[k], idx[1:2:end])
        dinfo[k] = (; kept, dropped, sigma, seed = seed_k, J_floor, J_true, J_true_clean,
                    gr = cy_range_stats(gamma), gmethod, umax = maximum(abs, clean))
        @printf("CYFIT data k=%d (G %.6g): %s, ratio %d, kept %d window cells, dropped %d; noise rel sd %.3g (sigma %.3e), seed %d (MersenneTwister, Julia %s), max |u,v| %.4g\n",
                k, forces[k], ratio > 1 ? "restricted from h = 1/$(round(Int, 1 / data_h))" : "same grid", ratio,
                kept, dropped, noise, sigma, seed_k, VERSION, dinfo[k].umax)
        @printf("CYFIT loss k=%d floor (noise only) %.6e, at the true parameters on the fit grid %.6e (noise-free data %.6e)\n",
                k, J_floor, J_true, J_true_clean)
    end
    J0s = [first(cy_loss(F.m, F.U)) for F in M.flows]
    J0 = sum(J0s)
    @printf("CYFIT twin data in %.1f s: %d observations in total, loss at start %.6e (per flow %s)\n", t_data,
            sum(length(F.m.index) for F in M.flows), J0, join((@sprintf("%.3e", j) for j in J0s), ", "))
    flush(stdout)

    hist = joinpath(out, "history.csv")
    io = open(hist, "w")
    println(io, join(vcat(["iteration", "loss", "grad_norm", "eta_inf", "lambda", "n", "a"],
                          fit_G ? ["G_$k" for k in 1:K] : String[], ["loss_$k" for k in 1:K],
                          ["newton_iterations", "seconds"]), ','))
    newton_total() = sum(F.newton_its for F in M.flows)
    t0 = time(); its_prev = Ref(newton_total())
    cb = (rec, M) -> begin
        th = cy_theta(rec.x)
        Gs = cy_forces(M, rec.x)
        # the last evaluation is the accepted point (BFGS evaluates, then accepts)
        Jk = M.xlast == rec.x ? M.Jlast : fill(NaN, K)
        dits = newton_total() - its_prev[]; its_prev[] = newton_total()
        t = time() - t0
        vals = vcat([@sprintf("%d", rec.iter), @sprintf("%.12e", rec.f), @sprintf("%.6e", rec.gnorm)],
                    [@sprintf("%.12e", v) for v in (th[2], th[3], th[5], th[4])],
                    fit_G ? [@sprintf("%.12e", g) for g in Gs] : String[],
                    [@sprintf("%.12e", j) for j in Jk], [@sprintf("%d", dits), @sprintf("%.3f", t)])
        println(io, join(vals, ','))
        flush(io)
        @printf("ITER %3d  loss %.6e  |g|inf %.3e  eta_inf %.6g  lambda %.6g  n %.6g  a %.6g%s  newton %d  evals %d  t %.1f s\n",
                rec.iter, rec.f, rec.gnorm, th[2], th[3], th[5], th[4],
                fit_G ? "  G " * join((@sprintf("%.6g", g) for g in Gs), ",") : "", dits, M.n_eval, t)
        flush(stdout)
    end
    res = try
        fit_cy_multi(M, x_start; maxiter, ftarget, gtol_rel, ftol, callback = cb)
    finally
        close(io)
    end
    t_fit = time() - t0
    Jf = copy(M.Jlast)

    th_t = cy_theta(CY_X_TRUE); th_s = cy_theta(x_start); th_f = cy_theta(res.x)
    rel = Dict{String,Any}("eta_inf" => th_f[2] / th_t[2] - 1, "lambda" => th_f[3] / th_t[3] - 1,
                           "n" => th_f[5] / th_t[5] - 1, "a" => th_f[4] / th_t[4] - 1)
    G_f = cy_forces(M, res.x)
    G_rel = G_f ./ forces .- 1
    le_f = cy_law_error(th_f, th_t)
    le_s = cy_law_error(th_s, th_t)
    # curve error on the shear rates the flows actually visit (true flows, kept window cells)
    lo_all = max(minimum(d.gr.min for d in dinfo), 1e-8); hi_all = maximum(d.gr.max for d in dinfo)
    lo_q = max(minimum(d.gr.p05 for d in dinfo), 1e-8); hi_q = maximum(d.gr.p95 for d in dinfo)
    le_u = cy_law_error(th_f, th_t; lo = lo_all, hi = hi_all)
    le_us = cy_law_error(th_s, th_t; lo = lo_all, hi = hi_all)
    le_q = cy_law_error(th_f, th_t; lo = lo_q, hi = hi_q)
    le_k = [cy_law_error(th_f, th_t; lo = max(d.gr.min, 1e-8), hi = d.gr.max) for d in dinfo]
    gm = dinfo[1].gmethod

    result = Dict{String,Any}(
        "true" => law_dict(th_t), "start" => law_dict(th_s), "final" => law_dict(th_f),
        "rel_err" => rel,
        "forces" => Dict{String,Any}("fitted" => fit_G, "true" => forces, "start" => G_start,
            "final" => G_f, "rel_err" => G_rel, "start_factor" => fit_G ? factor : 1.0),
        "shear_rate" => Dict{String,Any}(
            "definition" => "gamma = sqrt(2 S:S) of the fit-grid true flow (true law, true G_k) at the kept window cells",
            "method" => gm,
            "min" => [d.gr.min for d in dinfo], "p05" => [d.gr.p05 for d in dinfo],
            "median" => [d.gr.median for d in dinfo], "p95" => [d.gr.p95 for d in dinfo],
            "max" => [d.gr.max for d in dinfo], "cells" => [d.gr.cells for d in dinfo],
            "union_min" => lo_all, "union_max" => hi_all, "union_p05" => lo_q, "union_p95" => hi_q,
            "curve_max_rel_err_per_flow" => [e.max for e in le_k]),
        "viscosity_curve" => Dict{String,Any}("gamma_min" => le_f.lo, "gamma_max" => le_f.hi,
            "points" => le_f.npts, "spacing" => "log",
            "max_rel_err" => le_f.max, "median_rel_err" => le_f.median,
            "start_max_rel_err" => le_s.max, "start_median_rel_err" => le_s.median,
            "observed" => Dict{String,Any}("gamma_min" => lo_all, "gamma_max" => hi_all,
                "max_rel_err" => le_u.max, "median_rel_err" => le_u.median,
                "start_max_rel_err" => le_us.max, "start_median_rel_err" => le_us.median),
            "observed_p05_p95" => Dict{String,Any}("gamma_min" => lo_q, "gamma_max" => hi_q,
                "max_rel_err" => le_q.max, "median_rel_err" => le_q.median)),
        "loss" => Dict{String,Any}("start" => J0, "final" => res.f, "start_per_flow" => J0s,
            "final_per_flow" => Jf, "definition" =>
            "sum over flows of 0.5 sum (u - d)^2 / sum d^2 over u and v of the kept fluid cells with |x - 4| <= 1.5"),
        "optimizer" => Dict{String,Any}("method" => "BFGS (benchmarks/validation/gnf_calibration/bfgs.jl)",
            "stop" => String(res.stop), "iterations" => res.iterations, "n_fval" => res.n_fval,
            "n_fgrad" => res.n_fgrad, "n_fail" => res.n_fail,
            "x_names" => vcat(collect(CY_XNAMES), fit_G ? ["ln_G_$k" for k in 1:K] : String[]),
            "x_start" => x_start, "x_final" => res.x, "grad_x_final" => res.g, "maxiter" => maxiter),
        "grid" => Dict{String,Any}("h" => case.h, "Nx" => case.Nx, "Ny" => case.Ny, "P" => P,
            "nq" => nq, "fluid_cells" => nfluid, "unknowns_per_flow" => fv_nunknowns(case.prob),
            "observations" => [length(F.m.index) for F in M.flows],
            "domain" => "x in [0, 8] periodic, y in [0, 4 + 2 P h]",
            "walls" => "FVProfileWall y = P h + b(x) and y = P h + 4 - b(x), quadratic ghost, M3"),
        "physics" => Dict{String,Any}("G" => forces, "conv" => convname, "eps" => case.eps,
            "newton_atol" => [F.atol for F in M.flows]),
        "backend" => backend.name,
        "data" => Dict{String,Any}(
            "mode" => ratio > 1 ? "finer grid restricted to the fit grid" : "same grid",
            "h_data" => data_h, "ratio" => ratio, "P_data" => P_data, "unknowns_data" => nunk_data,
            "kept_cells" => [d.kept for d in dinfo], "dropped_cells" => [d.dropped for d in dinfo],
            "noise_rel_sd" => noise, "noise_sigma" => [d.sigma for d in dinfo],
            "noise_definition" => "additive Gaussian, independent per u and v entry, sd = noise_rel_sd * max |data| of that flow",
            "seed" => seed, "seeds_per_flow" => [d.seed for d in dinfo], "seed_rule" => "1000 seed + k",
            "rng" => "Random.MersenneTwister", "julia_version" => string(VERSION),
            "normalisation" => "per flow: sum of squares of its own noisy target",
            "loss_floor_noise" => [d.J_floor for d in dinfo], "loss_true_params" => [d.J_true for d in dinfo],
            "loss_true_params_noise_free" => [d.J_true_clean for d in dinfo], "seconds_data_grid" => t_fine,
            "ftarget" => ftarget, "ftol" => ftol),
        "timing" => Dict{String,Any}("build" => t_build, "solver" => t_solver, "twin_data" => t_data,
            "fit" => t_fit, "newton" => sum(F.t_newton for F in M.flows),
            "gradient" => sum(F.t_grad for F in M.flows), "wall" => time() - t_wall,
            "newton_iterations" => newton_total(), "evaluations" => M.n_eval,
            "gradients" => sum(F.n_grad for F in M.flows) ÷ K, "failed_evaluations" => M.n_fail))
    open(joinpath(out, "result.toml"), "w") do f
        TOML.print(f, result; sorted = true)
    end
    @printf("CYFIT stop %s after %d iterations: loss %.3e -> %.3e\n", res.stop, res.iterations, J0, res.f)
    for k in 1:K
        if fit_G
            @printf("CYFIT body force k=%d: true %.6g, start %.6g, fitted %.6g, rel err %+.2e\n", k, forces[k],
                    G_start[k], G_f[k], G_rel[k])
        else
            @printf("CYFIT body force k=%d: true %.6g (known, not fitted)\n", k, forces[k])
        end
    end
    @printf("CYFIT final eta_inf %.6g (%+.2e)  lambda %.6g (%+.2e)  n %.6g (%+.2e)  a %.6g (%+.2e)\n",
            th_f[2], rel["eta_inf"], th_f[3], rel["lambda"], th_f[5], rel["n"], th_f[4], rel["a"])
    @printf("CYFIT viscosity curve on gamma in [0.1, 10]: max rel err %.3e, median %.3e (start %.3e / %.3e)\n",
            le_f.max, le_f.median, le_s.max, le_s.median)
    for k in 1:K
        r = dinfo[k].gr
        @printf("CYFIT viscosity range k=%d (G %.6g): true-flow shear rate at %d kept cells min %.3e, p05 %.3e, median %.3e, p95 %.3e, max %.3e; curve max rel err on [min, max] %.3e\n",
                k, forces[k], r.cells, r.min, r.p05, r.median, r.p95, r.max, le_k[k].max)
    end
    @printf("CYFIT viscosity curve on the observed shear-rate union [%.3e, %.3e]: max rel err %.3e, median %.3e (start %.3e / %.3e); on [p05, p95] union [%.3e, %.3e]: max %.3e, median %.3e; shear rate from %s\n",
            lo_all, hi_all, le_u.max, le_u.median, le_us.max, le_us.median, lo_q, hi_q, le_q.max, le_q.median, gm)
    @printf("CYFIT final loss %.3e (per flow %s) vs loss floor (noise) %.3e and loss at the true parameters %.3e (noise-free data %.3e); dropped cells %s\n",
            res.f, join((@sprintf("%.3e", j) for j in Jf), ", "), sum(d.J_floor for d in dinfo),
            sum(d.J_true for d in dinfo), sum(d.J_true_clean for d in dinfo),
            join((string(d.dropped) for d in dinfo), ","))
    @printf("CYFIT outputs %s, %s; wall %.0f s\n", hist, joinpath(out, "result.toml"), time() - t_wall)
    flush(stdout)
    return res.stop === :linesearch && res.iterations == 0 ? 1 : 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(cyfit_main())
end
