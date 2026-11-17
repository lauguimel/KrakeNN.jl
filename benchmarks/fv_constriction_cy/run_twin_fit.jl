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

function cyfit_main()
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

if abspath(PROGRAM_FILE) == @__FILE__
    exit(cyfit_main())
end
