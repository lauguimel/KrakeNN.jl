#!/usr/bin/env julia
# Docs example "Cylinder radius found from its drag, with a .krk file"
# (docs/src/examples/krk_cylinder_radius_fit.md): the case file
# examples/sensitivity_cylinder.krk returns the drag coefficient Cd of a
# cylinder in a channel and its derivative dCd/dR with respect to the radius;
# a few lines of Julia call it with a new radius each time (Newton's method)
# until Cd matches a measured value. Illustration, not a validation result.
# CPU only, Float64 (the shape-sensitivity path runs on CPU in Float64 and needs
# Enzyme).
#
# Case (all from the .krk file, unchanged): D2Q9 lattice Boltzmann, 48 × 16
# nodes, parabolic inlet `ux = 4 U y (H − y)/H²` (peak speed U = 0.05),
# pressure outlet, walls top and bottom, ν = 0.05, cylinder centred at
# (12, 8) of radius R (`Define R`), steady state to tol 1e-9, then one adjoint
# solve (GMRES) gives dCd/dR (`Sensitivity { qoi = drag, wrt = radius }`).
# `run_simulation(file; R = r)` overrides `Define R`.
#
# Measurement. Cd at R = KR_R_TRUE, computed by the same file (synthetic,
# noise-free unless KR_NOISE > 0: Gaussian noise of KR_NOISE × Cd, seed 1).
#
# Fit. Newton on the residual r(R) = Cd(R) − Cd_meas: R ← R − r / (dCd/dR),
# step capped at KR_MAX_STEP. Stops when |r| ≤ KR_RTOL × Cd_meas, when a step
# is below 1e-6, or after KR_ITERS iterations.
#
# Gradient check. KR_GRAD_CHECK=1 (default): central finite difference of Cd
# at the start radius with step KR_FD_H (0.05, as in the shape-sensitivity
# test), compared with the adjoint dCd/dR (GRADCHECK line). The derivative is
# that of a smooth piece of Cd(R): when R changes which lattice links the wall
# cuts, Cd(R) can kink, and a finite difference across a kink differs.
#
# Sweep. KR_SWEEP_N (11) radii from KR_SWEEP_LO (3.0) to KR_SWEEP_HI (5.0),
# Cd and dCd/dR at each (for the figure; the fit does not use them).
#
# Output (KR_OUT, default <this folder>/output):
#   krk_radius_fit_iterations.csv  iter, R, Cd, dCd_dR, residual_rel
#   krk_radius_fit_sweep.csv       R, Cd, dCd_dR, cut_links, solid_nodes, ok
#   krk_radius_fit_summary.toml    case, measurement, fit, gradient check, timings
#   Figure: plot_krk_radius_fit.py (Python, krakendark) reads these files.
#
# Environment (defaults in brackets):
#   KR_R_TRUE (4.4)  KR_R_START (3.75)  KR_NOISE (0)  KR_ITERS (12)
#   KR_RTOL (1e-5)  KR_MAX_STEP (0.5)  KR_FD_H (0.05)  KR_GRAD_CHECK (1)
#   KR_SWEEP_N (11)  KR_SWEEP_LO (3.0)  KR_SWEEP_HI (5.0)  KR_OUT

using KrakeNN
using Enzyme            # provides the reverse passes of the shape sensitivity
using Printf, Random, TOML

const KR_REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const KR_KRK = joinpath(KR_REPO, "examples", "sensitivity_cylinder.krk")

kr_int(name, d) = parse(Int, get(ENV, name, string(d)))
kr_float(name, d) = parse(Float64, get(ENV, name, string(d)))

"Cd and dCd/dR of the .krk case at radius R."
function kr_eval(R)
    t = @elapsed res = run_simulation(KR_KRK; R = R)
    return (; Cd = Float64(res.qoi_value), dCd = Float64(res.gradient), cut = res.forward.cut_links,
            solid = res.forward.solid_nodes, steps = res.n_iter, adj_iters = res.solver.n_iter, t)
end

function kr_csv(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join([x isa AbstractFloat ? @sprintf("%.10g", x) : string(x) for x in r], ","))
        end
    end
end

function kr_main()
    t_all = time()
    out = abspath(get(ENV, "KR_OUT", joinpath(@__DIR__, "output")))
    mkpath(out)
    Rt = kr_float("KR_R_TRUE", 4.4)
    R0 = kr_float("KR_R_START", 3.75)
    noise = kr_float("KR_NOISE", 0.0)
    niter = kr_int("KR_ITERS", 12)
    rtol = kr_float("KR_RTOL", 1e-5)
    cap = kr_float("KR_MAX_STEP", 0.5)
    setup = load_kraken(KR_KRK)
    @printf("krk_radius_fit: file %s, grid %d x %d, true radius %.4g, start radius %.4g, noise %.3g, julia %s\n",
            relpath(KR_KRK, KR_REPO), setup.domain.Nx, setup.domain.Ny, Rt, R0, noise, VERSION)
    flush(stdout)

    # ---------------------------------------------------------------- measurement
    tr = kr_eval(Rt)
    Cdm = tr.Cd * (1 + noise * randn(MersenneTwister(1)))
    @printf("   truth: R %.4g, Cd %.8g (measured %.8g), dCd/dR %.6g, %d steps, %d adjoint iterations, %.1f s (first call includes compilation)\n",
            Rt, tr.Cd, Cdm, tr.dCd, tr.steps, tr.adj_iters, tr.t)
    flush(stdout)

    # ---------------------------------------------------------------- gradient check
    gcheck = Dict{String,Any}()
    st = kr_eval(R0)
    @printf("   start: R %.4g, Cd %.8g, dCd/dR %.6g, cut links %d, %.1f s\n", R0, st.Cd, st.dCd, st.cut, st.t)
    flush(stdout)
    if get(ENV, "KR_GRAD_CHECK", "1") == "1"
        hfd = kr_float("KR_FD_H", 0.05)
        ep = kr_eval(R0 + hfd); em = kr_eval(R0 - hfd)
        fd = (ep.Cd - em.Cd) / (2hfd)
        rel = abs(fd - st.dCd) / max(abs(st.dCd), eps(Float64))
        @printf("GRADCHECK dCd/dR at R %.4g: adjoint % .8e  finite differences % .8e  rel.diff %.2e  (cut links %d / %d / %d)\n",
                R0, st.dCd, fd, rel, em.cut, st.cut, ep.cut)
        flush(stdout)
        gcheck = Dict{String,Any}("rel_diff" => [rel], "step" => hfd, "directions" => 1, "R" => R0,
                                  "adjoint" => st.dCd, "fd" => fd,
                                  "same_cut_links" => (em.cut == st.cut == ep.cut))
    end

    # ---------------------------------------------------------------- Newton on Cd(R) = Cd_meas
    rows = Vector{Vector{Any}}()
    R = R0; e = st
    stop = "maxiter"
    t_fit = time()
    for it in 0:niter
        r = e.Cd - Cdm
        push!(rows, Any[it, R, e.Cd, e.dCd, r / Cdm])
        @printf("ITER %3d  R %.8f  Cd %.8g  dCd/dR %.6g  residual %+.3e  t %.1f s\n", it, R, e.Cd, e.dCd, r / Cdm,
                time() - t_fit)
        flush(stdout)
        if abs(r) <= rtol * abs(Cdm)
            stop = "target"; break
        end
        it == niter && break
        e.dCd != 0 || (stop = "zero_derivative"; break)
        ΔR = clamp(-r / e.dCd, -cap, cap)
        if abs(ΔR) < 1e-6
            stop = "step"; break
        end
        R += ΔR
        e = kr_eval(R)
    end
    t_fitall = time() - t_fit
    nits = rows[end][1]
    @printf("SUMMARY stop %s after %d Newton steps, radius %.8f (true %.8f, rel.err %+.3e), Cd residual %+.3e\n",
            stop, nits, R, Rt, R / Rt - 1, rows[end][5])
    @printf("TIMINGS fit %.1f s\n", t_fitall)
    flush(stdout)

    # ---------------------------------------------------------------- sweep (figure only)
    nsw = kr_int("KR_SWEEP_N", 11)
    sweep = Vector{Vector{Any}}()
    if nsw > 0
        for Rs in range(kr_float("KR_SWEEP_LO", 3.0), kr_float("KR_SWEEP_HI", 5.0); length = nsw)
            row = try
                q = kr_eval(Rs)
                @printf("   sweep R %.4f: Cd %.8g dCd/dR %.6g cut links %d solid nodes %d %.1f s\n", Rs, q.Cd, q.dCd,
                        q.cut, q.solid, q.t)
                Any[Rs, q.Cd, q.dCd, q.cut, q.solid, 1]
            catch err
                err isa InterruptException && rethrow()
                println("   [sweep R $Rs] ", first(sprint(showerror, err), 200))
                Any[Rs, NaN, NaN, 0, 0, 0]
            end
            push!(sweep, row)
            flush(stdout)
        end
    end

    # ---------------------------------------------------------------- output
    kr_csv(joinpath(out, "krk_radius_fit_iterations.csv"), ["iter", "R", "Cd", "dCd_dR", "residual_rel"], rows)
    kr_csv(joinpath(out, "krk_radius_fit_sweep.csv"), ["R", "Cd", "dCd_dR", "cut_links", "solid_nodes", "ok"], sweep)
    summary = Dict{String,Any}(
        "case" => Dict{String,Any}("krk" => relpath(KR_KRK, KR_REPO), "Nx" => setup.domain.Nx,
                                   "Ny" => setup.domain.Ny, "cx" => Float64(setup.user_vars[:cx]),
                                   "cy" => Float64(setup.user_vars[:cy]), "U" => Float64(setup.user_vars[:U]),
                                   "nu" => Float64(setup.physics.params[:nu])),
        "measurement" => Dict{String,Any}("R_true" => Rt, "Cd_true" => tr.Cd, "Cd_measured" => Cdm,
                                          "noise_rel" => noise),
        "fit" => Dict{String,Any}("method" => "Newton on Cd(R) - Cd_measured", "stop" => stop,
                                  "iterations" => nits, "R_start" => R0, "R" => R, "R_rel_err" => R / Rt - 1,
                                  "residual_rel" => rows[end][5]),
        "timings" => Dict{String,Any}("truth_first_call" => tr.t, "fit" => t_fitall,
                                      "wall_total" => time() - t_all),
        "julia" => string(VERSION))
    isempty(gcheck) || (summary["grad_check"] = gcheck)
    open(io -> TOML.print(io, summary; sorted = true), joinpath(out, "krk_radius_fit_summary.toml"), "w")
    @printf("TIMINGS wall total %.1f s\n", time() - t_all)
    println("outputs in ", out)
    println("PASS krk_radius_fit")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(kr_main())
end
