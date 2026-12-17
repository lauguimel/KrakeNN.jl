# Run on an RTX A6000; see README for the command. Cost of one finite-volume adjoint
# gradient against one forward solve on an example of the paper, the periodic
# constriction of Sunol et al. at h = 1/32 (256 x 136, 104450 unknowns), CUDA +
# cuDSS, Float64. It calls the library and the case code of the release archive
# unchanged (benchmarks/fv_constriction_cy/common.jl); nothing is redefined.
#
# Stage protocol, after benchmarks/results/p1-v07/E13/produce.jl (the LBM cost run
# of Fig. 6): a warm-up of every stage on a small grid
# (h = 1/8) first, then each stage timed on its own with a device synchronisation,
# forward and gradient in the same process on the same GPU. The gradient is the sum
# of its stages:
#   objective  window misfit and dJ/dU on the host (cy_loss_grad_u)
#   workspace  fv_adjoint_workspace of FVLawParameters(5) (first call of a fit)
#   finalize   re-assembly of the exact Jacobian at U + numeric refactorisation
#   solve      transposed cuDSS solve + one refinement step
#   param      law-parameter cotangent -lambda' dR/dtheta (FVLawParameters)
#   wsG        fv_adjoint_workspace of FVUniformSource(1) (body force)
#   G          body-force cotangent from the same lambda (as cy_source_cotangent!)
#   copy       device -> host copy of the law cotangent
# A second gradient right after, with both workspaces reused (the regime inside a
# fit), is timed the same way.
# Forward = Newton solver construction (pattern, colouring, cuDSS analysis) plus
# Newton with pseudo-transient continuation from rest at the evaluation law (the
# :rest_ptc settings of cy_newton!); if it does not converge, the fallback is the
# continuation route of the fit (cy_true_state!) and the row says so.
# Evaluation point: the true law (eta_inf 0.02, lambda 5, n 0.7, a 2) at G = 5.
# Data (so that the gradient is not zero): the same-grid state at the fit start
# law of the paper runs (eta_inf 0.2, lambda 1, n 0.95, a 1.5), solved beforehand,
# not timed.
#
#   KRAKEN_SRC=<extracted archive> COST_OUT=<dir> julia --project=<env> time_constriction_gradient.jl
# Environment: COST_H (1/32), COST_REPS (3), COST_WARM_H (1/8), COST_COMMIT
# (written to the manifest; the caller checks it against the archive).
using CUDA, CUDSS          # top-level: an @eval inside a function hits the world-age trap
CUDA.functional() || error("CUDA not functional")
CUDA.allowscalar(false)
using KrakeNN, LinearAlgebra, Printf, Statistics, TOML
const SRC = ENV["KRAKEN_SRC"]
include(joinpath(SRC, "benchmarks", "fv_constriction_cy", "common.jl"))

parse_h(s) = occursin('/', s) ? (/)(parse.(Float64, split(strip(s), '/'))...) : parse(Float64, s)
const OUT = get(ENV, "COST_OUT", "out")
const H = parse_h(get(ENV, "COST_H", "1/32"))
const WARM_H = parse_h(get(ENV, "COST_WARM_H", "1/8"))
const REPS = parse(Int, get(ENV, "COST_REPS", "3"))
const BE = (; name = "cuda", to = CUDA.CuArray, linsolve = CUDABackendTag(), sync = () -> CUDA.synchronize())
const X_EVAL = copy(CY_X_TRUE)
const X_DATA = cy_x_of(0.2, 1.0, 0.95, 1.5)

newcase(h) = constriction_problem(; h, P = 4, law = CY_THETA_TRUE, G = CY_G, backend = BE)

"Misfit data: the same-grid state at X_DATA (continuation from the near-Newtonian law)."
function data_misfit(h)
    case = newcase(h)
    F = cy_fit_setup(case)
    Ud = cy_true_state!(F, X_DATA)
    m = cy_misfit(case, Ud)
    F = nothing; GC.gc(); CUDA.reclaim()
    return m
end

function one_rep(h, m)
    GC.gc(); CUDA.reclaim(); CUDA.synchronize()
    sync = BE.sync
    case = newcase(h)
    atol = cy_atol(case)
    # ---------------- forward
    t_solver = @elapsed (s = cy_solver(case); sync())
    U = BE.to(zeros(fv_nunknowns(case.prob)))
    t_newton = @elapsed (st = fv_newton!(s, U; atol, rtol = 1e-12, maxit = 200, dtau0 = 0.1, dtau_max = 1e4); sync())
    route = "rest_ptc"
    newton_its = st.iterations
    converged = cy_accepted(st, atol)
    if !converged
        F = cy_fit_setup(case)
        t_cont = @elapsed (cy_true_state!(F, X_EVAL); sync())
        s, U = F.s, F.U
        route = "rest_ptc failed after $(st.iterations) it; continuation (cy_true_state!)"
        t_solver, t_newton = 0.0, t_cont
        newton_its = F.newton_its
        converged = true
    end
    t_forward = t_solver + t_newton
    fv_residual!(s.R, U, s.prob); sync()
    _, _, rinf_fwd = KrakeNN._fv_norms(s.norms, s.R)
    # ---------------- gradient (twice: first call, then workspaces reused)
    pmap = FVLawParameters(5); theta = cy_theta(X_EVAL); srcmap = FVUniformSource(1)
    ws = nothing; wsG = nothing
    rows = NamedTuple[]
    for call in 1:2
        t_obj = @elapsed ((J, gU) = cy_loss_grad_u(m, U, length(U)))
        t_ws = 0.0
        if ws === nothing
            t_ws = @elapsed (ws = fv_adjoint_workspace(s, pmap; chunk = 4); sync())
        end
        cot, ast = fv_steady_adjoint(s, U, gU; params = pmap, θ = theta, ws)
        sync()
        t_wsG = 0.0
        if wsG === nothing
            t_wsG = @elapsed (wsG = fv_adjoint_workspace(s, srcmap; chunk = 1); sync())
        end
        cotG = nothing
        t_G = @elapsed begin
            copyto!(wsG.λ, ast.λ)
            cotG = KrakeNN._fv_param_cotangent!(wsG, srcmap, s, U, [CY_G])
            sync()
        end
        g = nothing
        t_copy = @elapsed (g = Vector{Float64}(Array(cot)))
        total = t_obj + t_ws + ast.t_finalize + ast.t_solve + ast.t_param + t_wsG + t_G + t_copy
        push!(rows, (; call, J, t_obj, t_ws, t_finalize = ast.t_finalize, t_solve = ast.t_solve,
                     t_param = ast.t_param, t_wsG, t_G, t_copy, total,
                     transpose_relres = ast.transpose_relres, residual_inf = ast.residual_inf,
                     grad = vcat(g, Float64(Array(cotG)[1]))))
    end
    return (; h, Nx = case.Nx, Ny = case.Ny, unknowns = fv_nunknowns(case.prob), route, converged,
            newton_its, atol, rinf_fwd, t_solver, t_newton, t_forward, rows)
end

function report(io, r, rep)
    for g in r.rows
        vals = Any[rep, g.call, r.h, r.Nx, r.Ny, r.unknowns, "\"" * r.route * "\"", r.converged, r.newton_its,
                   r.atol, r.rinf_fwd, r.t_solver, r.t_newton, r.t_forward, g.J, g.t_obj, g.t_ws,
                   g.t_finalize, g.t_solve, g.t_param, g.t_wsG, g.t_G, g.t_copy, g.total,
                   g.total - g.t_ws - g.t_wsG, g.total / r.t_forward, g.total / r.t_newton,
                   g.transpose_relres, g.residual_inf, norm(g.grad), g.grad...]
        println(io, join(string.(vals), ","))
    end
    flush(io)
end

law_dict_eval() = (t = cy_theta(X_EVAL); Dict("eta0" => t[1], "eta_inf" => t[2], "lambda" => t[3], "a" => t[4], "n" => t[5]))

function main()
    mkpath(OUT)
    t_start = time()
    println("GPU: ", CUDA.name(CUDA.device()), "  CUDA.jl ", pkgversion(CUDA), "  CUDSS.jl ", pkgversion(CUDSS),
            "  KrakeNN ", pkgversion(KrakeNN), "  Julia ", VERSION, "  threads ", Threads.nthreads())
    println("KrakeNN loaded from ", pathof(KrakeNN))
    println("== warm-up at h = $(WARM_H) (every stage once; not reported)"); flush(stdout)
    tw = @elapsed begin
        mw = data_misfit(WARM_H)
        rw = one_rep(WARM_H, mw)
    end
    @printf("warm-up done in %.1f s (route %s, forward %.3f s, gradient %.3f s)\n", tw, rw.route,
            rw.t_forward, rw.rows[1].total)
    println("== data at h = $(H): state at the fit start law, not timed"); flush(stdout)
    td = @elapsed m = data_misfit(H)
    @printf("data solved in %.1f s, %d observations\n", td, length(m.index))
    csv = joinpath(OUT, "cost.csv")
    open(csv, "w") do io
        println(io, "rep,call,h,Nx,Ny,unknowns,forward_route,forward_converged,newton_iterations,newton_atol,forward_residual_inf,solver_build_s,newton_s,forward_s,J,objective_s,workspace_s,finalize_s,transpose_solve_s,param_cotangent_s,workspace_G_s,G_cotangent_s,copy_s,gradient_total_s,gradient_without_workspaces_s,gradient_over_forward,gradient_over_newton,transpose_relres,adjoint_residual_inf,grad_norm,dJ_deta0,dJ_detainf,dJ_dlambda,dJ_da,dJ_dn,dJ_dG")
        for rep in 1:REPS
            r = one_rep(H, m)
            report(io, r, rep)
            g1, g2 = r.rows
            @printf("rep %d: forward %.3f s (solver %.3f + Newton %.3f, %d it, %s, ||R||inf %.2e, atol %.2e) | gradient first %.3f s (obj %.3f ws %.3f fin %.3f solve %.3f param %.3f wsG %.3f G %.3f copy %.3f) ratio %.3f | second %.3f s ratio %.3f | Jt relres %.1e\n",
                    rep, r.t_forward, r.t_solver, r.t_newton, r.newton_its, r.route, r.rinf_fwd, r.atol,
                    g1.total, g1.t_obj, g1.t_ws, g1.t_finalize, g1.t_solve, g1.t_param, g1.t_wsG, g1.t_G, g1.t_copy,
                    g1.total / r.t_forward, g2.total, g2.total / r.t_forward, g1.transpose_relres)
            flush(stdout)
        end
    end
    man = Dict{String,Any}(
        "script" => "runs/v08-map/fv-gradient-cost/time_constriction_gradient.jl",
        "commit" => get(ENV, "COST_COMMIT", "unset"),
        "gpu" => CUDA.name(CUDA.device()), "julia" => string(VERSION),
        "cuda_jl" => string(pkgversion(CUDA)), "cudss_jl" => string(pkgversion(CUDSS)),
        "krakenn" => string(pkgversion(KrakeNN)), "krakenn_path" => pathof(KrakeNN),
        "h" => H, "warm_h" => WARM_H, "reps" => REPS, "precision" => "Float64",
        "eval_law" => law_dict_eval(), "data_law_x" => X_DATA, "G" => CY_G,
        "process_wall_s" => time() - t_start,
        "timing_scope" => "Warm-up of every stage at warm_h first; each stage synchronised; forward = solver build + Newton from rest; gradient call 1 builds the adjoint workspaces, call 2 reuses them.")
    open(io -> TOML.print(io, man), joinpath(OUT, "manifest.toml"), "w")
    println("wrote ", csv)
    println("COST DONE wall ", round(time() - t_start; digits = 1), " s")
end
main()
