include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using KrakeNN, CUDA, Random, LinearAlgebra

# Same setup and public stages as cost_gnf3d_adjoint.jl, with full-precision export.
function produce()
    CUDA.functional() || error("E13 requires a functional CUDA GPU")
    Ns = parse.(Int, split(get(ENV, "KRAKEN_GNF3D_N", "32,64"), ','))
    tol = parse(Float64, get(ENV, "KRAKEN_GNF3D_TOL", "1e-10"))
    atol = parse(Float64, get(ENV, "KRAKEN_GNF3D_ATOL", "1e-10"))
    maxsteps = parse(Int, get(ENV, "KRAKEN_GNF3D_MAXSTEPS", "300000"))
    restart = parse(Int, get(ENV, "KRAKEN_GNF3D_RESTART", "200"))
    solvers = Symbol.(split(get(ENV, "KRAKEN_GNF3D_SOLVERS", "gmres,kstep"), ','))
    ctx = start_run("E13"; backend="CUDA", precision="Float64",
        stopping="forward tol=$tol; max_steps=$maxsteps; check_every=500; adjoint tol=$atol; GMRES restart=$restart, maxiter=50000")
    net = DenseNet(1, (8, 8); activation=:tanh, output=:exp, scale=(5.0,))
    theta = law_init(net; rng=MersenneTwister(3)) .* 10
    theta[end] = log(0.1)
    rows = Any[]
    failed = false
    for N in Ns
        solid = falses(N, N, N)
        solid[:, 1, :] .= true; solid[:, N, :] .= true
        c = (N + 1) / 2
        for k in 1:N, j in 1:N, i in 1:N
            (i-c)^2 + (j-c)^2 + (k-c)^2 <= (N/6)^2 && (solid[i,j,k] = true)
        end
        solid = Array{Bool}(solid)
        fl = .!solid; nfl = count(fl); F = (1.0/N^3, 0.0, 0.0)
        cld = LBMLawViscosity(net, CuArray(theta); eps=1e-3, nu_scale=1.0, gamma_scale=Float64(N)^2)
        be = CUDABackend()
        run_gnf3d_periodic_steady(; is_solid=solid, closure=cld, F, tol=0.0, max_steps=10, backend=be)
        CUDA.synchronize()
        tf = @elapsed begin
            r = run_gnf3d_periodic_steady(; is_solid=solid, closure=cld, F, tol, max_steps=maxsteps, check_every=500, backend=be)
            CUDA.synchronize()
        end
        gnf3d_linearise(r.f[1:2,1:2,1:2,:], r.tau[1:2,1:2,1:2], solid[1:2,1:2,1:2], cld, F)
        tl = @elapsed lin = gnf3d_linearise(r.f, r.tau, solid, cld, F)
        to = @elapsed begin
            op = GNF3DStepOperator(lin; backend=be)
            CUDA.synchronize()
        end
        trhs = @elapsed begin
            gux = zeros(size(solid)); gux[fl] .= N/nfl; z = zeros(size(solid))
            b = similar(op.chat, op.n)
            copyto!(b, gnf3d_velocity_rhs(lin, (gux, z, z)))
            CUDA.synchronize()
        end
        for solver in solvers
            kw = solver === :gmres ? (; tol=atol, restart, maxiter=50000) : (; tol=atol)
            ta = @elapsed begin
                lambda, _, info = gnf3d_adjoint_solve(op, b; solver, kw...)
                CUDA.synchronize()
            end
            # Include sensitivity assembly: the historical timer omitted this stage.
            ts = @elapsed sensitivity = gnf3d_nu_sensitivity(lin, lambda)
            tg = @elapsed gradient = gnf3d_law_gradient(lin, sensitivity, cld)
            failed |= !r.converged || !info.converged
            gradient_time = tl + to + trhs + ta + ts + tg
            push!(rows, (N, String(solver), tf, tl, to, trhs, ta, ts, tg, gradient_time,
                gradient_time/tf, r.steps, r.converged, info.iters, info.relres,
                info.converged, norm(gradient)))
        end
        GC.gc(); CUDA.reclaim()
    end
    finish_run(ctx, ["N","solver","forward_s","linearise_s","operator_copy_s","objective_rhs_s","adjoint_s",
        "sensitivity_s","pullback_s","gradient_total_s","gradient_over_forward","steps",
        "forward_converged","adjoint_iterations","adjoint_relres","adjoint_converged","gradient_norm"], rows;
        extra=Dict("status"=>(failed ? "failed" : "complete"),
            "timing_scope"=>"All stages include first-call costs except the explicit forward and tiny linearisation warmups; no claim of steady-state warm timings."))
    failed && error("E13 has nonconverged forward/adjoint solves; canonical data retained")
end
produce()
