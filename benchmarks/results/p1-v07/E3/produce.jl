# Export the direct-cuDSS cavity case using the same public calls as c4_gpu.jl.
include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using KrakeNN, CUDA, CUDSS, Statistics
CUDA.functional() || error("E3 requires CUDA and direct cuDSS")
ctx = start_run("E3"; backend="CUDA", precision="Float64",
    stopping="Cavity Re=100 from rest; Newton atol=1e-12 rtol=1e-13 maxit=40; 5 hot gradients per objective/map.")
Ns = parse.(Int, split(get(ENV,"EVIDENCE_E3_N","512,1024"),','))
rows = Vector{Any}[]
for N in Ns
    # Direct cuDSS is explicit; no Krylov backend is substituted.
    p = fv_steady_problem(N,N; nu=0.01,
        boundary_velocity=(side,x,y)->side === :N ? (1.0,0.0) : (0.0,0.0))
    solver = fv_newton_solver(p; to=CUDA.CuArray, linsolve=CUDABackendTag())
    U = CUDA.zeros(Float64,fv_nunknowns(p))
    CUDA.synchronize()
    tf = @elapsed begin
        stats = fv_newton!(solver,U; atol=1e-12,rtol=1e-13,maxit=40)
        CUDA.synchronize()
    end
    for (iteration, residual) in enumerate(stats.history)
        push!(rows,[N,"residual",iteration-1,"","",residual,"residual_2norm"])
    end
    push!(rows,[N,"forward_s",0,"","",tf,"s"])
    push!(rows,[N,"forward_converged",0,"","",stats.converged,"bool"])
    push!(rows,[N,"forward_iterations",0,"","",stats.iterations,"count"])
    push!(rows,[N,"device_used_after_forward",0,"","",
        CUDA.total_memory()-CUDA.free_memory(),"bytes"])
    stats.converged || error("E3 Newton did not converge at N=$N")
    profile = LineProfile(:u,[(N÷2,j) for j in 1:max(1,N÷16):N])
    objs = (("lid drag",FVWallForce(1;region=:N)),
            ("profile misfit",FVStateObs(p,profile,zeros(length(profile.indices)))))
    maps = (("uniform nu",FVUniformViscosity(),[0.01]),
            ("lid speed",FVSideVelocity(p,:N),[1.0]),
            ("nu field",FVViscosityField(),nothing))
    for (mname,map,theta) in maps, (oname,obj) in objs
        CUDA.synchronize()
        first_time = @elapsed begin
            first_grad = fv_steady_gradient(solver,U,theta,obj;params=map)
            CUDA.synchronize()
        end
        ws = fv_adjoint_workspace(solver,map)
        fv_steady_gradient(solver,U,theta,obj;params=map,ws,finalize=false)
        CUDA.synchronize()
        hot = Float64[]
        for _ in 1:5
            push!(hot,@elapsed begin
                fv_steady_gradient(solver,U,theta,obj;params=map,ws,finalize=false)
                CUDA.synchronize()
            end)
        end
        allocated = CUDA.@allocated fv_steady_gradient(solver,U,theta,obj;params=map,ws,finalize=false)
        metrics = (("first_gradient_s",first_time,"s"),("hot_gradient_s",median(hot),"s"),
            ("hot_over_forward",median(hot)/tf,"1"),("hot_device_bytes",allocated,"bytes"),
            ("objective_s",first_grad.t_objective,"s"),("finalize_s",first_grad.t_finalize,"s"),
            ("transpose_s",first_grad.t_solve,"s"),("parameter_s",first_grad.t_param,"s"),
            ("explicit_s",first_grad.t_explicit,"s"))
        for (metric,value,unit) in metrics
            push!(rows,[N,metric,0,mname,oname,value,unit])
        end
        allocated == 0 || error("E3 hot gradient allocated device bytes")
    end
    push!(rows,[N,"symbolic_analysis_count",0,"","",solver.n_factorize,"count"])
    solver.n_factorize == 1 || error("E3 unexpectedly rebuilt symbolic analysis")
    solver = nothing; U = nothing
    GC.gc(); CUDA.reclaim()
end
finish_run(ctx,["N","metric","index","parameter_map","objective","value","unit"],rows;
    extra=Dict("linear_solver"=>"direct cuDSS","Re"=>100,"grid_sizes"=>Ns,
    "memory_note"=>"sampled used bytes, not peak/high-water mark"))
