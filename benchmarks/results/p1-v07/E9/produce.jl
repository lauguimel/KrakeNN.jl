# Matched constant-law baseline: all kernels evaluate the same viscosity.
include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using KrakeNN, CUDA, CUDSS, Statistics
CUDA.functional() || error("E9 requires CUDA")
const E9_NU = 0.3
const E9_FORMULA = CarreauYasuda(E9_NU,E9_NU,1.0,2.0,1.0)
function e9_network(width,depth)
    law = DenseNet(1,ntuple(_->width,depth);activation=:tanh,output=:exp)
    # Runtime weights on the device, not type-level constants. Same viscosity
    # as the formula for every shear rate, with no training/accuracy confound.
    theta = zeros(law_nparams(law)); theta[end] = log(E9_NU)
    return law,theta
end
function e9_timed(f)
    CUDA.synchronize()
    t = @elapsed begin
        value = f()
        CUDA.synchronize()
    end
    return value,t
end
function e9_fv(N,width,depth,kind,rows)
    law,theta = e9_network(width,depth)
    visc = kind == "network" ? FVLawViscosity(law,theta;eps=1e-3) : FVGNFViscosity(E9_FORMULA,1e-3)
    p = fv_steady_problem(N,N;h=1.0,
        bc=(W=:periodic,E=:periodic,S=:wall,N=:wall),
        source=(x,y)->(0.02,0.0,0.0),viscosity=visc)
    s = fv_newton_solver(p;to=CUDA.CuArray,linsolve=CUDABackendTag())
    U = CUDA.zeros(Float64,fv_nunknowns(p)); R = similar(U)
    fv_residual!(R,U,s.prob); fv_jacobian!(s,U); CUDA.synchronize()
    times = Float64[]
    for _ in 1:5
        _,t = e9_timed(()->fv_jacobian!(s,U)); push!(times,t)
    end
    push!(rows,["FV2D",N,width,depth,law_nparams(law),kind,"jacobian_update",
                median(times),1,true,CUDA.total_memory()-CUDA.free_memory()])
    # Warm the Newton solve, then reset the state to rest for the measured solve.
    fv_newton!(s,U;atol=1e-12,rtol=0.0,maxit=40); CUDA.synchronize()
    fill!(U,0)
    st,ts = e9_timed(()->fv_newton!(s,U;atol=1e-12,rtol=0.0,maxit=40))
    push!(rows,["FV2D",N,width,depth,law_nparams(law),kind,"converged_solve",
                ts,st.iterations,st.converged,CUDA.total_memory()-CUDA.free_memory()])
    return st.converged
end
function e9_lbm(N,width,depth,kind,rows)
    law,theta = e9_network(width,depth)
    closure = kind == "network" ?
        LBMLawViscosity(law,CUDA.CuArray(theta);eps=1e-3,nu_scale=1.0,gamma_scale=Float64(N)^2) :
        E9_FORMULA
    solid = falses(2N,N)
    kw = (;is_solid=solid,closure,Fx=1/N^3,check_every=1000,fused=true,
          backend=CUDA.CUDABackend())
    run_gnf_periodic_steady(;max_steps=10,tol=0.0,kw...); CUDA.synchronize()
    samples = Float64[]
    for _ in 1:5
        _,t = e9_timed(()->run_gnf_periodic_steady(;max_steps=2000,tol=0.0,kw...))
        push!(samples,t/2000)
    end
    push!(rows,["LBM2D",N,width,depth,law_nparams(law),kind,"fused_step",
                median(samples),2000,true,CUDA.total_memory()-CUDA.free_memory()])
    r,t = e9_timed(()->run_gnf_periodic_steady(;max_steps=300000,tol=1e-10,kw...))
    push!(rows,["LBM2D",N,width,depth,law_nparams(law),kind,"converged_solve",
                t,r.steps,r.converged,CUDA.total_memory()-CUDA.free_memory()])
    return r.converged
end
ctx = start_run("E9";backend="CUDA",precision="Float64",
    stopping="FV Newton atol=1e-12 rtol=0 maxit=40; LBM steady tol=1e-10 max_steps=300000 check_every=1000; five warm update samples.")
Ns = parse.(Int,split(get(ENV,"EVIDENCE_E9_N","64,128,256"),','))
rows = Vector{Any}[]
all_converged = Ref(true)
for N in Ns
    # Retain all 12 FV architectures from nn_law_gpu.jl and a matched formula
    # record for each pair. The LBM source architecture is width=8,depth=2.
    for depth in (2,3,4),width in (8,16,32,64),kind in ("formula","network")
        all_converged[] &= e9_fv(N,width,depth,kind,rows)
        GC.gc(); CUDA.reclaim()
    end
    for kind in ("formula","network")
        all_converged[] &= e9_lbm(N,8,2,kind,rows)
        GC.gc(); CUDA.reclaim()
    end
end
finish_run(ctx,["solver","N","width","depth","network_nparams","law","metric",
    "seconds","iterations_or_steps","converged","device_used_bytes"],rows;
    extra=Dict("status"=>all_converged[] ? "complete" : "failed","grid_sizes"=>Ns,
    "comparison"=>"exactly matched constant nu=0.3; not a nonlinear-law equivalence claim",
    "timing_scope"=>"warm kernels; excludes problem/solver construction; includes synchronized public call and returned host results",
    "lbm_step_scope"=>"run_gnf_periodic_steady fixed 2000-step call divided by 2000; includes setup/extraction amortization"))
all_converged[] || error("E9 saved nonconverged cases; total-solve ratios must not be reported as converged costs")
