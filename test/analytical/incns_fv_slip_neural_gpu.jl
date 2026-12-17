# CUDA/cuDSS joint learned bulk/slip contract (Float64, explicit GPU opt-in).
# Frozen pre-run gates (2026-11-18): same slip CPU/CUDA state/gradient targets
# as incns_fv_slip_gpu.jl (1e-10/1e-8 relative), 1e-12 for Jacobian arithmetic
# parity, 1e-6 for GPU full-resolve directional FD. No runtime validation has
# established these targets yet; GPU execution remains required before merge.
using SparseArrays
isdefined(@__MODULE__, :_sln_joint_case) ||
    include(joinpath(@__DIR__, "incns_fv_slip_neural.jl"))
isdefined(@__MODULE__, :_SLGPU_READY) ||
    include(joinpath(@__DIR__, "incns_fv_slip_gpu.jl"))

_sln_gpu_host(J) = sparse(transpose(SparseMatrixCSC(size(J)...,
    Array(J.rowPtr),Array(J.colVal),Array(J.nzVal))))

@testset "FV neural slip: CUDA joint bulk/slip (opt-in)" begin
    if !_SLGPU_READY
        if _SLGPU_REQUIRED
            @test _SLGPU_READY
        else
            @test_skip "Requires explicit GPU opt-in and functional CUDA/cuDSS"
        end
    else
        CU = Main.CUDA
        CU.allowscalar(false)
        p, theta, pm = _sln_joint_case()
        sc = fv_newton_solver(p)
        sg = fv_newton_solver(p; to=CU.CuArray, linsolve=CUDABackendTag())
        Uc = zeros(fv_nunknowns(p)); Ug = CU.CuArray(Uc)
        opts = (; atol=1e-13, rtol=0.0, maxit=30)
        @test fv_newton!(sc,Uc;opts...).converged
        @test fv_newton!(sg,Ug;opts...).converged
        @test norm(Array(Ug)-Uc,Inf) <= 1e-10*norm(Uc,Inf)
        @test norm(fv_residual(Array(Ug),p),Inf) <= 1e-10
        # Compare at the SAME state so state/linear-solver errors are excluded.
        Jc = copy(fv_jacobian!(sc,Uc))
        Jg = _sln_gpu_host(fv_jacobian!(sg,CU.CuArray(Uc)))
        @test norm(Jg-Jc,Inf) <= 1e-12*max(norm(Jc,Inf),1.0)
        obj = fv_flow_rate(p,1)
        rc = fv_steady_gradient(sc,Uc,theta,obj;params=pm)
        rg = fv_steady_gradient(sg,Ug,theta,obj;params=pm)
        @test norm(rg.grad-rc.grad,Inf) <= 1e-8*norm(rc.grad,Inf)
        # A dual host parameter slice must be transferred to a device array;
        # the slip parameters remain an immutable isbits kernel argument.
        D = ForwardDiff.Dual{KrakeNN.FVParamTag,Float64,4}
        pd = fv_param_problem(pm,sg.prob,D.(theta))
        @test pd.visc.theta isa CU.CuArray{D}
        @test isbitstype(typeof(pd.slip.law))
        @test Array(pd.visc.theta) == D.(theta[1:law_nparams(p.visc.law)])
        nb = law_nparams(p.visc.law); ns = length(theta)-nb
        db = [normalize(collect(1.0:nb)); zeros(ns)]
        ds = [zeros(nb); normalize(collect(1.0:ns))]
        for direction in (db,ds,normalize(db+ds))
            step = 1e-4
            values = map((-1.0,1.0)) do sign
                fv_set_params!(sg,pm,theta.+sign*step.*direction)
                V = copy(Ug)
                @test fv_newton!(sg,V;opts...).converged
                fv_objective(obj,Array(V),p)
            end
            fd = (values[2]-values[1])/(2step)
            exact = dot(rg.grad,direction)
            @test abs(fd-exact) <= 1e-6*max(abs(exact),eps())
        end
        fv_set_params!(sg,pm,theta)
    end
end
