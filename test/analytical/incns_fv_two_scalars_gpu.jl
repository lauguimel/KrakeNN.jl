# S2 CUDA/cuDSS Float64 parity, with exactly the energy-GPU guard semantics:
# unavailable CUDA/CUDSS skips locally, but fails with KRAKEN_REQUIRE_GPU=1.
# Frozen gates from incns_fv_energy_gpu.jl: residual/Jacobian <= 1e-12
# relative, converged state <= 1e-10 absolute, parameter gradient and adjoint
# residual <= 1e-10 relative. No timings or allocation claims are made here.
using Test, KrakeNN, LinearAlgebra
using KrakeNN.SparseArrays

const _FV2SA_GPU_OK = (try
    @eval Main using CUDA, CUDSS
    @eval Main CUDA.functional()
catch
    false
end) === true
const _FV2SA_REQUIRE_GPU = get(ENV, "KRAKEN_REQUIRE_GPU", "0") in ("1", "true")

if _FV2SA_GPU_OK && !isdefined(@__MODULE__, :_fv2sa_problem)
    include(joinpath(@__DIR__, "incns_fv_two_scalars_adjoint_test.jl"))
end

_fv2sa_gpu_host(J) = sparse(transpose(SparseMatrixCSC(size(J)...,
    Array(J.rowPtr), Array(J.colVal), Array(J.nzVal))))

@testset "FV two scalars adjoint (S2, CUDA Float64)" begin
    if !_FV2SA_GPU_OK
        if _FV2SA_REQUIRE_GPU
            @error "KRAKEN_REQUIRE_GPU=1 but CUDA/CUDSS is not functional"
            @test _FV2SA_GPU_OK
        else
            @info "Skipping S2 two-scalar GPU tests: CUDA/CUDSS not functional"
            @test_skip "S2 two-scalar GPU contract requires CUDA.functional()"
        end
    else
        CU = Main.CUDA
        _, theta = _fv2sa_model(); p = _fv2sa_problem(theta)
        sc = fv_newton_solver(p)
        sg = fv_newton_solver(p; to=CU.CuArray, linsolve=CUDABackendTag())
        U = _fv2sa_initial(p; perturbed=true); Ug = CU.CuArray(U)
        Rc = fv_residual(U, p); Rg = similar(Ug)
        fv_residual!(Rg, Ug, sg.prob)
        @test norm(Array(Rg)-Rc, Inf) <= 1e-12 * max(norm(Rc, Inf), 1.0)
        Jc = fv_jacobian!(sc, U); Jg = _fv2sa_gpu_host(fv_jacobian!(sg, Ug))
        @test Jc.colptr == Jg.colptr && rowvals(Jc) == rowvals(Jg)
        @test norm(nonzeros(Jg)-nonzeros(Jc), Inf) <=
            1e-12 * max(norm(nonzeros(Jc), Inf), 1.0)
        flow = vcat(_fv2sa_rows(p, 1), _fv2sa_rows(p, 2))
        @test norm(Jc[flow, _fv2sa_rows(p, 5)], Inf) > 0

        Uc = _fv2sa_initial(p); Ug = CU.CuArray(Uc)
        _fv2sa_solve!(sc, Uc); _fv2sa_solve!(sg, Ug)
        @test norm(Array(Ug)-Uc, Inf) <= 1e-10
        @test norm(Array(fv_residual(Ug, sg.prob))-fv_residual(Uc, p), Inf) <= 1e-10
        map = FVLawParameters(length(theta)); obj = _fv2sa_objective(p)
        wc = fv_adjoint_workspace(sc, map); wg = fv_adjoint_workspace(sg, map)
        rc = fv_steady_gradient(sc, Uc, theta, obj; params=map, ws=wc)
        rg = fv_steady_gradient(sg, Ug, theta, obj; params=map, ws=wg)
        @test _fv2sa_rel(rg.grad, rc.grad) <= 1e-10
        @test _fv2sa_rel(Array(rg.λ), Array(rc.λ)) <= 1e-10
        @test norm(transpose(_fv2sa_gpu_host(sg.J))*Array(rg.λ)-rg.gU) /
            norm(rg.gU) <= 1e-10
        @test norm(Array(rg.λ)[_fv2sa_rows(p, 5)]) > 1e-10
        duals = fv_steady_gradient(sg, Ug, theta, obj; params=map, ws=wg,
            law_gradient=:duals, finalize=false)
        @test _fv2sa_rel(rg.grad, duals.grad) <= 1e-12
        @test sg.n_factorize == 1
        @info "S2 CUDA parity" state=norm(Array(Ug)-Uc,Inf) gradient=_fv2sa_rel(rg.grad,rc.grad) adjoint=_fv2sa_rel(Array(rg.λ),Array(rc.λ))
    end
end
