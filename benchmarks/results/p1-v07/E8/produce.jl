include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
include(joinpath(@__DIR__, "..", "E6", "capture.jl"))
using KrakeNN, CUDA, CUDSS, LinearAlgebra, Random
using KrakeNN.SparseArrays
CUDA.functional() || error("E8 requires CUDA")
ENV["KRAKEN_REQUIRE_GPU"] = "1"
ENV["KRAKEN_NNLAW_CPU_SMOKE"] = "0"
ENV["KRAKEN_GNF3D_CPU_SMOKE"] = "0"
ctx = start_run("E8";backend="CUDA",precision="Float64 (Float32 products informational)",
    stopping="Unmodified four GPU parity test files, required GPU; explicit FV transpose residual on 12x12 direct-cuDSS cavity.")
records, failed = capture_tests(["test/analytical/nn_law_lbm_gpu.jl",
    "test/analytical/gnf3d_adjoint_gpu.jl","test/analytical/nn_law_gpu.jl",
    "test/analytical/incns_fv_adjoint_gpu.jl"])
rows = Vector{Any}[]
for r in records
    config = join([string(k)*"="*string(v) for (k,v) in sort!(collect(r.values);by=first)
        if k in (:case,:fused,:project,:hidden,:act,:oname,:mname)],"; ")
    checks = if r.message in ("LBM DenseNet forward parity","GNF3D GPU forward parity")
        ((:relative,1e-12),)
    elseif r.message == "LBM DenseNet gradient parity"
        ((:relative,1e-8),)
    elseif r.message == "GNF3D GPU product parity"
        ((:jvp,1e-13),(:vjp,1e-13))
    elseif r.message == "GNF3D GPU gradient parity"
        ((:gmres,1e-8),(:kstep,1e-8))
    elseif r.message == "GNF3D GPU Float32 vjp (no gate)"
        ((:relative,missing),)
    elseif r.message == "DenseNet CPU/GPU gradient parity"
        ((:relative,1e-10),)
    elseif r.message == "C4 GPU parity"
        ((:rel,1e-8),)
    else
        ()
    end
    for (key,bound) in checks
        push!(rows,[r.source,r.message,config,string(key),val(r,key),bound,
            ismissing(bound) ? "informational" : "gated"])
    end
end
# The existing transposed-solve assertion prints no residual, so persist it
# explicitly through the public API rather than treating a pass as zero error.
N = 12
p = fv_steady_problem(N,N;nu=(x,y)->0.01*(1+x*y),
    boundary_velocity=(side,x,y)->side === :N ? (1.0,0.0) : (0.0,0.0))
s = fv_newton_solver(p;to=CUDA.CuArray,linsolve=CUDABackendTag())
U = CUDA.zeros(Float64,fv_nunknowns(p))
st = fv_newton!(s,U;atol=1e-14,rtol=1e-15,maxit=40)
fv_newton_finalize!(s,U)
b = randn(MersenneTwister(3),length(U)); x = similar(U)
lin_solve!(x,s.cache,CUDA.CuArray(b);transpose=true)
J = sparse(transpose(SparseMatrixCSC(size(s.J)...,Array(s.J.rowPtr),Array(s.J.colVal),Array(s.J.nzVal))))
rel = norm(transpose(J)*Array(x)-b)/norm(b)
push!(rows,["public FV API","FV transposed solve","12x12 cavity; direct cuDSS","relative_residual",rel,1e-10,"gated"])
ok = isempty(failed) && st.converged && rel<1e-10
finish_run(ctx,["source","check","configuration","component","relative_error","bound","scope"],rows;
    extra=Dict("failed_checks"=>failed,"status"=>ok ? "complete" : "failed",
    "scope_note"=>"FV network terms and transposed solve checked separately; Float32 products informational"))
assert_capture(rows,failed)
ok || error("E8 explicit transpose residual or convergence check failed")
