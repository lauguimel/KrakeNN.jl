include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
include(joinpath(@__DIR__, "..", "E6", "capture.jl"))
using KrakeNN, ProtoBuf, LinearAlgebra
ctx = start_run("E5"; backend="CPU", precision="Float64 (Float32 ONNX fixtures)",
    stopping="ONNX relative bound=1e-6; FV atol=1e-12 rtol=0 maxit=20; contraction/duals relative bound=1e-12.")
# Includes the supported/unsupported import tests and their independent wire encoder.
records, failed = capture_tests(["test/platform/onnx_law_test.jl"])
rows = Vector{Any}[]
for model in ("mlp_tanh","mlp_norm_softplus_exp")
    law, theta = load_onnx_law(joinpath(repo(),"test","fixtures","onnx",model*".onnx"))
    xs, ys = _onnx_ref(model)
    for i in eachindex(ys)
        predicted = law_value(law,Tuple(xs[i]),theta)
        err = abs(predicted-ys[i])/max(abs(ys[i]),1)
        push!(rows,[model,"import",i,predicted,ys[i],err])
    end
end
law, theta = load_onnx_law(joinpath(repo(),"test","fixtures","onnx","mlp_norm_softplus_exp.onnx"))
N = 12
f1 = [0.2*(i-0.5)+0.1*(j-0.5) for i in 1:N,j in 1:N]
f2 = [0.1*(i-0.5)-0.2*(j-0.5) for i in 1:N,j in 1:N]
p = fv_steady_problem(N,N;h=1.0,bc=(W=:periodic,E=:periodic,S=:wall,N=:wall),
    source=(x,y)->(0.02,0.0,0.0),viscosity=FVLawViscosity(law,theta,(f1,f2);eps=1e-3))
s = fv_newton_solver(p); U = zeros(fv_nunknowns(p))
st = fv_newton!(s,U;atol=1e-12,rtol=0.0,maxit=20)
map = FVLawParameters(length(theta)); ws = fv_adjoint_workspace(s,map;chunk=4)
obj = FVLinearFunctional([fv_index(p.grid,2,4,1)],[1.0])
a = fv_steady_gradient(s,U,theta,obj;params=map,ws)
b = fv_steady_gradient(s,U,theta,obj;params=map,ws,law_gradient=:duals,finalize=false)
gap = norm(a.grad-b.grad)/max(norm(a.grad),norm(b.grad),eps(Float64))
push!(rows,["FV CPU","converged",0,st.converged,1,missing])
push!(rows,["FV CPU","gradient_norm",0,norm(a.grad),missing,missing])
push!(rows,["FV CPU","contraction_vs_duals",0,norm(a.grad-b.grad),norm(b.grad),gap])
finish_run(ctx,["model","metric","sample","value","reference","relative_error"],rows;
    extra=Dict("failed_checks"=>failed,"fv_converged"=>st.converged,"fv_iterations"=>st.iterations,
    "gradient_finite"=>all(isfinite,a.grad),"gradient_norm"=>norm(a.grad),
    "status"=>isempty(failed) && st.converged && gap<=1e-12 && all(isfinite,a.grad) && norm(a.grad)>0 ? "complete" : "failed"))
assert_capture(rows,failed)
st.converged && gap <= 1e-12 && all(isfinite,a.grad) && norm(a.grad)>0 ||
    error("E5 FV solve or gradient bound failed")
