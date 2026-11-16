include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
include(joinpath(@__DIR__, "..", "E6", "capture.jl"))
using KrakeNN, Random, LinearAlgebra

ctx = start_run("E6"; backend="CPU", precision="Float64",
    stopping="Original LBM bounds; FD h=1e-2,1e-3,1e-4,1e-5; FV atol=1e-13 rtol=0 maxit=20, perturbed maxit=12.")
records, failed = capture_tests(["test/analytical/lbm_law_test.jl",
    "test/analytical/lbm3d_law_test.jl", "test/analytical/incns_fv_densenet_test.jl"])
rows = Vector{Any}[]
for r in records
    if r.message in ("LBM law (c) adjoint vs FD", "LBM3D law (c) adjoint vs FD")
        solver = startswith(r.message, "LBM3D") ? "LBM3D" : "LBM2D"
        for (h, e) in zip(val(r, :steps), val(r, :rel_err))
            push!(rows, [solver, string(val(r, :direction)), h, e])
        end
    end
end
# The cited FV test only samples h=2e-4. Reuse its problem helper and public
# gradient/parameter calls to persist the required four-step sweep here.
for (hidden,act) in (((4,3),(:tanh,:softplus)),((5,),:sigmoid)), immersed in (false,true)
    law = DenseNet(2,hidden; activation=act,output=:exp)
    theta = law_init(law;rng=MersenneTwister(5)); theta[end] = log(0.3)
    p = _fvd_problem(law,theta;immersed)
    solver = fv_newton_solver(p); U = zeros(fv_nunknowns(p))
    fv_newton!(solver,U;atol=1e-13,rtol=0.0,maxit=20).converged ||
        error("E6 baseline FV solve failed")
    map = FVLawParameters(length(theta))
    obj = immersed ? FVWallForce(1;kind=:surface) :
        FVLinearFunctional([fv_index(p.grid,2,4,1)],[1.0])
    grad = fv_steady_gradient(solver,U,theta,obj;params=map,
        ws=fv_adjoint_workspace(solver,map;chunk=4)).grad
    perturbed = fv_newton_solver(p); rng = MersenneTwister(42)
    for k in 1:3
        direction = normalize(randn(rng,length(theta)))
        exact = dot(grad,direction)
        for h in (1e-2,1e-3,1e-4,1e-5)
            values = Float64[]
            for sign in (-1,1)
                fv_set_params!(perturbed,map,theta .+ sign*h.*direction)
                V = copy(U)
                fv_newton!(perturbed,V;atol=1e-13,rtol=0.0,maxit=12).converged ||
                    error("E6 perturbed FV solve failed")
                push!(values,fv_objective(obj,V,perturbed.prob))
            end
            err = abs((values[2]-values[1])/(2h)-exact)/max(abs(exact),eps(Float64))
            push!(rows,["FV "*string(hidden)*" immersed="*string(immersed),string(k),h,err])
        end
    end
end
finish_run(ctx, ["solver", "direction", "step", "relative_error"], rows;
    extra=Dict("failed_checks"=>failed, "fv_step_sweep"=>true,
               "status"=>isempty(failed) ? "complete" : "failed"))
assert_capture(rows, failed)
