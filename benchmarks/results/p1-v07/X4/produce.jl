include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using KrakeNN, CUDA

function main()
    ctx = start_run("X4"; backend="CUDA", precision="Float64",
        stopping="Fixed 40000 steps, Ny=32,64,128, Wi_wall=0.5; no steady convergence claim")
    rows = Any[]
    for Ny in (32,64,128)
        Fx, nu, beta = 1.5e-5, 0.1, 0.5
        lambda = 0.5 / (Fx / (2nu) * (Ny-1))
        # Measure the LBM comparator too; never reuse the old plotter's 25.9% constant.
        for method in ("FVFD", "LBM-CDE")
            kwargs = (; Nx=6,Ny,Nz=6,Fx,ν_s=beta*nu,ν_p=(1-beta)*nu,lambda,
                      max_steps=40000,backend=CUDABackend(),FT=Float64)
            elapsed = @elapsed r = method == "FVFD" ?
                KrakeNN.run_viscoelastic_fvfd_poiseuille_3d(; kwargs...,advection_scheme=:muscl_superbee) :
                KrakeNN.run_conformation_poiseuille_libb_3d(; kwargs...,tau_plus=1.0)
            u = r.profile
            shear = (u[5]-u[3])/2 # signed centred shear, station j=4
            ref = lambda*shear
            cxy = hasproperty(r,:Cxy_prof) ? r.Cxy_prof[4] : sum(r.C_xy[:,4,:])/36
            error_abs = abs(cxy-ref)
            error_metric = abs(ref) <= 1e-3 ? error_abs : error_abs/abs(ref)
            uref = [Fx/(2nu)*(j-0.5)*(Ny+0.5-j) for j in 1:Ny]
            push!(rows,(method,Ny,1/Ny,lambda,0.5,40000,cxy,ref,error_abs,
                        error_metric,maximum(u)/maximum(uref),all(isfinite,u)&&isfinite(cxy),elapsed))
            CUDA.reclaim()
        end
    end
    finish_run(ctx,["method","ny","h_over_H","lambda","Wi_wall","steps","Cxy",
        "Cxy_ref","near_wall_error_abs","near_wall_error","u_ratio","finite","wall_s"],rows)
end
main()
