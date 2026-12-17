include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using KrakeNN, CUDA

module HomogeneousSource
using KrakeNN, CUDA
end

# Include the original functions, but not its automatic CPU sweeps or CSV writer.
# Base.include(mapexpr, module, path) is Julia's standard include transformation.
function homogeneous_definitions(ex)
    ex isa Expr || return :(nothing)
    ex.head in (:function,:using) && return ex
    if ex.head == :(=) && ex.args[1] isa Expr && ex.args[1].head == :call
        return ex
    end
    return :(nothing)
end
Base.include(homogeneous_definitions,HomogeneousSource,
    joinpath(repo(),"benchmarks/results/repro/ve-constitutive-models/make_csv.jl"))
# The only adaptations: allocation on CUDA and explicit host extraction of one cell.
@eval HomogeneousSource field3(v) = CUDA.fill(Float64(v),1,1,1)
@eval HomogeneousSource psi_values(psi) = ntuple(c->only(Array(psi[c])),6)

models(G,lambda) = [("oldroydb",LogConfOldroydB(G=G,λ=lambda)),
    ("fenep",LogConfFENEP(G=G,λ=lambda,L²=50.0)),
    ("giesekus",LogConfGiesekus(G=G,λ=lambda,α=0.2)),
    ("ptt",LogConfPTT(G=G,λ=lambda,ε=0.25,variant=:linear))]

function homogeneous(model,control,flow)
    grad = flow == "shear" ? HomogeneousSource.velocity_gradient(duxdy=control) :
           HomogeneousSource.velocity_gradient(duxdx=control,duydy=-control)
    return HomogeneousSource.run_to_steady(model,grad;lambda=1.0,dt=.02)
end

function main()
    ctx = start_run("X5";backend="CUDA",precision="Float64",
        stopping="Homogeneous: delta(psi)<1e-13 or 20000 steps at dt=.02; channel 10000 steps; imposed cross-slot 1500 steps")
    rows = Any[]
    for flow in ("shear","extension")
        controls = flow == "shear" ? (0.0,.05,.1,.2,.3,.5,.75,1.,1.5,2.,3.,4.,5.,7.,10.) :
                   (0.0,.05,.1,.15,.2,.25,.3,.35,.4,.43,.45,.47,.48,.49)
        for (name,model) in models(1.0,1.0), control in controls
            r = homogeneous(model,control,flow)
            c = r.C
            push!(rows,(flow,name,control,NaN,NaN,NaN,c[1],c[2],c[4],c[6],
                c[1]+c[4]+c[6],c[1]-c[4],r.steps,r.delta,r.delta<1e-13))
        end
    end
    lambda = 1/(1.5e-5/(2*0.1)*31)
    for (name,model) in models(0.05/lambda,lambda)
        r = KrakeNN.run_viscoelastic_fvfd_poiseuille_3d(;
            Nx=6,Ny=32,Nz=6,Fx=1.5e-5,ν_s=.05,ν_p=nothing,lambda,
            polymer_model=model,max_steps=10000,FT=Float64,
            backend=CUDABackend(),advection_scheme=:muscl_superbee)
        for j in 1:32
            push!(rows,("channel",name,1.0,NaN,(j-.5)/32,r.profile[j]/maximum(r.u_analytical),
                r.Cxx_prof[j],r.Cxy_prof[j],r.Cyy_prof[j],r.Czz_prof[j],
                r.Cxx_prof[j]+r.Cyy_prof[j]+r.Czz_prof[j],r.N1_prof[j],
                r.completed_steps,NaN,all(isfinite,r.profile)))
        end
        CUDA.reclaim()
    end
    for (name,model) in models(.05/70,70.0)
        r = KrakeNN.run_viscoelastic_fvfd_extensional_3d(;
            Nx=32,Ny=32,Nz=4,epsilon_dot=.005,ν_s=.05,ν_p=nothing,lambda=70.0,
            polymer_model=model,max_steps=1500,FT=Float64,backend=CUDABackend(),
            velocity_mode=:imposed,advection_scheme=:muscl_superbee)
        for j in 1:32,i in 1:32
            cxx,cxy,cyy,czz = r.C_xx[i,j,3],r.C_xy[i,j,3],r.C_yy[i,j,3],r.C_zz[i,j,3]
            push!(rows,("crossslot",name,.35,(i-16.5)/32,(j-16.5)/32,NaN,
                cxx,cxy,cyy,czz,cxx+cyy+czz,cxx-cyy,r.completed_steps,NaN,
                all(isfinite,(cxx,cxy,cyy,czz))))
        end
        CUDA.reclaim()
    end
    finish_run(ctx,["flow","model","control","x_over_L","y_over_H","u_over_U",
        "Cxx","Cxy","Cyy","Czz","trace_C","N1","steps","delta_psi","finite_or_converged"],rows)
end
main()
