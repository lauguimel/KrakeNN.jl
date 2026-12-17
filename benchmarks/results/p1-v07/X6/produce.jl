include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using KrakeNN, CUDA, DelimitedFiles

function main()
    ctx = start_run("X6"; backend="CUDA", precision="Float64",
        stopping="300000 steps per Wi, drag averaged over last 60000, stride=200; finite status retained")
    refpath = joinpath(repo(),"benchmarks/results/rheotool_compare/viscoelastic/rheotool_cd_vs_wi.csv")
    ref,_ = readdlm(refpath,',',Any,'\n';header=true)
    rows = Any[]
    for wi in (0.1,0.5,1.0)
        elapsed = @elapsed r = KrakeNN.run_viscoelastic_logfv_cylinder_coupled_2d(;
            radius=50,H=200,L_up=15.0,L_down=15.0,nu_s=0.59*0.15,
            nu_p=0.41*0.15,lambda=wi*50/0.003,polymer_model=:oldroydb,L_max=10.0,
            u_mean=0.003,Fx_body=0.0,bsd_fraction=1.0,polymer_substeps=:auto,
            subcycle_relative_tolerance=0.01,max_deformation_increment=0.05,
            max_memory_deformation_increment=0.07,max_polymer_substeps=64,
            max_steps=300000,avg_window=60000,drag_stride=200,diagnostic_stride=0,
            embedded_geometry=:qwall,embedded_gradient=false,embedded_advection=false,
            embedded_force=false,embedded_drag=false,advection_scheme=:muscl_superbee,
            wall_bc=:halfwayBB,embedded_circle_samples=32,force_boundary_fill=:bc_aware,
            backend=CUDABackend(),T=Float64)
        k = findfirst(i->Float64(ref[i,1])==wi,axes(ref,1))
        k === nothing && error("missing RheoTool reference Wi=$wi")
        reference = Float64(ref[k,2])
        push!(rows,(wi,r.Cd,reference,(r.Cd-reference)/reference,r.Cd_s,r.Cd_p,
                    r.completed_steps,r.first_nonfinite_step,r.first_nonfinite_field,
                    isfinite(r.Cd)&&r.first_nonfinite_step==0,elapsed))
        CUDA.reclaim()
    end
    finish_run(ctx,["Wi","Cd","Cd_reference","relative_error","Cd_s","Cd_p",
        "steps","first_nonfinite_step","first_nonfinite_field","finite","wall_s"],rows;
        extra=Dict("reference_file"=>refpath,"radius_lu"=>50,"beta"=>0.59,"Re"=>1.0))
end
main()
