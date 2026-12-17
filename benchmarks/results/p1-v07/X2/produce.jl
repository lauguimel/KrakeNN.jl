include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using KrakeNN, CUDA
include(joinpath(repo(), "examples", "geometry_stl", "make_sphere_stl.jl"))

function main()
    ctx = start_run("X2"; backend="CUDA", precision="Float64",
        stopping="Fixed steps per case: smoke 8000; blockage sweep 30000,30000,36000,40000; no convergence assertion")
    backend = CUDABackend()
    rows = Any[]
    # Exact list from bench/geometry_stl/sphere_drag_convergence.jl:33–41.
    cases = [("smoke_R8",8,160,80,8000), ("R16_blk20",16,384,160,30000),
             ("R16_blk14",16,384,224,30000), ("R16_blk10",16,384,320,36000),
             ("R16_blk08",16,384,400,40000)]
    mktempdir() do scratch
        for (label,R,Nx,Nyz,steps) in cases
            stl = joinpath(scratch, label * ".stl")
            krk = joinpath(scratch, label * ".krk")
            write_sphere_stl(stl; radius=Float64(R), cx=Float64(Nx÷3),
                cy=Float64(Nyz÷2), cz=Float64(Nyz÷2),
                latitudes=max(48,6R), longitudes=max(96,12R))
            nu = 0.04 * 2R / 20
            write(krk, """
Simulation drag_$(label) D3Q19
Domain L = $Nx x $Nyz x $Nyz N = $Nx x $Nyz x $Nyz
Physics nu = $nu
Obstacle sph wall=libb stl(file = "$stl")
Boundary west velocity(ux = 0.04, uy = 0)
Boundary east pressure(rho = 1.0)
Boundary south wall
Boundary north wall
Run $steps steps
""")
            elapsed = @elapsed res = run_simulation(load_kraken(krk); backend, T=Float64)
            push!(rows, (label,R,Nx,Nyz,2R/Nyz,20.0,steps,res.Cd,res.Fx,res.A,
                         count(res.is_solid),elapsed))
            CUDA.reclaim()
        end
    end
    finish_run(ctx, ["case","radius_lu","nx","nyz","blockage","Re","steps",
        "Cd","Fx","frontal_area","solid_cells","wall_s"], rows)
end
main()
