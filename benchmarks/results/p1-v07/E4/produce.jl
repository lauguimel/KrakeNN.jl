include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using TOML, SHA
# The missing reference producer is not replaced with historical fields.
reference_root = get(ENV,"EVIDENCE_E4_REFERENCE_ROOT","")
isempty(reference_root) && error("E4 needs new export: set EVIDENCE_E4_REFERENCE_ROOT to release-generated 300x100/ and 600x200/ E5 export directories; see README")
release_commit = if isfile(joinpath(repo(),"COMMIT"))
    strip(read(joinpath(repo(),"COMMIT"),String))
else
    strip(read(Cmd(["git","-C",repo(),"rev-parse","HEAD"]),String))
end
get(ENV,"EVIDENCE_E4_REFERENCE_COMMIT","") == release_commit ||
    error("E4 reference commit must equal the measured release commit")
for grid in ("300x100","600x200")
    isfile(joinpath(reference_root,grid,"case.toml")) ||
        error("Missing E4 $grid/case.toml; no guessed exporter path is used")
end
ENV["KRAKEN_E5_BACKEND"] = "cuda"
ENV["KRAKEN_E5_INIT"] = "zero"
include(joinpath(repo(),"benchmarks","fv_thermal","e5_compare.jl"))
ctx = start_run("E4"; backend="CUDA", precision="Float64",
    stopping="E5Compare.stage3 original thermal-continuation criteria; zero start; fd=false (comparison only).")
rows = Vector{Any}[]
input_hashes = Dict{String,String}()
converged = Ref(true)
for grid in ("300x100","600x200")
    dir = joinpath(reference_root,grid)
    for file in readdir(dir)
        path = joinpath(dir,file)
        isfile(path) && (input_hashes[grid*"/"*file] = bytes2hex(sha256(read(path))))
    end
    cs = E5Compare.load_case(dir)
    result = E5Compare.stage3(cs; outdir=nothing,fd=false)
    ok = result["converged"]; converged[] &= ok
    if ok
        push!(rows,[grid,cs.Nx,cs.Ny,result["m_fv"],result["m_lbm"],
            abs(result["m_ratio_fv_over_lbm"]-1),ok,result["seconds_continuation"]])
    else
        push!(rows,[grid,cs.Nx,cs.Ny,missing,missing,missing,ok,result["seconds_continuation"]])
    end
end
finish_run(ctx,["grid","Nx","Ny","mean_rise_fv_K","mean_rise_reference_K",
    "relative_mean_rise_gap","converged","wall_s"],rows;
    extra=Dict("reference_commit"=>release_commit,"reference_sha256"=>input_hashes,
               "status"=>converged[] ? "complete" : "failed"))
converged[] || error("E4 comparison saved with nonconverged cases")
