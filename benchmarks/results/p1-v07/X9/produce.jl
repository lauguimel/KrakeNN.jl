include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using CUDA, TOML

function flatten!(rows, benchmark, path, value, index="")
    if value isa AbstractDict
        for key in sort!(collect(keys(value)))
            flatten!(rows, benchmark, isempty(path) ? key : path*"/"*key, value[key], index)
        end
    elseif value isa AbstractVector
        isempty(value) && push!(rows, (benchmark, path, index, "", "empty", "recorded"))
        for (i, element) in pairs(value)
            flatten!(rows, benchmark, path, element, isempty(index) ? string(i) : index*"/"*string(i))
        end
    else
        push!(rows, (benchmark, path, index, value, string(typeof(value)), "recorded"))
    end
end

function produce()
    CUDA.functional() || error("X9 requires CUDA")
    ctx = start_run("X9"; backend="CUDA", precision="Float64",
        stopping="Upstream frozen MMS/order, thermal extrusion and adjoint gates; exact subprocess environment preserved in manifest.")
    names = ["v0p_mms", "v0p_energy_mms", "v4_heated_duct", "i2_adjoint_measure"]
    rows = Any[]
    statuses = Dict{String,Any}()
    mktempdir() do scratch
        for name in names
            script = joinpath(repo(), "benchmarks", "fv3d", name*".jl")
            output = joinpath(scratch, name*".toml")
            log = joinpath(ctx.outdir, name*".log")
            # Scripts call exit(); a separate process prevents it from bypassing export.
            command = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) -e 'include(ARGS[1])' $script`
            process = open(log, "w") do io
                run(pipeline(ignorestatus(addenv(command, "FV3D_BACKEND"=>"cuda", "FV3D_OUT"=>output)), stdout=io, stderr=io))
            end
            statuses[name] = process.exitcode
            push!(rows, (name, "process_exit", "", process.exitcode, "Int", process.exitcode == 0 ? "passed" : "failed"))
            if isfile(output)
                flatten!(rows, name, "", TOML.parsefile(output))
            else
                push!(rows, (name, "result_file", "", "not written", "String", "unexecuted"))
            end
        end
        finish_run(ctx, ["benchmark","metric","index","value","value_type","status"], rows;
            extra=Dict("status"=>(all(==(0), values(statuses)) ? "complete" : "failed"),
                "child_exit_status"=>statuses,
                "fv3d_environment"=>Dict(k=>v for (k,v) in ENV if startswith(k,"FV3D_")),
                "scope"=>"Flow/energy MMS, heated duct and FV3D adjoint parity/cost; each upstream TOML leaf retained."))
    end
    all(==(0), values(statuses)) || error("X9 has failing subprocesses; canonical data retained")
end
produce()
