include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using CUDA, CUDSS, DelimitedFiles

function produce()
    CUDA.functional() || error("X11 requires CUDA for the full suite GPU contracts")
    ctx = start_run("X11"; backend="CUDA", precision="suite-defined Float32/Float64",
        stopping="All default suite assertions; KRAKEN_REQUIRE_GPU=1; five Enzyme files isolated with --check-bounds=auto; no gate thresholds changed.")
    phases = ["suite", "platform/calibration_test.jl", "platform/calibration_nufield_test.jl",
        "ad/test_ad_sensitivity.jl", "ad/test_ad_ve_sensitivity.jl", "ad/test_ad_ve_fd_check.jl"]
    rows = Any[]; statuses = Dict{String,Any}()
    mktempdir() do scratch
        for (index, phase) in pairs(phases)
            output = joinpath(scratch, "phase-$index.csv")
            log = joinpath(ctx.outdir, "phase-$index.log")
            command = `$(Base.julia_cmd()) --startup-file=no --check-bounds=auto --project=$(dirname(Base.active_project())) $(joinpath(@__DIR__, "collector.jl")) $phase $output`
            command = addenv(command, "KRAKEN_REQUIRE_GPU"=>"1", "KRAKEN_ONLY"=>"",
                "KRAKEN_AD_ONLY"=>"false", "KRAKEN_INCNS_ONLY"=>"false",
                "KRAKEN_SKIP_AD"=>"false", "KRAKEN_SKIP_VE3D"=>"false",
                "JULIA_CUDA_USE_COMPAT"=>"false")
            process = open(log, "w") do io
                run(pipeline(ignorestatus(command), stdout=io, stderr=io))
            end
            statuses[phase] = process.exitcode
            if isfile(output)
                records, _ = readdlm(output, ','; header=true)
                append!(rows, [collect(r) for r in eachrow(records)])
            else
                push!(rows, (phase, "test/"*phase, "collector process", "unexecuted", 0,
                    "No structured output; child exit=$(process.exitcode); see phase-$index.log"))
            end
            process.exitcode == 0 || push!(rows, (phase, "test/"*phase, "process", "failed", 1, "exit=$(process.exitcode)"))
        end
        finish_run(ctx, ["phase","file","testset","status","count","detail"], rows;
            extra=Dict("status"=>(all(==(0), values(statuses)) ? "complete" : "failed"),
                "child_exit_status"=>statuses,
                "coverage"=>"Default full suite plus available CUDA records; optional-gated unvisited literal includes remain unexecuted. Experimental/heavy gates follow recorded environment.",
                "test_environment"=>Dict(k=>v for (k,v) in ENV if startswith(k,"KRAKEN_")),
                "recording_limitations"=>"Custom testset changes reporting only; not a substitute for official Pkg.test CI approval. Only literal include calls are instrumented."))
    end
    all(==(0), values(statuses)) || error("X11 has failed child phases; structured records retained")
end
produce()
