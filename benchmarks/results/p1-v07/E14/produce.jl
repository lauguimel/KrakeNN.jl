include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using CUDA, DelimitedFiles, TOML, SHA

function merge_hardware_runs(paths)
    length(paths) == 2 || error("usage: produce.jl --merge A100/E14 H100/E14")
    ctx = start_run("E14";backend="CPU",precision="Float64,Float32",
        stopping="Merge only: exactly one A100 and one H100 dataset from the same release commit")
    rows, records = Any[],Any[]
    expected_header = nothing
    hardware_seen = Set{String}()
    for path in paths
        manifest_path = joinpath(path,"manifest.toml")
        manifest = TOML.parsefile(manifest_path)
        manifest["id"] == "E14" || error("not an E14 manifest: $path")
        manifest["commit"] == ctx.manifest["commit"] || error("mixed release commits: $path")
        get(manifest,"producer_exit_code",-1) == 0 || error("incomplete source run: $path")
        get(manifest,"status","") == "complete" || error("source manifest is not complete: $path")
        csv_path = joinpath(path,"data.csv")
        bytes2hex(sha256(read(csv_path))) == manifest["data_sha256"] || error("source data checksum mismatch: $path")
        data,header = readdlm(csv_path,',',Any,'\n';header=true)
        columns = String.(vec(header))
        expected_header === nothing && (expected_header = columns)
        columns == expected_header || error("different throughput CSV schemas")
        gpucol,precisioncol = findfirst(==("gpu_name"),columns),findfirst(==("precision"),columns)
        (gpucol === nothing || precisioncol === nothing) && error("missing hardware/precision columns")
        names = Set(String.(data[:,gpucol]))
        length(names) == 1 || error("one hardware run must contain exactly one GPU name")
        name = only(names)
        card = occursin("A100",name) ? "A100" : occursin("H100",name) ? "H100" : error("unexpected GPU $name")
        card in hardware_seen && error("duplicate card $card")
        push!(hardware_seen,card)
        precisions = Set(String.(data[:,precisioncol]))
        all(p->p in precisions,("Float64","Float32")) || error("both precisions required for $card")
        append!(rows,[Tuple(data[i,:]) for i in axes(data,1)])
        push!(records,Dict("source_directory"=>abspath(path),"hardware"=>name,
            "data_sha256"=>bytes2hex(sha256(read(csv_path))),
            "manifest_sha256"=>bytes2hex(sha256(read(manifest_path))),"manifest"=>manifest))
    end
    hardware_seen == Set(["A100","H100"]) || error("A100 and H100 both required")
    finish_run(ctx,expected_header,rows;extra=Dict("hardware_runs"=>records,"merge_only"=>true))
end

function main()
    script = joinpath(repo(),"benchmarks/throughput/throughput.jl")
    isfile(script) || error("E14 needs perf/lbm3d-throughput merged AND benchmarks/throughput/throughput.jl imported from the performance worktree; see README")
    ctx = start_run("E14";backend="CUDA",precision="Float64,Float32",
        stopping="Warm-up/calibration then >=3 repeats >=1 s each; memory skips retained; budget 3000 s (source defaults)")
    mktempdir() do scratch
        # The source ends with exit(main()); isolate it in a child Julia process.
        env = copy(ENV)
        env["KRAKEN_TP_OUT"] = scratch
        env["KRAKEN_TP_TAG"] = "campaign"
        env["KRAKEN_TP_PRECISIONS"] = "Float64,Float32"
        env["KRAKEN_TP_SMOKE"] = "0"
        env["KRAKEN_COMMIT"] = ctx.manifest["commit"]
        command = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $script`
        # Keep partial rows even when the source's aggregate exit is nonzero.
        process = run(ignorestatus(setenv(command,env)))
        path = joinpath(scratch,"throughput_campaign.csv")
        isfile(path) || error("throughput driver exited $(process.exitcode) without a dataset")
        data,header = readdlm(path,',',Any,'\n';header=true)
        finish_run(ctx,vec(header),[Tuple(data[i,:]) for i in axes(data,1)];
            extra=Dict("producer_exit_code"=>process.exitcode,"status"=>(success(process) ? "complete" : "failed"),
                       "driver"=>relpath(script,repo()),
                       "budget_s"=>get(env,"KRAKEN_TP_BUDGET_S","3000")))
        success(process) || error("throughput driver failed; partial dataset and manifest retained")
    end
end
if !isempty(ARGS) && first(ARGS) == "--merge"
    merge_hardware_runs(ARGS[2:end])
else
    isempty(ARGS) || error("unknown argument")
    main()
end
