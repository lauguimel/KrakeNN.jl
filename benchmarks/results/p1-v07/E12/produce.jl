include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using CUDA, DelimitedFiles, SHA

function campaign_main()
    source = joinpath(repo(),"benchmarks/ssa_glacier")
    isfile(joinpath(source,"pig_train.jl")) || error("E12 needs feat/ssa-glacier-v07 merged")
    # These inputs cannot be recovered unambiguously from EVIDENCE.md.
    for key in ("KRAKEN_PIG_DATA","KRAKEN_PIG_ITERS","KRAKEN_PIG_LEARN_A","KRAKEN_PIG_LAMBDA")
        haskey(ENV,key) || error("E12 requires $key from the coordinator; see README")
    end
    isabspath(ENV["KRAKEN_PIG_DATA"]) || error("KRAKEN_PIG_DATA must be absolute")
    isfile(joinpath(ENV["KRAKEN_PIG_DATA"],"pig_header.txt")) || error("prepared PIG data missing")
    ENV["KRAKEN_SSA_BACKEND"] = "cuda"
    ENV["KRAKEN_PIG_COARSEN"] = "1"
    ctx = start_run("E12";backend="CUDA",precision="Float64",
        stopping="L-BFGS cap $(ENV["KRAKEN_PIG_ITERS"]); gradient infinity norm <1e-6 or relative loss decrease <1e-9; Newton atol 1e-8 rtol 1e-13, continuation ladder 1e-1 to 1e-5")
    rows = Vector{Vector{Any}}()
    header = ["kind","iteration","x_m","y_m","bed_m","surface_m","observed_m_per_year",
        "weertman_m_per_year","pretrained_m_per_year","learned_m_per_year","mask","observed_valid",
        "loss","rms_all","rms_grounded","rms_floating","N_kPa","speed_m_per_year",
        "F_weertman","F_pretrained","F_trained"]
    add(values) = begin
        row = Any["" for _ in header]
        for (key,value) in values; row[findfirst(==(key),header)] = value; end
        push!(rows,row)
    end
    # Keep the unmodified legacy script and its intermediate files in a temporary directory.
    mktempdir() do scratch
        for name in ("pig_train.jl","pig_forward.jl")
            cp(joinpath(source,name),joinpath(scratch,name))
        end
        include(joinpath(scratch,"pig_train.jl"))
        Base.invokelatest(main_train)
        d = Base.invokelatest(load_pig;coarsen=1)
        output = joinpath(scratch,"out")
        field(name) = begin
            raw = Vector{Float64}(undef,d.Nx*d.Ny)
            read!(joinpath(output,name*"_c1.bin"),raw)
            reshape(raw,d.Nx,d.Ny)
        end
        obs,base,pre,learned,mask = field("obs_speed"),field("speed_weertman"),
            field("speed_pretrained"),field("speed_learned"),field("mask")
        for j in 1:d.Ny,i in 1:d.Nx
            add(Dict("kind"=>"field","x_m"=>(i-.5)*d.dx,"y_m"=>(j-.5)*d.dx,
                "bed_m"=>d.bed[i,j],"surface_m"=>d.s[i,j],"observed_m_per_year"=>obs[i,j],
                "weertman_m_per_year"=>base[i,j],"pretrained_m_per_year"=>pre[i,j],
                "learned_m_per_year"=>learned[i,j],"mask"=>mask[i,j],"observed_valid"=>d.vvalid[i,j]))
        end
        history,hh = readdlm(joinpath(output,"pig_train_history_c1.csv"),',',Any,'\n';header=true)
        col(name) = findfirst(==(name),vec(hh))
        for r in eachrow(history)
            add(Dict("kind"=>"history","iteration"=>r[col("iter")],"loss"=>r[col("L")],
                "rms_all"=>r[col("rms_all")],"rms_grounded"=>r[col("rms_grounded")],
                "rms_floating"=>r[col("rms_floating")]))
        end
        curves,_ = readdlm(joinpath(output,"pig_law_curves_c1.csv"),',',Any,'\n';header=true)
        for r in eachrow(curves)
            add(Dict("kind"=>"law","N_kPa"=>r[1],"speed_m_per_year"=>r[2],
                "F_weertman"=>r[3],"F_pretrained"=>r[4],"F_trained"=>r[5]))
        end
    end
    checksums = Dict(name=>bytes2hex(sha256(read(joinpath(ENV["KRAKEN_PIG_DATA"],name))))
        for name in readdir(ENV["KRAKEN_PIG_DATA"]) if isfile(joinpath(ENV["KRAKEN_PIG_DATA"],name)))
    finish_run(ctx,header,rows;extra=Dict("input_sha256"=>checksums,
        "training_parameters"=>Dict(k=>v for (k,v) in ENV if startswith(k,"KRAKEN_PIG_"))))
end
campaign_main()
