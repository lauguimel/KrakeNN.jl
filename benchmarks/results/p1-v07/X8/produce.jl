include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using CUDA, DelimitedFiles
include(joinpath(repo(), "benchmarks", "validation", "natconv_gnf", "run_turan_comparison.jl"))

function produce()
    CUDA.functional() || error("X8 requires CUDA")
    grids = parse.(Int, split(get(ENV, "EVIDENCE_X8_GRIDS", "64,128,256"), ','))
    ctx = start_run("X8"; backend="CUDA", precision="Float64",
        stopping="convergence_rtol=1e-6; check every ceil(0.01*N^2/alpha); minimum ceil(0.1*N^2/alpha); maximum ceil(N^2/alpha)")
    status = 0
    mktempdir() do scratch
        opts = (; smoke=false, backend="cuda", grids, cases=[c.id for c in TURAN_CASES], output_dir=scratch)
        status = run_turan_comparison(opts; backend=CUDABackend(), device=CUDA.name(CUDA.device()))
        values, header = readdlm(joinpath(scratch, "turan_comparison.csv"), ','; header=true)
        finish_run(ctx, vec(header), [collect(r) for r in eachrow(values)];
            extra=Dict("status"=>(status == 0 ? "complete" : "failed"),
                "upstream_exit_status"=>status, "reference_doi"=>"10.1016/j.jnnfm.2011.06.003",
                "failure_policy"=>"All rows including nonconverged or nonfinite outcomes retained; process exits nonzero after export."))
    end
    status == 0 || error("X8 contains failed/nonconverged cases; data.csv retained")
end
produce()
