include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
include(joinpath(@__DIR__, "..", "E6", "capture.jl"))

ctx = start_run("E7"; backend="CPU", precision="Float64",
    stopping="Unmodified source tests: LBM tol 1e-12; FV atol 1e-13 maxit 30; adjoint tol 1e-12.")
records, failed = capture_tests(["test/analytical/lbm_law_test.jl", "test/analytical/lbm3d_law_test.jl"])
rows = Vector{Any}[]
for r in records
    if r.message == "LBM law (b, d) DenseNet channel"
        push!(rows, ["LBM2D vs FV2D", val(r,:Ny), 1/val(r,:Ny), val(r,:grad_gap)])
    elseif r.message == "LBM3D law (d) adjoint gradient vs FV"
        push!(rows, ["LBM3D vs FV2D plane channel", val(r,:N), 1/val(r,:N), val(r,:grad_gap)])
    end
end
finish_run(ctx, ["comparison", "N", "h_over_H", "gradient_relative_gap"], rows;
    extra=Dict("failed_checks"=>failed, "reference_dimension"=>2,
               "status"=>isempty(failed) ? "complete" : "failed"))
assert_capture(rows, failed)
