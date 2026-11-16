include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
include(joinpath(@__DIR__, "..", "E6", "capture.jl"))

ctx = start_run("E11"; backend="CPU", precision="Float64",
    stopping="Unmodified source tests: LBM tol 1e-12/1e-11; FV atol 1e-13 maxit 30.")
records, failed = capture_tests(["test/analytical/lbm_law_test.jl", "test/analytical/lbm3d_law_test.jl"])
rows = Vector{Any}[]
for r in records
    if r.message in ("LBM law (b, d) DenseNet channel", "LBM3D law (b) DenseNet channel")
        N = val(r, :N, val(r, :Ny))
        label = startswith(r.message, "LBM3D") ? "LBM3D vs FV2D plane channel" : "LBM2D vs FV2D"
        push!(rows, [label, N, 1/N, val(r,:rel_L2_u), val(r,:mean_u_gap)])
    end
end
finish_run(ctx, ["comparison", "N", "h_over_H", "velocity_relative_L2_gap", "mean_velocity_relative_gap"],
    rows; extra=Dict("failed_checks"=>failed, "reference_dimension"=>2,
                    "status"=>isempty(failed) ? "complete" : "failed"))
assert_capture(rows, failed)
