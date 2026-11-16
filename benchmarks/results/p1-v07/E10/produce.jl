include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
include(joinpath(@__DIR__, "..", "E6", "capture.jl"))

ctx = start_run("E10"; backend="CPU", precision="Float64",
    stopping="Original GNF3D test: tol_ss=1e-9 max_steps=60000; FV maxit=40 with source frozen bounds.")
records, failed = capture_tests(["test/analytical/gnf3d_channel_order.jl", "test/analytical/incns_fv_gnf.jl"])
rows = Vector{Any}[]
for r in records
    if r.message == "GNF3D channel accuracy"
        push!(rows, ["LBM3D " * string(val(r,:law)) * " q=" * string(val(r,:q_w)),
            val(r,:N), 1/val(r,:H), val(r,:error_u)])
    elseif r.message == "C3 power-law Poiseuille"
        push!(rows, ["FV2D power-law n=" * string(val(r,:n)), val(r,:Ny),
            1/val(r,:Ny), val(r,:rel_L2_vs_regularised)])
    end
end
finish_run(ctx, ["case", "N", "h_over_H", "velocity_relative_L2_error"], rows;
    extra=Dict("failed_checks"=>failed,"status"=>isempty(failed) ? "complete" : "failed"))
assert_capture(rows, failed)
