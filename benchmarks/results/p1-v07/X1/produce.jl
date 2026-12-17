include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign

function main()
    error("X1 needs new export: the exact converged LBM cavity exporter with wall-aware coordinates was not found. Existing public run_cavity_2d uses fixed steps and cannot reproduce the documented stopping rule. See README; do not relabel June data as v0.7.")
end
main()
