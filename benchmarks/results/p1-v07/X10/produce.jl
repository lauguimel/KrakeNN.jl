include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign

# A derivative-consistency test is not a measured optimization history.
# Refuse to substitute it for the frozen tutorial + GPU showcase claim.
function produce()
    showcase = joinpath(repo(), "docs", "showcase", "piv_fit", "piv_fit_showcase.jl")
    isfile(showcase) || error("X10 needs new export: missing docs/showcase/piv_fit/piv_fit_showcase.jl. See X10/README.md; no measurement was generated.")
    error("X10 needs new export: verify the integrated showcase public entry point and persist its loss history together with the synthetic fixture; see README.md.")
end
produce()
