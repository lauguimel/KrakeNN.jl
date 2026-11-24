# Standalone CPU check of the die identifiability twin's derivatives
# (benchmarks/fv_die_identifiability/die_gap_eta.jl), on a small die (G = 16):
# d(dp)/d(log s), d(dp)/d(log h) and d(profile)/d(log h), adjoint and tangent
# against central finite differences inside one frozen topology.
# To run this check on its own:
#     julia --project=<env with KrakeNN, ForwardDiff, Test> test/fv_die_shape_gradcheck.jl
# (the job env of benchmarks/fv_die_identifiability/common.sh has all three).
module FVDieShapeGradcheckTests

using Test, LinearAlgebra

withenv("KRAKEN_DIEID_BACKEND" => "cpu") do
    include(joinpath(@__DIR__, "..", "benchmarks", "fv_die_identifiability", "die_gap_eta.jl"))
end
using .DieGapEta: die_config, Ctx, solve!, observe, tangents, adjoint_dp, adjoint_profile, evaluate, topology

const G = parse(Int, get(ENV, "KRAKEN_DIEID_TEST_G", "16"))
const STEPS = (1e-4, 1e-5, 1e-6)

@testset "die shape gradcheck (G = $G, CPU)" begin
    c = die_config(; G, geom = :land, conv = false, speeds = [0.3, 5.0])
    ctx = Ctx(c)
    θ = [0.1, 0.02]
    key0 = topology(c, θ[2])[1]
    for k in eachindex(c.speeds)
        sol = solve!(ctx, θ, k)
        @test sol !== nothing
        sol === nothing && continue
        ob = observe(ctx, sol); tn = tangents(ctx, sol)
        adp, rinf = adjoint_dp(ctx, sol)
        @test rinf <= 1e-9
        umax = maximum(abs, ob.prof[ob.inside])
        @test count(ob.inside) >= length(c.eta_obs) - 2

        # Stokes: dp is proportional to s, the profile independent of s
        @test abs(tn.ddp[1] / ob.dp - 1) <= 1e-8
        @test maximum(abs, tn.dprof[:, 1]) <= 1e-8 * umax

        mc = argmin(abs.(c.eta_obs))
        me = findlast(m -> ob.inside[m], eachindex(c.eta_obs))
        apc = adjoint_profile(ctx, sol, mc); ape = adjoint_profile(ctx, sol, me)
        for a in 1:2
            @test abs(adp[a] - tn.ddp[a]) <= 1e-9 * abs(ob.dp)
            @test abs(apc[a] - tn.dprof[mc, a]) <= 1e-9 * umax
            @test abs(ape[a] - tn.dprof[me, a]) <= 1e-9 * umax
        end
        # the outermost point uses the wall-position interpolation term
        @test abs(tn.dprof[me, 2]) > 0

        for a in 1:2
            best_dp = Inf; best_prof = Inf
            for δ in STEPS
                θp = copy(θ); θp[a] += δ; θm = copy(θ); θm[a] -= δ
                @test topology(c, θp[2])[1] == key0 && topology(c, θm[2])[1] == key0
                ep = evaluate(ctx, θp, k); em = evaluate(ctx, θm, k)
                @test ep !== nothing && em !== nothing
                (ep === nothing || em === nothing) && continue
                fd = (ep.dp - em.dp) / (2δ)
                best_dp = min(best_dp, abs(tn.ddp[a] - fd) / max(abs(fd), 1e-6 * abs(ob.dp)))
                both = ob.inside .& ep.inside .& em.inside
                fdv = (ep.prof .- em.prof) ./ (2δ)
                best_prof = min(best_prof, maximum(abs, tn.dprof[both, a] .- fdv[both]) / umax)
            end
            @info "die gradcheck" speed = c.speeds[k] param = a best_dp best_prof
            @test best_dp <= 1e-6
            @test best_prof <= 1e-6
        end
    end
end

end # module FVDieShapeGradcheckTests
