# Giesekus Psi2 = c eta control law in the 3D Reiner-Rivlin slice, CPU Float64.
# Frozen HR-A-TRI-0 gates: algebraic identity at rtol 1e-14, parameter duals
# against centred FD at rtol 1e-6, and a converged Newton solve (or stagnation
# with final residual <= 1e-10).
# The secondary speed is reported only: it measures the discretisation floor.
# The CPU runtime target is under 30 s; it has not been measured.
using Test
using LinearAlgebra
using ForwardDiff
using KrakeNN

const PL = KrakeNN.GiesekusProportionalPsi2Law
const _PP_BC = (W = :periodic, E = :periodic, S = :wall, N = :wall, B = :wall, T = :wall)

_pp_slice(N, visc) =
    fv_steady_problem(1, N, N; h = 1 / N, bc = _PP_BC, viscosity = visc,
                      source = (x, y, z) -> (40.0, 0.0, 0.0, 0.0), u_mean_target = 1.0)

@testset "3D FV Reiner-Rivlin: Psi2 = c eta Giesekus control law" begin
    @testset "(a) law value, start, parameter duals" begin
        law = PL()
        @test law_ninputs(law) == 1
        @test law_nparams(law) == 5
        @test law_init(law) == [0.0, 1.0, 1.0, 1.0, 0.4]
        theta = [-0.13, 1.0, 1.0, 0.8, 0.4]
        theta0 = copy(theta); theta0[1] = 0.0
        for gdot in (1e-3, 0.7, 12.0)
            @test law_value(law, (gdot,), theta) ≈
                  -0.13 * law_value(GiesekusViscosityLaw(), (gdot,), theta[2:5]) rtol = 1e-14
            @test law_value(law, (gdot,), theta0) == 0.0
            grad = ForwardDiff.gradient(t -> law_value(law, (gdot,), t), theta)
            fd = similar(theta)
            step = 1e-6
            for q in eachindex(theta)
                tp = copy(theta); tm = copy(theta)
                tp[q] += step; tm[q] -= step
                fd[q] = (law_value(law, (gdot,), tp) - law_value(law, (gdot,), tm)) / (2step)
            end
            @test grad ≈ fd rtol = 1e-6
        end
    end

    @testset "(b) c = 0 preserves the zero-Psi2 residual" begin
        eta = FVLawViscosity(GiesekusViscosityLaw(), [1.0, 1.0, 0.4, 0.4]; eps = 1e-4)
        pp = _pp_slice(6, FVReinerRivlinViscosity(eta,
            FVLawViscosity(PL(), [0.0, 1.0, 1.0, 0.4, 0.4]; eps = 1e-4)))
        p0 = _pp_slice(6, FVReinerRivlinViscosity(eta,
            FVLawViscosity(GiesekusPsi2Law(), [0.0, 0.4, 0.4]; eps = 1e-4)))
        U = 0.5 .* randn(fv_nunknowns(p0))
        Rp = zeros(length(U)); R0 = zeros(length(U))
        fv_residual!(Rp, U, pp); fv_residual!(R0, U, p0)
        # Both laws add only zero traction for finite strains. Their signed
        # zeros can differ, but == compares +0.0 and -0.0 as equal.
        @test Rp == R0
    end

    @testset "(c) 8 x 8 proportional control solve" begin
        eta = FVLawViscosity(GiesekusViscosityLaw(), [1.0, 1.0, 0.4, 0.4]; eps = 1e-4)
        p = _pp_slice(8, FVReinerRivlinViscosity(eta,
            FVLawViscosity(PL(), [-0.05, 1.0, 1.0, 0.4, 0.4]; eps = 1e-4)))
        s = fv_newton_solver(p; to = Array, linsolve = CPUBackendTag())
        U = KrakeNN._fv_initial_force!(zeros(fv_nunknowns(p)), p)
        st = fv_newton!(s, U; atol = 1e-12, maxit = 40)
        @test st.converged || (st.stagnated && last(st.inf) <= 1e-10)
        @test all(isfinite, st.inf)
        @test all(isfinite, U)
        _, v, w, _ = fv_fields(p, U)
        @info "Giesekus proportional Psi2 discretisation floor" max_secondary = maximum(hypot.(v, w))
    end
end
