# S1: independent steady scalar equations in the 2D FV state (CPU Float64).
# Frozen gates (2026-11-17, before measurement): scalar MMS order >= 1.8,
# matching incns_fv_energy_test.jl; coloured/dense Jacobians <= 1e-12 max|J|,
# matching incns_fv_jacobian_pattern_test.jl; singleton compatibility <= 1e-13
# relative; every scalar must meet the existing 1e-10 Newton stopping gate.
# The MMS has smooth 1D profiles in the 2D solver, on 2 x (16,32,64) cells,
# following the short periodic channels in the existing energy tests. Runtime
# has not been measured. Nonzero 2D convection is covered by the Jacobian cases.
using Test, KrakeNN, LinearAlgebra, ForwardDiff

const _FV2S_BC = (W=:periodic, E=:periodic, S=:wall, N=:wall)
_fv2s_zero(x, y) = 0.0
_fv2s_u(x, y) = 0.2sinpi(y)
_fv2s_T(x, y) = 1.0 + sinpi(y)
_fv2s_c(x, y) = 2.0 + 0.4sinpi(2y)
_fv2s_orders(errors) = log2.(errors[1:end-1] ./ errors[2:end])
_fv2s_rows(p, slot) = [fv_index(p.grid, i, j, slot)
    for j in 1:p.grid.Ny for i in 1:p.grid.Nx if p.tag[i, j] != FV_CELL_SOLID]

function _fv2s_mms(N)
    # u.grad(u) = u.grad(T) = u.grad(c) = 0; -nu*u_yy and each scalar's
    # -alpha*s_yy give independent analytic sources. Both walls are exact.
    energy = (
        FVEnergy(; alpha=0.02, bottom=1.0, top=1.0,
            source=(x, y) -> 0.02pi^2 * sinpi(y)),
        FVEnergy(; alpha=0.005, bottom=2.0, top=2.0,
            source=(x, y) -> 0.005 * 0.4 * (2pi)^2 * sinpi(2y)))
    p = fv_steady_problem(2, N; nu=0.3, bc=_FV2S_BC, conv=true,
        source=(x, y) -> (0.3 * 0.2pi^2 * sinpi(y), 0.0, 0.0), energy)
    U = fv_state(p, _fv2s_u, _fv2s_zero, _fv2s_zero, (1.0, 2.0))
    return p, U
end

function _fv2s_dense_jacobian(p, U)
    # One independent column seed, without reading the pattern or its colours.
    # The four-lane dual type is shared with the production assembler.
    D = ForwardDiff.Dual{KrakeNN.FVJacobianTag,Float64,4}
    X = D.(U); R = similar(X); J = zeros(length(U), length(U))
    for col in eachindex(U)
        X[col] = D(U[col], ForwardDiff.Partials((1.0, 0.0, 0.0, 0.0)))
        fv_residual!(R, X, p)
        for row in eachindex(U)
            J[row, col] = ForwardDiff.partials(R[row])[1]
        end
        X[col] = D(U[col])
    end
    return J
end

struct _FV2SThermalGNFLaw <: AbstractScalarLaw end
KrakeNN.law_ninputs(::_FV2SThermalGNFLaw) = 2
KrakeNN.law_nparams(::_FV2SThermalGNFLaw) = 3
@inline KrakeNN.law_value(::_FV2SThermalGNFLaw, x::Tuple, theta::AbstractVector) =
    theta[1] * (1 + theta[2] * x[1]^2) * exp(theta[3] * (x[2] - 1.0))

function _fv2s_pattern_problem(; immersed=false, model=:law)
    nx, ny = immersed ? (10, 10) : (6, 5)
    # A checked circle needs radius >= 2h and >= 3h from domain sides;
    # 10 x 10 is the smallest valid grid. Keep the 6 x 5 voxel case as well.
    ib = immersed ? fv_immersed_circle(nx, ny, 5.0, 5.0, 2.0;
        h=1.0, closure=:quadratic, mass=:M3, pressure=:linear) : nothing
    solid = falses(nx, ny)
    immersed || (solid[3:4, 3] .= true)
    geometry = immersed ? (; immersed=ib) : (; solid)
    viscosity = model === :law ?
        FVLawViscosity(_FV2SThermalGNFLaw(), [0.3, 0.07, -0.15],
            (FVStateTemperature(),); eps=0.02) :
        FVGNFViscosity(CarreauYasuda(0.3, 0.05, 1.0, 2.0, 0.7;
            thermal=ArrheniusCoupling(1.0, 2.0)), 0.0; temperature=FVStateTemperature())
    source1 = [0.02 + 0.001i + 0.003j for i in 1:nx, j in 1:ny]
    source2 = [0.01 + 0.002i - 0.001j for i in 1:nx, j in 1:ny]
    uf = [0.11sin(0.7i + 0.3j) for i in 1:nx, j in 1:ny]
    vf = [0.09cos(0.4i - 0.8j) for i in 1:nx, j in 1:ny]
    wall1 = immersed ? ((k, x, y) -> 1.3 + 0.01x) : 1.3
    wall2 = immersed ? ((k, x, y) -> 2.4 + 0.02y) : 2.4
    energy = (
        FVEnergy(; alpha=0.02, sigma=0.1, bottom=1.0, top=1.2,
            solid=wall1, source=source1),
        FVEnergy(; alpha=0.005, sigma=0.03, bottom=2.0, top=2.8,
            solid=wall2, source=source2, face_velocity=(uf, vf)))
    p = fv_steady_problem(nx, ny; h=1.0, bc=_FV2S_BC, conv=true,
        geometry..., wall_flux=0.0, viscosity, energy,
        source=(x, y) -> (0.013, -0.007, 0.0),
        boundary_velocity=(side, x, y) -> (side === :N ? 0.1 : 0.0, 0.0))
    U = fv_state(p, (x, y) -> 0.2 + 0.03sin(x + 2y),
        (x, y) -> 0.07cos(2x - y), (x, y) -> 0.01sin(3x) + 0.02cos(y),
        ((x, y) -> 1.1 + 0.1sin(x) + 0.2cos(y),
         (x, y) -> 2.0 + 0.2cos(x) - 0.1sin(y)))
    return p, U
end

@testset "FV two scalars (S1)" begin
    @testset "two manufactured scalar profiles, coupled Newton" begin
        errors_T = Float64[]; errors_c = Float64[]; errors_u = Float64[]
        for N in (16, 32, 64)
            p, U = _fv2s_mms(N)
            @test p.energy isa KrakeNN._FVScalarsData
            @test fv_nunknowns(p) == 5 * 2N
            @test length(fv_fields(p, U)) == 5
            R = fv_residual(U, p)
            i, j = 1, N ÷ 3
            # Distinct scalar sources must land in distinct component rows.
            @test R[fv_index(p.grid, i, j, 4)] != R[fv_index(p.grid, i, j, 5)]
            stats = fv_newton!(fv_newton_solver(p), U; maxit=8)
            @test stats.converged
            @test maximum(last(stats.equation_inf)) <= 1e-10
            @test last(stats.temperature_increment) <= 1e-10
            u, v, pressure, T, c = fv_fields(p, U)
            exact_T = [_fv2s_T((i-0.5)/N, (j-0.5)/N) for i in 1:2, j in 1:N]
            exact_c = [_fv2s_c((i-0.5)/N, (j-0.5)/N) for i in 1:2, j in 1:N]
            exact_u = [_fv2s_u((i-0.5)/N, (j-0.5)/N) for i in 1:2, j in 1:N]
            push!(errors_T, norm(T - exact_T) / sqrt(2N))
            push!(errors_c, norm(c - exact_c) / sqrt(2N))
            push!(errors_u, norm(u - exact_u) / sqrt(2N))
            # Each scalar keeps its own reference offset in raw storage.
            @test maximum(abs, T - reshape(U[4:5:end], 2, N) .- 1.0) <= 2e-15
            @test maximum(abs, c - reshape(U[5:5:end], 2, N) .- 2.0) <= 2e-15
        end
        # Analytic smooth profiles and the same second-order gate as T2.
        @test minimum(_fv2s_orders(errors_T)) >= 1.8
        @test minimum(_fv2s_orders(errors_c)) >= 1.8
        @test minimum(_fv2s_orders(errors_u)) >= 1.8
        @info "S1 scalar MMS" errors_T=Tuple(errors_T) errors_c=Tuple(errors_c) order_T=Tuple(_fv2s_orders(errors_T)) order_c=Tuple(_fv2s_orders(errors_c))
    end

    @testset "dense support and coloured Jacobian, model=$model immersed=$immersed" for (model, immersed) in
            ((:law, false), (:gnf, false), (:gnf, true))
        p, U = _fv2s_pattern_problem(; immersed, model)
        specs, sources = KrakeNN._fv_energy_args(p.energy)
        @test length(specs) == length(sources) == 2
        @test isbitstype(typeof(specs))
        @test specs isa NTuple{2,KrakeNN._FVEnergySpec{Float64}}
        # The source tuple must retain heterogeneous wrappers: plain matrix
        # vs prescribed face flux, or Wall(matrix) vs Wall(face flux).
        @test typeof(sources[1]) != typeof(sources[2])
        @test KrakeNN._fv_has_state_temperature(p.visc)
        @test (model === :law ? p.visc isa FVLawViscosity :
            p.visc isa KrakeNN._FVThermalGNFViscosity)
        Jref = _fv2s_dense_jacobian(p, U)
        J = Matrix(fv_jacobian!(fv_newton_solver(p), U))
        pattern = Matrix(fv_jacobian_pattern(p))
        scale = max(1.0, maximum(abs, Jref))
        @test all(isfinite, Jref) && all(isfinite, J)
        @test isempty(findall((.!iszero.(Jref)) .& .!pattern))
        @test maximum(abs, J - Jref) <= 1e-12 * scale
        flow = vcat(_fv2s_rows(p, 1), _fv2s_rows(p, 2))
        thermal, tracer = _fv2s_rows(p, 4), _fv2s_rows(p, 5)
        # FVStateTemperature means scalar 1, including its wall/reference data.
        @test maximum(abs, Jref[flow, thermal]) > 0
        @test iszero(Jref[flow, tracer])
        @test iszero(Jref[thermal, tracer])
        @test maximum(abs, Jref[thermal, flow]) > 0
        @test Jref[thermal, thermal] != Jref[tracer, tracer]
        @info "S1 Jacobian" model immersed unknowns=length(U) difference=maximum(abs, J-Jref) / scale
    end

    @testset "three scalars equal separate bare operators and floors" begin
        nx, ny = 3, 4
        uf = [0.12sin(i + 0.4j) for i in 1:nx, j in 1:ny]
        vf = [0.09cos(0.3i - j) for i in 1:nx, j in 1:ny]
        energies = (
            FVEnergy(; alpha=0.02, sigma=0.1, bottom=1.0, top=1.3, T_ref=0.7,
                source=[0.01i + 0.02j for i in 1:nx, j in 1:ny]),
            FVEnergy(; alpha=0.005, sigma=0.03, bottom=2.0, top=3.0, T_ref=2.3,
                scheme=:upwind, source=(x, y) -> 0.03cos(x) + 0.04sin(y),
                face_velocity=(uf, vf)),
            FVEnergy(; alpha=0.07, sigma=0.0, bottom=4.0, top=5.0, T_ref=-1.5,
                source=0.013))
        fields = ((x, y) -> 1.1 + 0.2sin(x) + 0.1cos(y),
                  (x, y) -> 2.2 + 0.3cos(x) - 0.2sin(y),
                  (x, y) -> 4.4 + 0.2sin(x-y))
        u = (x, y) -> 0.2 + 0.03sin(x+2y)
        v = (x, y) -> 0.05cos(2x-y)
        pressure = (x, y) -> 0.02sin(3x) - 0.01cos(y)
        kw = (; nu=0.3, bc=_FV2S_BC, conv=true,
            source=(x, y) -> (0.013, -0.007, 0.0))
        p = fv_steady_problem(nx, ny; kw..., energy=energies)
        U = fv_state(p, u, v, pressure, fields)
        R = fv_residual(U, p); floor = zeros(length(U))
        KrakeNN._fv_energy_roundoff_floor!(floor, U, p)
        @test length(fv_fields(p, U)) == 6
        @test fv_residual(U, fv_adapt(Array, p)) == R
        for k in 1:3
            q = fv_steady_problem(nx, ny; kw..., energy=energies[k])
            V = fv_state(q, u, v, pressure, fields[k])
            reference = fv_residual(V, q); reference_floor = zeros(length(V))
            KrakeNN._fv_energy_roundoff_floor!(reference_floor, V, q)
            @test fv_fields(p, U)[3+k] == fv_fields(q, V)[4]
            for j in 1:ny, i in 1:nx
                for comp in 1:3
                    @test R[fv_index(p.grid, i, j, comp)] ==
                        reference[fv_index(q.grid, i, j, comp)]
                end
                row, oldrow = fv_index(p.grid, i, j, 3+k), fv_index(q.grid, i, j, 4)
                # Identical arithmetic after remapping the scalar storage slot.
                @test R[row] == reference[oldrow]
                @test floor[row] == reference_floor[oldrow]
            end
        end
        @test_throws DimensionMismatch fv_state(p, u, v, pressure, fields[1:2])
        @test_throws ArgumentError fv_steady_problem(nx, ny; kw..., energy=(energies[1], 0.1))
        # A solid strip separates two fluid pockets. Scalar 1 reaches both
        # prescribed walls; scalar 2 has no temperature anchor in the upper one.
        solid = falses(6, 5); solid[:, 3] .= true
        anchored = FVEnergy(; alpha=0.02, bottom=1.0, top=1.0)
        isolated = FVEnergy(; alpha=0.005, bottom=2.0)
        for pair in ((anchored, isolated), (isolated, anchored))
            @test_throws ArgumentError fv_steady_problem(6, 5; solid, bc=_FV2S_BC, energy=pair)
        end
    end

    @testset "one-element tuple preserves the single-energy problem" begin
        e = FVEnergy(; alpha=0.02, sigma=0.1, bottom=1.0, top=1.5,
            source=(x, y) -> 0.03sinpi(y))
        kw = (; nu=0.3, bc=_FV2S_BC, conv=true,
            source=(x, y) -> (0.1, 0.0, 0.0))
        p = fv_steady_problem(4, 7; kw..., energy=e)
        q = fv_steady_problem(4, 7; kw..., energy=(e,))
        temperature = (x, y) -> 1.0 + 0.5y + 0.1sinpi(y)
        U = fv_state(p, _fv2s_u, _fv2s_zero, _fv2s_zero, temperature)
        V = fv_state(q, _fv2s_u, _fv2s_zero, _fv2s_zero, (temperature,))
        @test typeof(q.energy) == typeof(p.energy)
        @test fv_nunknowns(q) == fv_nunknowns(p)
        @test U == V
        @test fv_fields(q, V) == fv_fields(p, U)
        @test fv_residual(V, q) == fv_residual(U, p)
        @test fv_jacobian_pattern(q) == fv_jacobian_pattern(p)
        sp, sq = fv_newton_solver(p), fv_newton_solver(q)
        @test fv_jacobian!(sq, V) == fv_jacobian!(sp, U)
        rp = fv_newton!(sp, U; maxit=12)
        rq = fv_newton!(sq, V; maxit=12)
        @test rp.converged && rq.converged
        @test rp.iterations == rq.iterations
        # Same operator and solve; 1e-13 allows only floating-point ordering.
        @test norm(U-V, Inf) <= 1e-13 * max(norm(U, Inf), 1.0)
        @test norm(fv_residual(V, q)-fv_residual(U, p), Inf) <=
            1e-13 * max(norm(fv_residual(U, p), Inf), 1.0)
        @test_throws ArgumentError fv_steady_problem(4, 7; kw..., energy=())
    end

    @testset "scalar 2 participates in both stopping criteria" begin
        p = fv_steady_problem(6, 5; nu=0.3, bc=_FV2S_BC,
            energy=(FVEnergy(; alpha=0.02, bottom=1.0, top=2.0),
                    FVEnergy(; alpha=0.005, bottom=2.0, top=6.0)))
        U = fv_state(p, _fv2s_zero, _fv2s_zero, _fv2s_zero,
            ((x, y) -> 1.0+y, (x, y) -> 2.0+4y))
        s = fv_newton_solver(p)
        scales = KrakeNN._fv_energy_scales(p)
        @test scales.deltaT == (1.0, 4.0)
        bad = copy(U); bad[fv_index(p.grid, 3, 3, 5)] += 0.1
        stats = fv_newton!(s, bad; maxit=0)
        @test first(stats.equation_inf)[4] <= 1e-10
        @test first(stats.equation_inf)[5] > 1e-3
        @test !stats.converged && stats.gate == :none
        floor = zeros(length(U))
        KrakeNN._fv_energy_roundoff_floor!(floor, bad, p)
        check = KrakeNN._fv_energy_floor_check(s.norms, s.R, floor, p.grid.layout)
        @test !check.passed && check.max_ratio > 1e3
        # Zero scalar-1 update cannot hide a large scalar-2 update. The
        # normalized reduction uses the second scalar's own DeltaT = 4.
        dU = zeros(length(U)); dU[fv_index(p.grid, 3, 3, 5)] = 1.0
        @test KrakeNN._fv_temperature_increment(s.norms, dU) == 1.0
        increment = KrakeNN._fv_temperature_increment(s.norms, dU, scales)
        @test increment == 0.25
        zero_equations = (; inf=zeros(length(scales.equations)))
        gate, _ = KrakeNN._fv_thermal_gate(s, U, zero_equations, increment, scales, s.Ut)
        @test gate == :none
        gate, _ = KrakeNN._fv_thermal_gate(s, U, zero_equations, 0.0, scales, s.Ut)
        @test gate == :tolerance
    end

    @testset "single-temperature services reject multiple scalars" begin
        p, U = _fv2s_pattern_problem(; immersed=true)
        @test_throws ArgumentError fv_energy_solver(p, U)
        @test_throws ArgumentError fv_thermal_continuation(p; U0=U)
        @test_throws ArgumentError fv_mean_temperature(p; T_wall=1.0)
        @test_throws ArgumentError fv_temperature_l2(p, 1.0)
        @test_throws ArgumentError fv_immersed_wall_heat(U, p)
        @test KrakeNN._fv_law_slots(p.energy) == Val(5)
    end
end
