# S2 discrete two-scalar derivatives, CPU Float64 (frozen 2026-11-17).
# Gates inherited from incns_fv_thermal_adjoint_test.jl and
# incns_fv_immersed_walls_derivatives.jl: dense/coloured Jacobian and law
# cotangent relative <= 1e-12; adjoint residual <= 1e-10; full-resolve central
# FD best relative <= 1e-6 and absolute <= 1e-9 + 1e-6*abs(derivative).
# Remaining Newton-correction/objective signal <= 1e-4 follows the T4 gate.
# These are discrete differentiation contracts, not continuum error estimates.
# Runtime and CUDA execution have not been measured during authoring.
using Test, KrakeNN, ForwardDiff, LinearAlgebra, Random

const _FV2SA_STEPS = (1e-3, 3e-4, 1e-4)
const _FV2SA_TREF = 0.75
const _FV2SA_CREF = 2.25
_fv2sa_rel(a, b) = norm(a - b) / max(norm(a), norm(b), eps(Float64))
_fv2sa_rows(p, slot) = [fv_index(p.grid, i, j, slot)
    for j in 1:p.grid.Ny for i in 1:p.grid.Nx if p.tag[i, j] != FV_CELL_SOLID]

function _fv2sa_model()
    law = LearnedViscosity(TinyMLP{3,2,1}(;
        shift=(log(0.02), 1.0, 2.5), scale=(1.0, 0.5, 0.8));
        nu_ref=0.3, monotone=false)
    # Column-major input weights: shear, T, c; both state inputs are active.
    theta = [0.10, -0.08, 0.30, -0.22, 0.25, -0.18,
             0.05, -0.03, 0.20, -0.16, 0.02]
    return law, theta
end

function _fv2sa_problem(theta; periodic_y=false, nx=24, ny=16, unanchored=false, sigma_c=0.0)
    h = 1 / ny
    # Each circle has radius > 2h, every domain margin > 3h and, for the
    # two-body case, the surface gap > 3h. Off-grid centres avoid tangencies.
    circles = periodic_y ? ((6.13h, 6.87h, 2.21h), (17.13h, 8.37h, 2.21h)) :
                           (((nx / 2 + 0.13) * h, (ny / 2 - 0.13) * h, 2.21h),)
    ib = fv_immersed_walls(nx, ny;
        walls=map(c -> FVCircleWall(c...), circles), h,
        closure=:quadratic, mass=:M3, pressure=:linear)
    Lx, Ly = nx * h, ny * h
    wall_T = (wall, x, y) -> (wall == 1 ? 1.55 : 1.10) + 0.04sin(2pi * y / Ly)
    wall_c = (wall, x, y) -> (wall == 1 ? 2.95 : 2.05) + 0.06cos(2pi * x / Lx)
    energy = (
        FVEnergy(; alpha=0.08, sigma=0.30, T_ref=_FV2SA_TREF,
            bottom=periodic_y ? :adiabatic : 1.0,
            top=periodic_y ? :adiabatic : 1.4, solid=wall_T,
            source=(x, y) -> 0.003sin(2pi * x / Lx + 0.2)),
        FVEnergy(; alpha=0.025, sigma=sigma_c, T_ref=_FV2SA_CREF,
            bottom=periodic_y ? :adiabatic : 2.0,
            top=periodic_y ? :adiabatic : 2.8,
            solid=unanchored ? :adiabatic : wall_c,
            source=(x, y) -> 0.007cos(2pi * y / Ly + 0.3)))
    law, _ = _fv2sa_model()
    viscosity = FVLawViscosity(law, theta,
        (FVStateTemperature(), FVStateScalar(2)); eps=0.02)
    bc = periodic_y ? (W=:periodic, E=:periodic, S=:periodic, N=:periodic) :
                      (W=:periodic, E=:periodic, S=:wall, N=:wall)
    return fv_steady_problem(nx, ny; h, bc, conv=true, immersed=ib,
        wall_flux=0.0, viscosity, energy,
        source=(x, y) -> (0.06, periodic_y ? 0.0 : 0.001sin(2pi * x / Lx + 0.3), 0.0))
end

function _fv2sa_initial(p; perturbed=false)
    a = perturbed ? 1.0 : 0.0
    U = fv_state(p, (x, y) -> a * (0.02 + 0.01sin(3x + y)),
        (x, y) -> a * 0.01cos(x - 2y), (x, y) -> a * 0.03sin(2x + 3y),
        ((x, y) -> 1.25 + a * 0.10sin(x + 2y),
         (x, y) -> 2.45 + a * 0.15cos(2x - y)))
    if perturbed
        U[fv_nunknowns(p.grid)+1:end] .= 0.001
    end
    return U
end

function _fv2sa_objective(p)
    g = p.grid
    index = [fv_index(g, i, j, comp)
        for j in 2:3:g.Ny-1 for i in (3, g.Nx ÷ 2, g.Nx - 2) for comp in 1:2
        if p.tag[i, j] != FV_CELL_SOLID]
    return FVStateObs(reshape(index, 1, :), ones(1, length(index)),
        zeros(length(index)), inv(sqrt(length(index))))
end

function _fv2sa_dense_jacobian(p, U)
    # Independent one-column seeds: no pattern, colouring or assembler input.
    D = ForwardDiff.Dual{KrakeNN.FVJacobianTag,Float64,1}
    X = D.(U); R = similar(X); J = zeros(length(U), length(U))
    for col in eachindex(U)
        X[col] = D(U[col], ForwardDiff.Partials((1.0,)))
        fv_residual!(R, X, p)
        for row in eachindex(U)
            J[row, col] = ForwardDiff.partials(R[row])[1]
        end
        X[col] = D(U[col])
    end
    return J
end

function _fv2sa_solve!(s, U)
    stats = fv_newton!(s, U; maxit=30)
    @test stats.converged
    stats.converged || error("S2 primal solve failed before derivative checks")
    @test maximum(last(stats.equation_inf)) <= 1e-10
    @test last(stats.temperature_increment) <= 1e-10
    # The production stopping gate is scaled. Two final unshifted corrections
    # expose smaller FD signals, as in the existing thermal-adjoint tests.
    for _ in 1:2
        fv_newton_finalize!(s, U)
        fv_residual!(s.R, U, s.prob)
        lin_solve!(s.dU, s.cache, s.R)
        U .-= s.dU
    end
    fv_newton_finalize!(s, U)
    fv_residual!(s.R, U, s.prob)
    lin_solve!(s.dU, s.cache, s.R)
    return copy(s.dU), norm(s.R, Inf)
end

function _fv2sa_fluxes(p, U)
    # Watch all upwind switches, including M3-corrected immersed-wall fluxes.
    g = p.grid; flux = Float64[]
    qcut, wvel, closure = KrakeNN._fv_immersed_args(p.immersed)
    pair = KrakeNN._fv_face_pair(p.immersed)
    visc = KrakeNN._fv_bind_viscosity(p.visc, U, g)
    for j in 1:g.Ny, i in 1:g.Nx
        p.tag[i, j] == FV_CELL_SOLID && continue
        gp = KrakeNN._fv_cell_grad(U, p.tag, p.bvel, g, i, j, qcut, wvel, closure)
        for d in 1:4
            kind, ii, jj = KrakeNN._fv_face_kind(g, p.tag, i, j, d)
            if kind == KrakeNN._FV_F_INT && d in (1, 3)
                gn = KrakeNN._fv_cell_grad(U, p.tag, p.bvel, g, ii, jj, qcut, wvel, closure)
                up, vp, pp = ntuple(c -> U[fv_index(g, i, j, c)], 3)
                un, vn, pn = ntuple(c -> U[fv_index(g, ii, jj, c)], 3)
                grad = d == 1 ? ((un-up)/g.h, (gp[2]+gn[2])/2,
                    (vn-vp)/g.h, (gp[4]+gn[4])/2) :
                    ((gp[1]+gn[1])/2, (un-up)/g.h, (gp[3]+gn[3])/2, (vn-vp)/g.h)
                nu = KrakeNN._fv_face_nu(visc, p.nu[i,j], p.nu[ii,jj], grad..., i,j,ii,jj)
                push!(flux, KrakeNN._fv_interior_mass_flux(g.h, g.conv, up,vp,pp,un,vn,pn,
                    gp,gn,nu,d == 1,1))
            elseif kind == KrakeNN._FV_F_DIRICHLET &&
                   KrakeNN._fv_immersed_face(g, qcut, i, j, d)
                data = KrakeNN._fv_wall_data(U, p.bvel, g, i, j, d, qcut, wvel, closure)
                raw = g.h * (d in (1, 3) ? 1 : -1) * data[d <= 2 ? 6 : 7]
                push!(flux, KrakeNN._fv_corrected_wall_mass(raw, U, g, i, j, d, pair))
            end
        end
    end
    return flux
end

function _fv2sa_fd(p, U, theta, obj, gradient, direction; label)
    s = fv_newton_solver(p); map = FVLawParameters(length(theta))
    exact = dot(gradient, direction); baseflux = _fv2sa_fluxes(p, U)
    absolute = Float64[]; relative = Float64[]; noise = Float64[]; switches = Int[]
    for step in _FV2SA_STEPS
        values = Float64[]; correction_errors = Float64[]; changed = 0
        for sign in (-1, 1)
            fv_set_params!(s, map, theta .+ sign * step .* direction)
            V = copy(U); correction, _ = _fv2sa_solve!(s, V)
            push!(values, fv_objective(obj, V, s.prob))
            push!(correction_errors, abs(fv_objective(obj, V-correction, s.prob)-last(values)))
            changed += count(signbit.(_fv2sa_fluxes(s.prob, V)) .!= signbit.(baseflux))
        end
        fd = (values[2] - values[1]) / (2step)
        push!(absolute, abs(fd - exact))
        push!(relative, last(absolute) / max(abs(exact), eps(Float64)))
        push!(noise, sum(correction_errors) / max(abs(values[2]-values[1]), eps(Float64)))
        push!(switches, changed)
    end
    best = argmin(relative)
    @test abs(exact) > 1e-10 # The chosen direction must exercise a visible response.
    @test relative[best] <= 1e-6
    @test absolute[best] <= 1e-9 + 1e-6 * abs(exact)
    @test noise[best] <= 1e-4
    @test switches[best] == 0
    @info "S2 full-resolve FD" label exact steps=_FV2SA_STEPS absolute=Tuple(absolute) relative=Tuple(relative) correction_to_signal=Tuple(noise) switches=Tuple(switches)
end

function _fv2sa_adjoint_case(; periodic_y=false)
    _, theta = _fv2sa_model(); p = _fv2sa_problem(theta; periodic_y)
    @test count(==(FV_CELL_PINNED), p.tag) == 1
    @test length(p.immersed.mass.Q) == (periodic_y ? 2 : 1)
    @test all(iszero, p.immersed.mass.Q)
    s = fv_newton_solver(p); U = _fv2sa_initial(p); _fv2sa_solve!(s, U)
    obj = _fv2sa_objective(p); map = FVLawParameters(length(theta))
    ws = fv_adjoint_workspace(s, map)
    result = fv_steady_gradient(s, U, theta, obj; params=map, ws)
    duals = fv_steady_gradient(s, U, theta, obj; params=map, ws,
        law_gradient=:duals, finalize=false)
    @test _fv2sa_rel(result.grad, duals.grad) <= 1e-12
    @test norm(transpose(s.J)*result.λ-result.gU) / norm(result.gU) <= 1e-10
    @test all(iszero, result.explicit)
    velocity = vcat(_fv2sa_rows(p, 1), _fv2sa_rows(p, 2))
    @test all(in(velocity), fv_objective_support(obj, p))
    @test iszero(result.gU[_fv2sa_rows(p, 4)])
    @test iszero(result.gU[_fv2sa_rows(p, 5)])
    @test norm(Array(result.λ)[_fv2sa_rows(p, 5)]) > 1e-10
    # The pressure row fixes the additive pressure constant, including on the
    # torus; the M3 body unknowns have their own physical mass constraints.
    pin = only(findall(==(FV_CELL_PINNED), p.tag))
    row = fv_index(p.grid, Tuple(pin)..., 3)
    @test s.J[row, row] == 1.0
    @test count(!iszero, Array(s.J[row, :])) == 1
    rng = MersenneTwister(12172)
    d0 = zeros(length(theta)); d0[end] = 1.0
    dc = zeros(length(theta)); dc[5:6] .= (0.6, -0.4)
    dr = normalize(randn(rng, length(theta)))
    for (name, direction) in ((:output, d0), (:scalar2_weights, dc), (:random, dr))
        _fv2sa_fd(p, U, theta, obj, result.grad, direction; label=(periodic_y, name))
    end
    @test s.n_factorize == 1
    return nothing
end

@testset "FV two scalars adjoint (S2)" begin
    @testset "absolute scalar selectors and legacy temperature equivalence" begin
        _, theta = _fv2sa_model()
        p = _fv2sa_problem(theta; nx=12, ny=12); U = _fv2sa_initial(p; perturbed=true)
        bound = KrakeNN._fv_bind_viscosity(p.visc, U, p.grid)
        i, j = 2, 3
        T, c = fv_fields(p, U)[4:5]
        @test bound.fields[1][i,j] == T[i,j]
        @test bound.fields[2][i,j] == c[i,j]
        @test bound.fields[2][i,j] == U[fv_index(p.grid,i,j,5)] + _FV2SA_CREF
        @test bound.fields[2][i,j] != U[fv_index(p.grid,i,j,4)] + _FV2SA_TREF
        # A prescribed absolute-c matrix independently reproduces selector 2.
        law, _ = _fv2sa_model()
        matrixvisc = FVLawViscosity(law, theta, (FVStateTemperature(), c); eps=0.02)
        matrixprob = KrakeNN._fv_with(p; visc=matrixvisc)
        @test fv_residual(U, matrixprob) == fv_residual(U, p)
        v1 = FVLawViscosity(law, theta, (FVStateScalar(1), FVStateScalar(2)); eps=0.02)
        p1 = KrakeNN._fv_with(p; visc=v1)
        @test fv_residual(U, p1) == fv_residual(U, p)
        @test fv_jacobian_pattern(p1) == fv_jacobian_pattern(p)
        # Selection bounds belong to the problem, which knows the tuple size.
        for bad in (0, 3)
            @test_throws ArgumentError KrakeNN._fv_with(p;
                visc=FVLawViscosity(law, theta, (FVStateTemperature(), FVStateScalar(bad)); eps=0.02))
        end
    end

    @testset "own-scalar reference viscosity and stopping scales" begin
        law, theta = _fv2sa_model(); p = _fv2sa_problem(theta; nx=12, ny=12)
        reference = KrakeNN._fv_scalars_reference_viscosity(p.visc, p.energy)
        @test reference.fields[1][2,3] == 1.0
        @test reference.fields[2][2,3] == 2.0
        # At rest the regularised shear is eps=.02. Use the public law,
        # independently of the reference-viscosity/stopping-scale helpers.
        expected_nu = law_value(law, (0.02, 1.0, 2.0), theta)
        scales = KrakeNN._fv_energy_scales(p)
        @test isapprox(scales.nu_ref, expected_nu; rtol=1e-12)
        H = p.grid.Ny * p.grid.h
        for (k, e) in enumerate(p.energy.scalars)
            temperatures = KrakeNN._fv_energy_prescribed_temperatures(e)
            expected_delta = max(e.sigma_nom * expected_nu * scales.Uc^2 / e.alpha,
                maximum(temperatures)-minimum(temperatures), 1.0)
            @test isapprox(scales.deltaT[k], expected_delta; rtol=1e-12)
            @test scales.equations[3+k] == e.alpha * scales.deltaT[k] * p.grid.h^2 / H^2
        end
        law4 = LearnedViscosity(TinyMLP{4,2,1}(); nu_ref=0.3, monotone=false)
        repeated = FVLawViscosity(law4, zeros(law_nparams(law4)),
            (FVStateScalar(2), FVStateTemperature(), FVStateScalar(2)); eps=0.02)
        @test KrakeNN._fv_state_scalar_slots(repeated) == (1, 2)
        @test KrakeNN._fv_state_scalar_slots(p.visc) == (1, 2)
    end

    @testset "scalar selector 1 accepts bare energy" begin
        law = LearnedViscosity(TinyMLP{2,2,1}(; shift=(log(0.02), 1.0));
            nu_ref=0.3, monotone=false)
        theta = [0.1, -0.08, 0.3, -0.22, 0.05, -0.03, 0.2, -0.16, 0.02]
        energy = FVEnergy(; alpha=0.08, bottom=1.0, top=1.4, T_ref=_FV2SA_TREF)
        bc = (W=:periodic, E=:periodic, S=:wall, N=:wall)
        ps = fv_steady_problem(4, 5; bc, energy,
            viscosity=FVLawViscosity(law, theta, (FVStateScalar(1),); eps=0.02))
        pt = fv_steady_problem(4, 5; bc, energy,
            viscosity=FVLawViscosity(law, theta, (FVStateTemperature(),); eps=0.02))
        U = fv_state(ps, (x,y)->0.02sin(x+2y), (x,y)->0.01cos(2x-y),
            (x,y)->0.03sin(x+y), (x,y)->1.0+0.4y)
        @test fv_residual(U, ps) == fv_residual(U, pt)
        @test KrakeNN._fv_bind_viscosity(ps.visc, U, ps.grid).fields[1][2,3] ==
            U[fv_index(ps.grid,2,3,4)] + _FV2SA_TREF
        @test_throws ArgumentError fv_steady_problem(4, 5; bc, energy,
            viscosity=FVLawViscosity(law, theta, (FVStateScalar(2),); eps=0.02))
    end

    @testset "dense state and parameter derivatives include scalar 2" begin
        _, theta = _fv2sa_model()
        # Nonzero sigma_c is intentional only here: every scalar heating term
        # must reach the cotangent. Resolved concentration cases use sigma_c=0.
        p = _fv2sa_problem(theta; nx=12, ny=12, sigma_c=0.17)
        U = _fv2sa_initial(p; perturbed=true)
        s = fv_newton_solver(p); Jref = _fv2sa_dense_jacobian(p, U)
        J = Matrix(fv_jacobian!(s, U)); pattern = Matrix(fv_jacobian_pattern(p))
        @test all(isfinite, Jref) && all(isfinite, J)
        @test isempty(findall((.!iszero.(Jref)) .& .!pattern))
        @test maximum(abs, J-Jref) <= 1e-12 * max(maximum(abs, Jref), 1.0)
        flow = vcat(_fv2sa_rows(p, 1), _fv2sa_rows(p, 2))
        Trows, crows = _fv2sa_rows(p, 4), _fv2sa_rows(p, 5)
        @test maximum(abs, Jref[flow, Trows]) > 0
        @test maximum(abs, Jref[flow, crows]) > 0
        @test maximum(abs, Jref[Trows, crows]) > 0
        @test maximum(abs, Jref[crows, Trows]) > 0
        @test maximum(abs, Jref[crows, fv_nunknowns(p.grid)+1:end]) > 0
        map = FVLawParameters(length(theta)); ws = fv_adjoint_workspace(s, map)
        # Dense ForwardDiff differentiates the complete residual independently
        # of the face-viscosity capture or its parameter-dual chunk machinery.
        Rtheta = ForwardDiff.jacobian(t -> fv_residual(U, fv_param_problem(map, p, t)), theta)
        rng = MersenneTwister(12173)
        for only_c in (false, true)
            lambda = only_c ? zeros(length(U)) : randn(rng, length(U))
            lambda[crows] .= randn(rng, length(crows))
            copyto!(ws.λ, lambda)
            capture = KrakeNN._fv_param_cotangent!(ws, map, s, U, theta)
            duals = KrakeNN._fv_param_cotangent!(ws, map, s, U, theta; law_gradient=:duals)
            reference = -transpose(Rtheta) * lambda
            @test norm(reference) > 1e-8
            @test _fv2sa_rel(capture, reference) <= 1e-12
            @test _fv2sa_rel(capture, duals) <= 1e-12
            if only_c
                p0 = _fv2sa_problem(theta; nx=12, ny=12)
                s0 = fv_newton_solver(p0); w0 = fv_adjoint_workspace(s0, map)
                copyto!(w0.λ, lambda)
                transport = KrakeNN._fv_param_cotangent!(w0, map, s0, U, theta)
                transport_ref = -ForwardDiff.gradient(t -> dot(lambda,
                    fv_residual(U, fv_param_problem(map, p0, t))), theta)
                @test norm(transport_ref) > 1e-8
                @test _fv2sa_rel(transport, transport_ref) <= 1e-12
                @test norm(capture-transport) > 1e-8
            end
        end
    end

    @testset "x-periodic channel, one M3 circle, velocity objective" begin
        _fv2sa_adjoint_case()
    end

    @testset "doubly periodic, two M3 circles, velocity objective" begin
        _fv2sa_adjoint_case(; periodic_y=true)
        _, theta = _fv2sa_model()
        # Pressure fixing cannot remove a free scalar constant. With all
        # exterior sides periodic and adiabatic obstacles, c has no anchor.
        message = try
            _fv2sa_problem(theta; periodic_y=true, unanchored=true)
            ""
        catch err
            @test err isa ArgumentError
            sprint(showerror, err)
        end
        @test occursin("no prescribed temperature", message)
    end
end
