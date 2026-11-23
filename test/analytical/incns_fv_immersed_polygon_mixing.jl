# Triangle-duct plan, step 1b (the part the existing 2D residual supports):
# a closed convex polygon (hexagon, fluid inside, every cut quadratic) through
# fv_steady_problem with M3. Runnable alone:
#   julia --project=. test/analytical/incns_fv_immersed_polygon_mixing.jl
# The per-link mixing of linear and quadratic closures (sharp corners,
# one-cell regions) needs the residual to read a per-link closure; the
# current residual applies one closure to every cut. Here we check that such
# sections are rejected, and test everything else on the hexagon.
# Bounds follow incns_fv_immersed_m3_algebra.jl: identities 2048eps times the
# sum of absolute contributions, Jacobian 1e-12 of the dense norm, rank
# n*eps*sigma_max.
using KrakeNN, Test, LinearAlgebra, ForwardDiff, Random

const _MIX_N = 16
const _MIX_H = 1 / 16

_mix_hexagon(cx, cy) = FVConvexPolygonWall([cx + 0.36cos(0.2 + pi * k / 3) for k in 0:5],
                                           [cy + 0.36sin(0.2 + pi * k / 3) for k in 0:5])
_mix_section(dx=0.0) = fv_immersed_polygon(_MIX_N, _MIX_N, _mix_hexagon(0.531 + dx, 0.517); h=_MIX_H)
_mix_source(x, y) = (1 + sin(2pi * y), 0.5cos(2pi * x) + 0.3, 0.0)

function _mix_problem(s; conv=false)
    ib = fv_immersed_boundary(s; mass=:M3)
    return fv_steady_problem(_MIX_N, _MIX_N; h=_MIX_H, immersed=ib, wall_flux=0.0, conv,
                             nu=1.0, source=_mix_source)
end

# Independent expansion of the wall flux with the per-link ghost of the section.
function _mix_raw_flux(U, p, s)
    g, ib = p.grid, p.immersed
    flux = zeros(eltype(U), length(ib.mass.Q))
    absolute = zero(eltype(U))
    for j in 1:g.Ny, i in 1:g.Nx, d in 1:4
        q = s.qcut[d, i, j]
        q > 0 || continue
        ex, ey = (d == 1) - (d == 2), (d == 3) - (d == 4)
        c = d <= 2 ? 1 : 2
        uO, uP = U[fv_index(g, i - ex, j - ey, c)], U[fv_index(g, i, j, c)]
        ghost = s.ghost[d, i, j] == 0x01 ? -uP * (1 - q) / q :
                (1 - q) / (1 + q) * uO - 2(1 - q) / q * uP
        F = g.h * (ex + ey) * (uP + ghost) / 2
        flux[ib.mass.face_pair[d, i, j]] += F
        absolute += abs(F)
    end
    return flux, absolute
end

_mix_restore(p) = (tag = copy(p.tag); tag[tag .== FV_CELL_PINNED] .= FV_CELL_FLUID;
                   FVSteadyProblem2D(p.grid, tag, p.nu, p.bvel, p.src, p.visc, p.immersed))

function _mix_active(p)
    ncell = 3p.grid.Nx * p.grid.Ny
    active = [fv_index(p.grid, Tuple(c)..., k) for c in findall(!=(FV_CELL_SOLID), p.tag) for k in 1:3]
    append!(active, ncell+1:fv_nunknowns(p))
    return active
end

function _mix_solve(p; pin=:auto)
    if pin == :last
        cells = findall(!=(FV_CELL_SOLID), p.tag)
        p.tag[only(findall(==(FV_CELL_PINNED), p.tag))] = FV_CELL_FLUID
        p.tag[last(cells)] = FV_CELL_PINNED
    end
    U = zeros(fv_nunknowns(p))
    R0 = norm(fv_residual(U, p), Inf)
    status = fv_newton!(fv_newton_solver(p), U; atol=0.0, rtol=1e-10, maxit=8)
    return (; U, status, R0, R=norm(fv_residual(U, p), Inf))
end

@testset "1b hexagon section: geometry" begin
    s = _mix_section()
    @test all(g -> g != 0x01, s.ghost)        # every cut is quadratic
    @test isempty(s.isolated)
    @test s.nregions == 1
    # at least one polygon vertex lies inside a cut cell
    w = s.wall
    cut_cells = [(i, j) for j in 1:_MIX_N for i in 1:_MIX_N if any(>(0), s.qcut[:, i, j])]
    @test any(k -> (ceil(Int, w.x[k] / _MIX_H), ceil(Int, w.y[k] / _MIX_H)) in cut_cells, eachindex(w.x))
    # the vertex cell (11,14) also carries the smallest east q (used below)
    # no fluid cell touches the domain sides: no external flux
    @test all(s.tag[[1, _MIX_N], :] .== FV_CELL_SOLID) && all(s.tag[:, [1, _MIX_N]] .== FV_CELL_SOLID)
    @test length(_mix_problem(s).immersed.mass.Q) == 1
end

@testset "1b sections with linear links are rejected by the global-closure residual" begin
    h = 1 / 24
    a = 0.5
    tri = FVConvexPolygonWall([6.13h, 6.13h + a, 6.13h + a / 2], [6.13h, 6.13h, 6.13h + a * sqrt(3) / 2])
    @test_throws ArgumentError fv_immersed_boundary(fv_immersed_polygon(24, 24, tri; h))
    h = 1 / 16
    C = (11.5h + 0.3h / sqrt(2), 11.5h + 0.3h / sqrt(2))
    c, sn = cos(-pi / 4), sin(-pi / 4)
    pts = ((-a / 2, -a * sqrt(3) / 2), (a / 2, -a * sqrt(3) / 2), (0.0, 0.0))
    corner = FVConvexPolygonWall([C[1] + c * p[1] - sn * p[2] for p in pts],
                                 [C[2] + sn * p[1] + c * p[2] for p in pts])
    @test_throws ArgumentError fv_immersed_boundary(fv_immersed_polygon(16, 16, corner; h))
end

@testset "1b M3 arbitrary-state flux identity conv=$conv" for conv in (false, true)
    s = _mix_section()
    p = _mix_problem(s; conv)
    g, m = p.grid, p.immersed.mass
    ncell = 3g.Nx * g.Ny
    U = 0.2randn(MersenneTwister(1701), fv_nunknowns(p))
    raw, absolute = _mix_raw_flux(U, p, s)
    corrected = raw - m.A .* U[ncell+1:end]
    R = fv_residual(U, p)
    restored = fv_residual(U, _mix_restore(p))
    pins = [fv_index(g, Tuple(c)..., 3) for c in findall(==(FV_CELL_PINNED), p.tag)]
    others = [fv_index(g, Tuple(c)..., 3) for c in findall(==(FV_CELL_FLUID), p.tag)]
    lhs = sum(restored[pins])
    rhs = sum(R[ncell+1:end]) + sum(m.Q) - sum(R[others])   # no external flux
    scale = max(absolute, sum(abs, R[others]), sum(abs, R[ncell+1:end]), 1)
    @test R[ncell+1:end] ≈ corrected - m.Q atol=2048eps() * scale rtol=0
    @test lhs ≈ rhs atol=2048eps() * scale rtol=0
    U[ncell+1:end] .= (raw - m.Q) ./ m.A
    Rzero = fv_residual(U, p)
    @test norm(Rzero[ncell+1:end], Inf) <= 2048eps() * scale
    @test sum(raw - m.A .* U[ncell+1:end]) ≈ sum(m.Q) atol=2048eps() * scale rtol=0
end

@testset "1b colored Jacobian = dense, full rank after pressure pins, conv=$conv" for conv in (false, true)
    p = _mix_problem(_mix_section(); conv)
    U = 0.2randn(MersenneTwister(1702), fv_nunknowns(p))
    dense = ForwardDiff.jacobian(x -> fv_residual(x, p), U)
    actual = Matrix(fv_jacobian!(fv_newton_solver(p), U))
    ncell = 3p.grid.Nx * p.grid.Ny
    @test norm(actual - dense, Inf) <= 1e-12 * max(norm(dense, Inf), 1)
    @test norm(actual[ncell+1:end, :] - dense[ncell+1:end, :], Inf) <= 1e-12 * max(norm(dense, Inf), 1)
    active = _mix_active(p)
    sigma = svdvals(dense[active, active])
    rank = count(>(length(active) * eps() * first(sigma)), sigma)
    @info "1b hexagon pinned Jacobian" conv size=length(active) rank sigma_min=last(sigma) sigma_max=first(sigma)
    @test rank == length(active)
end

@testset "1b velocities independent of the pinned cell" begin
    s = _mix_section()
    a = _mix_solve(_mix_problem(s))
    b = _mix_solve(_mix_problem(s); pin=:last)
    @test a.status.converged
    @test b.status.converged
    p = _mix_problem(s)
    cells = findall(!=(FV_CELL_SOLID), p.tag)
    vel = [fv_index(p.grid, Tuple(c)..., k) for c in cells for k in 1:2]
    prs = [fv_index(p.grid, Tuple(c)..., 3) for c in cells]
    dp = a.U[prs] - b.U[prs]
    dp .-= sum(dp) / length(dp)   # gauge alignment only
    @info "1b pin independence" max_velocity=norm(a.U[vel], Inf) dv=norm(a.U[vel] - b.U[vel], Inf) dp=norm(dp, Inf)
    @test norm(a.U[vel] - b.U[vel], Inf) <= 1e-10 * max(norm(a.U[vel], Inf), 1)
    @test norm(dp, Inf) <= 1e-9 * max(norm(a.U[prs], Inf), 1)
end

@testset "1b small cut fraction q=$target on one link" for target in (1e-2, 1e-4, 1e-8)
    base = _mix_section()
    # the east link with the smallest q; translate the hexagon in x so that
    # this link gets q = target
    east = [c for c in findall(>(0), base.qcut) if c[1] == 1]
    q0, k0 = findmin(c -> base.qcut[c], east)
    c0 = east[k0]
    s = _mix_section((target - q0) * _MIX_H)
    @test s.qcut[c0] ≈ target rtol=1e-6
    @test all(g -> g != 0x01, s.ghost) && isempty(s.isolated)
    p = _mix_problem(s)
    r = _mix_solve(p)
    active = _mix_active(p)
    J = Matrix(fv_jacobian!(fv_newton_solver(p), r.U))[active, active]
    sigma = svdvals(J)
    @info "1b small q" target link=Tuple(c0) qmin=minimum(s.qcut[s.qcut .> 0]) iterations=r.status.iterations residual=r.R initial=r.R0 condition=first(sigma) / last(sigma)
    @test r.status.converged
    @test r.R <= 1e-8 * r.R0
end
