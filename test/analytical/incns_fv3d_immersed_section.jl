# Triangle-duct plan, step 2a: extruded immersed polygon section in the 3D FV
# residual (periodic x, one slab), CPU Float64. Runnable alone:
#   julia --project=. test/analytical/incns_fv3d_immersed_section.jl
# (a) small triangle with the Giesekus Reiner-Rivlin law (Psi2): colored
#     Jacobian = dense, full rank after pressure pins;
# (b) mixed section (linear and quadratic links, a vertex in a cut cell, a
#     one-cell region and a multi-cell region; the corner triangle of 1a):
#     M3 flux identity for an arbitrary state, colored = dense, rank,
#     velocities independent of the pinned cell, q = 1e-2/1e-4/1e-8 on one link;
# (c) guard: 3D slice vs the shared 2D residual on the all-quadratic hexagon
#     of 1b, planar flow (v, w), 1e-12. No 3D/2D comparison with linear links
#     (the 3D wall takes gP there, the 2D residual reads O).
# Bounds follow 1b: identities 2048eps times the sum of absolute
# contributions, Jacobian 1e-12 of the dense norm, rank n*eps*sigma_max.
using KrakeNN, Test, LinearAlgebra, ForwardDiff, Random

const _S3_R3 = sqrt(3.0)
const _S3_BC = (W = :periodic, E = :periodic, S = :wall, N = :wall, B = :wall, T = :wall)
const _S3_N = 16
const _S3_H = 1 / 16

# Corner triangle of 1a: 60-degree apex 0.3h from the centre of cell (12, 12)
# along the diagonal (one-cell region there), shifted by (dx, dy).
function _s3_corner(dx = 0.0, dy = 0.0)
    h, a = _S3_H, 0.5
    C = (11.5h + 0.3h / sqrt(2) + dx, 11.5h + 0.3h / sqrt(2) + dy)
    c, sn = cos(-pi / 4), sin(-pi / 4)
    pts = ((-a / 2, -a * _S3_R3 / 2), (a / 2, -a * _S3_R3 / 2), (0.0, 0.0))
    return FVConvexPolygonWall([C[1] + c * p[1] - sn * p[2] for p in pts],
                               [C[2] + sn * p[1] + c * p[2] for p in pts])
end
_s3_mixed(dx = 0.0, dy = 0.0) = fv_immersed_polygon(_S3_N, _S3_N, _s3_corner(dx, dy); h = _S3_H)
_s3_hexagon(cx, cy) = FVConvexPolygonWall([cx + 0.36cos(0.2 + pi * k / 3) for k in 0:5],
                                          [cy + 0.36sin(0.2 + pi * k / 3) for k in 0:5])
_s3_source(x, y, z) = (1 + sin(2pi * y), 0.5cos(2pi * z) + 0.3, 0.4sin(2pi * y) - 0.2, 0.0)

_s3_problem(s; conv = false, kw...) =
    fv_steady_problem(1, size(s.tag)...; h = s.h, bc = _S3_BC, immersed = fv_immersed_section_3d(s),
                      conv, source = _s3_source, kw...)

# Independent expansion of the M3 wall flux with the per-link ghost of the section.
function _s3_raw_flux(U, p, s)
    g, m = p.grid, p.immersed.mass
    flux = zeros(eltype(U), length(m.Q))
    absolute = zero(eltype(U))
    for k in 1:g.Nz, j in 1:g.Ny, e in 1:4
        q = s.qcut[e, j, k]
        q > 0 || continue
        ey, ez = (e == 1) - (e == 2), (e == 3) - (e == 4)
        c = e <= 2 ? 2 : 3
        uP = U[fv_index(g, 1, j, k, c)]
        ghost = s.ghost[e, j, k] == 0x01 ? -uP * (1 - q) / q :
                (1 - q) / (1 + q) * U[fv_index(g, 1, j - ey, k - ez, c)] - 2(1 - q) / q * uP
        F = g.h^2 * (ey + ez) * (uP + ghost) / 2
        flux[p.immersed.face_pair[e, j, k]] += F
        absolute += abs(F)
    end
    return flux, absolute
end

_s3_restore(p) = (tag = copy(p.tag); tag[tag .== FV_CELL_PINNED] .= FV_CELL_FLUID;
                  FVSteadyProblem3D(p.grid, tag, p.nu, p.bvel, p.src, p.visc, p.immersed, nothing, nothing, nothing))

function _s3_active(p)
    active = [fv_index(p.grid, Tuple(c)..., k) for c in findall(!=(FV_CELL_SOLID), p.tag) for k in 1:4]
    append!(active, fv_nunknowns(p.grid)+1:fv_nunknowns(p))
    return active
end

function _s3_rank(J, active)
    sigma = svdvals(J[active, active])
    return count(>(length(active) * eps() * first(sigma)), sigma), sigma
end

# Move the pin of the largest fluid region to its last cell.
function _s3_move_pin!(p, s)
    main = argmax([count(==(r), s.region) for r in 1:s.nregions])
    inmain(c) = s.region[c[2], c[3]] == main
    pin = only(filter(inmain, findall(==(FV_CELL_PINNED), p.tag)))
    p.tag[pin] = FV_CELL_FLUID
    p.tag[last(filter(inmain, findall(!=(FV_CELL_SOLID), p.tag)))] = FV_CELL_PINNED
    return p
end

function _s3_solve(p)
    U = zeros(fv_nunknowns(p))
    R0 = norm(fv_residual(U, p), Inf)
    status = fv_newton!(fv_newton_solver(p), U; atol = 0.0, rtol = 1e-10, maxit = 8)
    return (; U, status, R0, R = norm(fv_residual(U, p), Inf))
end

@testset "2a mixed section: geometry" begin
    s = _s3_mixed()
    @test any(==(0x01), s.ghost) && any(==(0x02), s.ghost)
    @test s.isolated == [(12, 12)] && s.nregions == 2
    w = s.wall
    cut_cells = [(i, j) for j in 1:_S3_N for i in 1:_S3_N if any(>(0), s.qcut[:, i, j])]
    @test any(k -> (ceil(Int, w.x[k] / _S3_H), ceil(Int, w.y[k] / _S3_H)) in cut_cells, eachindex(w.x))
    p = _s3_problem(s)
    @test length(p.immersed.mass.Q) == 2
    @test count(==(FV_CELL_PINNED), p.tag) == 2
    @test_throws ArgumentError fv_steady_problem(1, 16, 16; h = _S3_H, bc = (W = :wall, E = :wall,
        S = :wall, N = :wall, B = :wall, T = :wall), immersed = fv_immersed_section_3d(s))
end

@testset "2a mixed M3 arbitrary-state flux identity conv=$conv" for conv in (false, true)
    s = _s3_mixed()
    p = _s3_problem(s; conv)
    g, m = p.grid, p.immersed.mass
    nlocal = fv_nunknowns(g)
    U = 0.2randn(MersenneTwister(2701), fv_nunknowns(p))
    raw, absolute = _s3_raw_flux(U, p, s)
    corrected = raw - m.A .* U[nlocal+1:end]
    R = fv_residual(U, p)
    restored = fv_residual(U, _s3_restore(p))
    pins = [fv_index(g, Tuple(c)..., 4) for c in findall(==(FV_CELL_PINNED), p.tag)]
    others = [fv_index(g, Tuple(c)..., 4) for c in findall(==(FV_CELL_FLUID), p.tag)]
    lhs = sum(restored[pins])
    rhs = sum(R[nlocal+1:end]) + sum(m.Q) - sum(R[others])   # no external flux
    scale = max(absolute, sum(abs, R[others]), sum(abs, R[nlocal+1:end]), 1e-300)
    @test R[nlocal+1:end] ≈ corrected - m.Q atol = 2048eps() * scale rtol = 0
    @test lhs ≈ rhs atol = 2048eps() * scale rtol = 0
    U[nlocal+1:end] .= (raw - m.Q) ./ m.A
    @test norm(fv_residual(U, p)[nlocal+1:end], Inf) <= 2048eps() * scale
end

@testset "2a mixed colored Jacobian = dense, full rank, conv=$conv" for conv in (false, true)
    p = _s3_problem(_s3_mixed(); conv)
    U = 0.2randn(MersenneTwister(2702), fv_nunknowns(p))
    dense = ForwardDiff.jacobian(x -> fv_residual(x, p), U)
    actual = Matrix(fv_jacobian!(fv_newton_solver(p), U))
    nlocal = fv_nunknowns(p.grid)
    @test norm(actual - dense, Inf) <= 1e-12 * max(norm(dense, Inf), 1)
    @test norm(actual[nlocal+1:end, :] - dense[nlocal+1:end, :], Inf) <= 1e-12 * max(norm(dense, Inf), 1)
    active = _s3_active(p)
    rank, sigma = _s3_rank(dense, active)
    @info "2a mixed pinned Jacobian" conv size=length(active) rank sigma_min=last(sigma) sigma_max=first(sigma)
    @test rank == length(active)
end

@testset "2a small triangle, Giesekus Psi2: colored Jacobian = dense, full rank" begin
    h, a = 1 / 12, 0.5
    A = (2.13h, 2.13h)
    w = FVConvexPolygonWall([A[1], A[1] + a, A[1] + a / 2], [A[2], A[2], A[2] + a * _S3_R3 / 2])
    s = fv_immersed_polygon(12, 12, w; h)
    eta = FVLawViscosity(GiesekusViscosityLaw(), [1.0, 1.0, 0.4, 0.4]; eps = 1e-4)
    psi2 = FVLawViscosity(GiesekusPsi2Law(), [1.0, 0.4, 0.4]; eps = 1e-4)
    p = _s3_problem(s; conv = true, viscosity = FVReinerRivlinViscosity(eta, psi2))
    U = 0.2randn(MersenneTwister(2703), fv_nunknowns(p))
    dense = ForwardDiff.jacobian(x -> fv_residual(x, p), U)
    actual = Matrix(fv_jacobian!(fv_newton_solver(p), U))
    @test any(==(0x01), s.ghost)
    @test norm(actual - dense, Inf) <= 1e-12 * max(norm(dense, Inf), 1)
    active = _s3_active(p)
    rank, sigma = _s3_rank(dense, active)
    @info "2a Giesekus triangle pinned Jacobian" size=length(active) rank sigma_min=last(sigma) sigma_max=first(sigma)
    @test rank == length(active)
end

@testset "2a mixed velocities independent of the pinned cell" begin
    s = _s3_mixed()
    a = _s3_solve(_s3_problem(s))
    b = _s3_solve(_s3_move_pin!(_s3_problem(s), s))
    @test a.status.converged
    @test b.status.converged
    p = _s3_problem(s)
    cells = findall(!=(FV_CELL_SOLID), p.tag)
    vel = [fv_index(p.grid, Tuple(c)..., k) for c in cells for k in 1:3]
    dp = zeros(length(cells))
    for r in 1:s.nregions   # gauge alignment per fluid region only
        idx = [l for (l, c) in enumerate(cells) if s.region[c[2], c[3]] == r]
        prs = [fv_index(p.grid, Tuple(cells[l])..., 4) for l in idx]
        d = a.U[prs] - b.U[prs]
        dp[idx] .= d .- sum(d) / length(d)
    end
    prs = [fv_index(p.grid, Tuple(c)..., 4) for c in cells]
    @info "2a pin independence" max_velocity=norm(a.U[vel], Inf) dv=norm(a.U[vel] - b.U[vel], Inf) dp=norm(dp, Inf)
    @test norm(a.U[vel] - b.U[vel], Inf) <= 1e-10 * max(norm(a.U[vel], Inf), 1)
    @test norm(dp, Inf) <= 1e-9 * max(norm(a.U[prs], Inf), 1)
end

@testset "2a mixed small cut fraction q=$target on one link" for target in (1e-2, 1e-4, 1e-8)
    base = _s3_mixed()
    main = argmax([count(==(r), base.region) for r in 1:base.nregions])
    # the quadratic link of the main region with the smallest q; translate the
    # polygon along that link so that it gets q = target
    links = [c for c in findall(==(0x02), base.ghost) if base.region[c[2], c[3]] == main]
    q0, l0 = findmin(c -> base.qcut[c], links)
    c0 = links[l0]
    e = c0[1]
    shift = (e == 1 || e == 3 ? 1 : -1) * (target - q0) * _S3_H
    s = e <= 2 ? _s3_mixed(shift, 0.0) : _s3_mixed(0.0, shift)
    @test s.qcut[c0] ≈ target rtol = 1e-6
    @test any(==(0x01), s.ghost) && s.ghost[c0] == 0x02
    p = _s3_problem(s)
    r = _s3_solve(p)
    active = _s3_active(p)
    _, sigma = _s3_rank(Matrix(fv_jacobian!(fv_newton_solver(p), r.U)), active)
    @info "2a small q" target link=Tuple(c0) qmin=minimum(s.qcut[s.qcut .> 0]) isolated=s.isolated iterations=r.status.iterations residual=r.R initial=r.R0 condition=first(sigma) / last(sigma)
    @test r.status.converged
    @test r.R <= 1e-8 * r.R0
end

@testset "2a guard: 3D slice = shared 2D residual on the hexagon, conv=$conv" for conv in (false, true)
    N, h = _S3_N, _S3_H
    s = fv_immersed_polygon(N, N, _s3_hexagon(0.531, 0.517); h)
    @test all(g -> g != 0x01, s.ghost)
    nu2 = [1 + 0.3sin(2pi * (i - 0.5) * h) * cos(2pi * (j - 0.5) * h) for i in 1:N, j in 1:N]
    p2 = fv_steady_problem(N, N; h, immersed = fv_immersed_boundary(s; mass = :M3), wall_flux = 0.0,
                           conv, nu = nu2, source = (x, y) -> (1 + sin(2pi * y), 0.5cos(2pi * x) + 0.3, 0.0))
    p3 = fv_steady_problem(1, N, N; h, bc = _S3_BC, immersed = fv_immersed_section_3d(s), conv,
                           nu = reshape(nu2, 1, N, N),
                           source = (x, y, z) -> (0.0, 1 + sin(2pi * z), 0.5cos(2pi * y) + 0.3, 0.0))
    g2, g3 = p2.grid, p3.grid
    n2, n3 = fv_nunknowns(g2), fv_nunknowns(g3)
    @test fv_nunknowns(p2) - n2 == fv_nunknowns(p3) - n3 == 1
    @test findall(==(FV_CELL_PINNED), p2.tag) == [CartesianIndex(c[2], c[3])
                                                  for c in findall(==(FV_CELL_PINNED), p3.tag)]
    U2 = 0.2randn(MersenneTwister(2704), fv_nunknowns(p2))
    U3 = zeros(fv_nunknowns(p3))
    for j in 1:N, i in 1:N
        for c in 1:3
            U3[fv_index(g3, 1, i, j, c + 1)] = U2[fv_index(g2, i, j, c)]
        end
    end
    U3[n3+1:end] .= U2[n2+1:end]
    R2 = fv_residual(U2, p2)
    R3 = fv_residual(U3, p3)
    expect = zeros(length(R3)); got = zeros(length(R3)); l = 0
    for j in 1:N, i in 1:N
        t = p2.tag[i, j]
        t == FV_CELL_SOLID && continue
        for c in 1:3
            l += 1
            got[l] = R3[fv_index(g3, 1, i, j, c + 1)]
            expect[l] = (c == 3 && t == FV_CELL_PINNED ? 1 : h) * R2[fv_index(g2, i, j, c)]
        end
        l += 1
        got[l] = R3[fv_index(g3, 1, i, j, 1)]   # axial row of a planar flow: zero
    end
    l += 1
    got[l] = R3[n3+1]; expect[l] = h * R2[n2+1]
    scale = max(norm(expect, Inf), 1e-300)
    @info "2a guard 3D vs 2D" conv max_difference=norm(got - expect, Inf) scale
    @test norm(got - expect, Inf) <= 1e-12 * scale
end
