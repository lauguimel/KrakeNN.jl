# Triangle-duct plan, step 1a: closed convex polygon immersed wall (fluid
# inside), 2D lowering only. Geometry checks, no residual. Runnable alone:
#   julia --project=. test/analytical/incns_fv_immersed_polygon.jl
# Tolerances: areas 1e-12 relative (plan); closure/boundary points 1e-12*h
# absolute (rounding is ~1e-16 here); epsilon cases use eps = 1e-7 h, and q
# values of size eps are compared relatively at 1e-6 (cancellation ~1e-8).
using KrakeNN, Test, LinearAlgebra

const _POLY_R3 = sqrt(3.0)

# Equilateral triangle, base horizontal, apex up, from its lower-left vertex,
# optionally rotated by `rot` about its centroid.
function _poly_triangle(A, a; rot=0.0)
    x = [A[1], A[1] + a, A[1] + a / 2]
    y = [A[2], A[2], A[2] + a * _POLY_R3 / 2]
    if rot != 0
        cx, cy = sum(x) / 3, sum(y) / 3
        c, s = cos(rot), sin(rot)
        x, y = [cx + c * (x[k] - cx) - s * (y[k] - cy) for k in 1:3],
               [cy + s * (x[k] - cx) + c * (y[k] - cy) for k in 1:3]
    end
    return FVConvexPolygonWall(x, y)
end
# Same triangle given by its apex C (apex up).
_poly_apex(C, a) = FVConvexPolygonWall([C[1] - a / 2, C[1] + a / 2, C[1]],
                                       [C[2] - a * _POLY_R3 / 2, C[2] - a * _POLY_R3 / 2, C[2]])

# Independent normalized signed distance (positive outside).
function _poly_distance(w, x, y)
    n = length(w.x)
    return maximum(1:n) do k
        l = k == n ? 1 : k + 1
        dx, dy = w.x[l] - w.x[k], w.y[l] - w.y[k]
        (dy * (x - w.x[k]) - dx * (y - w.y[k])) / hypot(dx, dy)
    end
end

# Eight invariant checks shared by every lowered geometry.
function _poly_checks(s, area)
    _, Nx, Ny = size(s.qcut)
    h = s.h
    xc(i) = (i - 0.5) * h
    # 1. sum of cell fluid areas equals the polygon area
    @test sum(s.area) ≈ area rtol=1e-12 atol=0
    # 2. closed fluid fragment in every cell: sum_f A_f n_f = 0
    closure = maximum(abs(s.aperture[1, i, j] - s.aperture[2, i, j] + s.wallvec[1, i, j]) +
                      abs(s.aperture[3, i, j] - s.aperture[4, i, j] + s.wallvec[2, i, j])
                      for i in 1:Nx, j in 1:Ny)
    @test closure <= 1e-12 * h
    # 3. closed wall: the length-normal vectors sum to zero
    @test norm(vec(sum(s.wallvec; dims=(2, 3))), Inf) <= 1e-12 * h
    # 4. exactly the fluid/solid links carry q, and q lies in (0,1]
    expected = falses(4, Nx, Ny)
    for j in 1:Ny, i in 1:Nx, d in 1:4
        s.tag[i, j] == FV_CELL_FLUID || continue
        ni, nj = i + (d == 1) - (d == 2), j + (d == 3) - (d == 4)
        1 <= ni <= Nx && 1 <= nj <= Ny && s.tag[ni, nj] == FV_CELL_SOLID && (expected[d, i, j] = true)
    end
    @test all((s.qcut .> 0) .== expected) && all(q -> 0 < q <= 1, s.qcut[expected])
    # 5. every cut point lies on the polygon boundary
    worst = 0.0
    for c in findall(expected)
        d, i, j = Tuple(c)
        ex, ey = (d == 1) - (d == 2), (d == 3) - (d == 4)
        q = s.qcut[d, i, j]
        worst = max(worst, abs(_poly_distance(s.wall, xc(i) + q * h * ex, xc(j) + q * h * ey)))
    end
    @test worst <= 1e-12 * h
    # 6. per-link closure: quadratic iff the opposite cell is fluid
    ghost_ok = all(CartesianIndices(s.ghost)) do c
        d, i, j = Tuple(c)
        expected[d, i, j] || return s.ghost[d, i, j] == 0
        oi, oj = i - (d == 1) + (d == 2), j - (d == 3) + (d == 4)
        fluid = 1 <= oi <= Nx && 1 <= oj <= Ny && s.tag[oi, oj] == FV_CELL_FLUID
        s.ghost[d, i, j] == (fluid ? 0x02 : 0x01)
    end
    @test ghost_ok
    # 7. isolated fluid cells are kept fluid and counted
    solid_or_out(a, b) = !(1 <= a <= Nx && 1 <= b <= Ny) || s.tag[a, b] == FV_CELL_SOLID
    lonely = [(i, j) for j in 1:Ny for i in 1:Nx if s.tag[i, j] == FV_CELL_FLUID &&
              solid_or_out(i + 1, j) && solid_or_out(i - 1, j) &&
              solid_or_out(i, j + 1) && solid_or_out(i, j - 1)]
    @test sort(s.isolated) == sort(lonely) && all(c -> s.tag[c...] == FV_CELL_FLUID, s.isolated)
    # 8. area fractions in [0,1], positive for every fluid centre
    @test all(a -> -1e-15 <= a <= h^2 * (1 + 1e-12), s.area) &&
          all(c -> s.area[c] > 0, findall(==(FV_CELL_FLUID), s.tag))
end

@testset "polygon wall: constructor and contract" begin
    w = FVConvexPolygonWall([0.0, 0.0, 1.0], [0.0, 1.0, 0.0])   # clockwise input
    twice = sum(w.x[k] * w.y[mod1(k + 1, 3)] - w.x[mod1(k + 1, 3)] * w.y[k] for k in 1:3)
    @test twice > 0
    @test FVConvexPolygonWall([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]).x == [0.0, 1.0, 0.0]
    @test_throws ArgumentError FVConvexPolygonWall([0.0, 1.0, 0.3, 0.0], [0.0, 0.0, 0.3, 1.0])
    @test_throws ArgumentError FVConvexPolygonWall([0.0, 1.0], [0.0, 1.0])
    star = [(cos(pi / 2 + 4pi * k / 5), sin(pi / 2 + 4pi * k / 5)) for k in 0:4]
    @test_throws ArgumentError FVConvexPolygonWall(star)
    @test_throws ArgumentError fv_immersed_polygon(16, 16, _poly_triangle((0.05, 0.3), 0.5); h=1 / 16)
end

@testset "polygon wall: triangle translations and 15 degree rotation" begin
    N, h, a = 24, 1 / 24, 0.5
    for rot in (0.0, deg2rad(15)), delta in (0.0, 0.25, 0.37, 0.5)
        w = _poly_triangle(((6.13 + delta) * h, (6.13 + delta) * h), a; rot)
        s = fv_immersed_polygon(N, N, w; h)
        @testset "rot=$(round(rad2deg(rot))) delta=$(delta)h" begin
            _poly_checks(s, _POLY_R3 * a^2 / 4)
        end
    end
end

@testset "polygon wall: epsilon cases" begin
    N, h, a = 16, 1 / 16, 0.5
    eps_ = 1e-7 * h
    area = _POLY_R3 * a^2 / 4
    ic, jc = 8, 12
    @testset "vertex on a cell centre, e=$(e/h)h" for e in (-eps_, 0.0, eps_)
        s = fv_immersed_polygon(N, N, _poly_apex(((ic - 0.5) * h, (jc - 0.5) * h + e), a); h)
        _poly_checks(s, area)
        r = (h + e) / (_POLY_R3 * h)   # half-width ratio one row below the apex
        if e <= 0
            @test s.tag[ic, jc] == FV_CELL_SOLID
            e == 0 ? (@test s.qcut[3, ic, jc-1] == 1.0) : (@test s.qcut[3, ic, jc-1] ≈ 1 + e / h atol=1e-12)
            @test s.qcut[1, ic, jc-1] ≈ r atol=1e-12
            @test s.qcut[2, ic, jc-1] ≈ r atol=1e-12
            @test s.ghost[3, ic, jc-1] == 0x02
            @test s.ghost[1, ic, jc-1] == 0x01 && s.ghost[2, ic, jc-1] == 0x01
        else
            @test s.tag[ic, jc] == FV_CELL_FLUID
            @test s.qcut[3, ic, jc-1] == 0
            @test s.qcut[3, ic, jc] ≈ e / h rtol=1e-6
            @test s.qcut[1, ic, jc] ≈ e / (_POLY_R3 * h) rtol=1e-6
            @test s.qcut[2, ic, jc] ≈ e / (_POLY_R3 * h) rtol=1e-6
            @test s.ghost[3, ic, jc] == 0x02
            @test s.ghost[1, ic, jc] == 0x01 && s.ghost[2, ic, jc] == 0x01
            @test (ic, jc) ∉ s.isolated
        end
    end
    @testset "vertex on a link midpoint, e=$(e/h)h" for e in (-eps_, 0.0, eps_)
        s = fv_immersed_polygon(N, N, _poly_apex(((ic - 0.5) * h, jc * h + e), a); h)
        _poly_checks(s, area)
        @test s.tag[ic, jc] == FV_CELL_FLUID
        @test s.tag[ic, jc+1] == FV_CELL_SOLID
        e == 0 ? (@test s.qcut[3, ic, jc] ≈ 0.5 atol=1e-14) : (@test s.qcut[3, ic, jc] ≈ 0.5 + e / h atol=1e-12)
        @test s.qcut[1, ic, jc] ≈ (0.5 + e / h) / _POLY_R3 atol=1e-12
        @test s.qcut[2, ic, jc] ≈ (0.5 + e / h) / _POLY_R3 atol=1e-12
        @test s.ghost[3, ic, jc] == 0x02
        @test count(>(0), s.qcut[:, ic, jc]) == 3   # one crossing on the vertex link
    end
    @testset "side on a centre line, e=$(e/h)h" for e in (-eps_, 0.0, eps_)
        jb = 4
        yb = (jb - 0.5) * h + e
        s = fv_immersed_polygon(N, N, _poly_triangle((4.21 * h, yb), a); h)
        _poly_checks(s, area)
        row = [i for i in 1:N if s.tag[i, jb] == FV_CELL_FLUID]
        if e < 0
            @test row == collect(5:12)
            @test all(i -> isapprox(s.qcut[4, i, jb], -e / h; rtol=1e-6), row)
        else
            above = [i for i in 1:N if s.qcut[4, i, jb+1] > 0]
            @test isempty(row) && !isempty(above)
            if e == 0
                @test all(i -> s.qcut[4, i, jb+1] == 1.0, above)
            else
                @test all(i -> isapprox(s.qcut[4, i, jb+1], 1 - e / h; atol=1e-12), above)
            end
        end
    end
end

@testset "polygon wall: solid/solid link crossed twice by a vertex" begin
    N, h, a = 16, 1 / 16, 0.5
    s = fv_immersed_polygon(N, N, _poly_apex((8h, 11.8h), a); h)
    _poly_checks(s, _POLY_R3 * a^2 / 4)
    @test (8, 12, 9, 12) in s.double_crossings
    @test s.tag[8, 12] == FV_CELL_SOLID
    @test s.tag[9, 12] == FV_CELL_SOLID
    @test s.qcut[1, 8, 12] == 0 && s.qcut[2, 9, 12] == 0
end

@testset "polygon wall: isolated one-cell region at a 60 degree corner" begin
    N, h, a = 16, 1 / 16, 0.5
    ic = jc = 12
    C = ((ic - 0.5) * h + 0.3h / sqrt(2), (jc - 0.5) * h + 0.3h / sqrt(2))
    c, sn = cos(-pi / 4), sin(-pi / 4)
    pts = ((-a / 2, -a * _POLY_R3 / 2), (a / 2, -a * _POLY_R3 / 2), (0.0, 0.0))
    w = FVConvexPolygonWall([C[1] + c * p[1] - sn * p[2] for p in pts],
                            [C[2] + sn * p[1] + c * p[2] for p in pts])
    s = fv_immersed_polygon(N, N, w; h)
    _poly_checks(s, _POLY_R3 * a^2 / 4)
    @test s.isolated == [(ic, jc)]
    @test s.tag[ic, jc] == FV_CELL_FLUID
    @test s.nregions == 2
    @test all(>(0), s.qcut[:, ic, jc])
    @test all(==(0x01), s.ghost[:, ic, jc])
end

@testset "polygon wall: report" begin
    N, h = 24, 1 / 24
    s = fv_immersed_polygon(N, N, _poly_triangle((6.13h, 6.13h), 0.5); h)
    r = fv_polygon_report(s)
    @info "polygon q histogram and linear links per corner" r.q_histogram r.linear_per_vertex r.qmin r.isolated r.double_crossings
    @test sum(r.q_histogram) == r.ncut == count(>(0), s.qcut)
    @test r.nlinear == count(==(0x01), s.ghost)
    @test length(r.linear_per_vertex) == 3
end
