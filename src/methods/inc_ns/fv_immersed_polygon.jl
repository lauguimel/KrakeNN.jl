# Closed convex polygon immersed wall with the fluid inside (2D section).
# Separate host-side lowering: the circle/annulus (fv_immersed_boundary) and
# profile/circle (fv_immersed_walls) paths are unchanged. The output uses the
# same qcut layout, qcut[d,i,j] with d = E,W,N,S, cell centres ((i-1/2)h,(j-1/2)h).
#
# Conventions (triangle-duct plan, step 1a):
# - a centre on the polygon boundary is solid, so q lies in (0,1] on every
#   active link (q = 1 when the solid centre is on the wall);
# - one crossing per fluid/solid link; a crossing at a vertex is counted once
#   (the exit parameter is the minimum over the sides);
# - solid/solid links crossed twice (a vertex poking through) are accepted
#   and carry no face; they are listed in `double_crossings`;
# - a link collinear with a side joins two boundary centres, hence is solid/solid;
# - closure per link: quadratic (ghost = 2) when the opposite cell O = P - e
#   is fluid, linear (ghost = 1) otherwise;
# - isolated fluid cells (no fluid 4-neighbour) are kept fluid and counted.

"""
    FVConvexPolygonWall(x, y)
    FVConvexPolygonWall(vertices)

Closed, strictly convex polygon with the fluid inside and the solid outside
(for example the section of a triangular duct). Vertices may be given in
either orientation; they are stored counter-clockwise. Collinear consecutive
vertices, repeated vertices and self-intersecting vertex orders are rejected.
Lower it with [`fv_immersed_polygon`](@ref).
"""
struct FVConvexPolygonWall{T}
    x::Vector{T}
    y::Vector{T}
    # Inner constructor only: every public construction goes through the
    # validating outer constructor below.
    FVConvexPolygonWall{T}(x::Vector{T}, y::Vector{T}) where {T} = new{T}(x, y)
end

function FVConvexPolygonWall(x::AbstractVector, y::AbstractVector)
    n = length(x)
    n == length(y) && n >= 3 ||
        throw(ArgumentError("convex polygon wall needs at least three (x, y) vertices"))
    T = float(promote_type(eltype(x), eltype(y)))
    px, py = T.(collect(x)), T.(collect(y))
    all(v -> isfinite(_fv_ib_primal(v)), px) && all(v -> isfinite(_fv_ib_primal(v)), py) ||
        throw(ArgumentError("convex polygon vertices must be finite"))
    twice_area = sum(px[k] * py[mod1(k + 1, n)] - px[mod1(k + 1, n)] * py[k] for k in 1:n)
    _fv_ib_primal(twice_area) < 0 && (reverse!(px); reverse!(py))
    turning = 0.0
    for k in 1:n
        a, b, c = k, mod1(k + 1, n), mod1(k + 2, n)
        ux, uy = _fv_ib_primal(px[b] - px[a]), _fv_ib_primal(py[b] - py[a])
        vx, vy = _fv_ib_primal(px[c] - px[b]), _fv_ib_primal(py[c] - py[b])
        cross = ux * vy - uy * vx
        cross > 0 || throw(ArgumentError("polygon wall must be strictly convex (vertex $b)"))
        turning += atan(cross, ux * vx + uy * vy)
    end
    # All left turns but a total turning of 4pi, 6pi... is a star, not a convex polygon.
    abs(turning - 2pi) < 1e-6 || throw(ArgumentError("polygon wall vertices must not self-intersect"))
    return FVConvexPolygonWall{T}(px, py)
end
FVConvexPolygonWall(vertices) =
    FVConvexPolygonWall([v[1] for v in vertices], [v[2] for v in vertices])

"""
    FVPolygonSection2D

Lowered convex polygon section, produced by [`fv_immersed_polygon`](@ref).

- `qcut[d,i,j]` (d = E,W,N,S): wall distance from the fluid centre along the
  link, in units of h, in (0,1]; zero on uncut links (same layout as
  [`FVImmersedBoundary2D`](@ref)).
- `ghost[d,i,j]`: per-link closure, 2 = quadratic (opposite cell fluid),
  1 = linear (opposite cell solid), 0 = uncut.
- `tag`: `FV_CELL_FLUID` / `FV_CELL_SOLID`.
- `area[i,j]`: fluid area of the cell (absolute, h^2 for a full cell).
- `aperture[d,i,j]`: fluid length of face d of the cell (absolute).
- `wallvec[:,i,j]`: sum of wall length times outward (fluid to solid) unit
  normal inside the cell. For every cell
  `aperture[E]-aperture[W]+wallvec[1] = 0` and
  `aperture[N]-aperture[S]+wallvec[2] = 0` (closed fluid fragment).
- `region[i,j]`: 4-connected fluid region label (0 for solid), `nregions`.
- `isolated`: fluid cells without fluid neighbour (one-cell regions).
- `double_crossings`: solid/solid links `(i,j,ni,nj)` crossed by the polygon.
"""
struct FVPolygonSection2D{T,W}
    wall::W
    h::T
    qcut::Array{T,3}
    ghost::Array{UInt8,3}
    tag::Matrix{UInt8}
    area::Matrix{T}
    aperture::Array{T,3}
    wallvec::Array{T,3}
    region::Matrix{Int32}
    nregions::Int
    isolated::Vector{NTuple{2,Int}}
    double_crossings::Vector{NTuple{4,Int}}
end

# Side k from vertex k to vertex k+1: (ax, ay, dx, dy). The signed function
# s = dy(x-ax) - dx(y-ay) is positive outside (counter-clockwise polygon). It
# is exactly zero at both end vertices, so a centre placed on a vertex is solid.
@inline function _fv_poly_side(w::FVConvexPolygonWall, k)
    l = k == length(w.x) ? 1 : k + 1
    return (w.x[k], w.y[k], w.x[l] - w.x[k], w.y[l] - w.y[k])
end
@inline _fv_poly_s(side, x, y) = side[4] * (x - side[1]) - side[3] * (y - side[2])

function _fv_poly_solid(w::FVConvexPolygonWall, x, y)
    for k in eachindex(w.x)
        _fv_ib_primal(_fv_poly_s(_fv_poly_side(w, k), x, y)) >= 0 && return true
    end
    return false
end

# Exit parameter t in (0,1] of the segment from a fluid point F to a solid
# point S: the first side whose function becomes >= 0. Taking the minimum
# over sides counts a crossing at a vertex once.
function _fv_poly_exit(w::FVConvexPolygonWall, xf, yf, xs, ys)
    t = nothing
    for k in eachindex(w.x)
        side = _fv_poly_side(w, k)
        a, b = _fv_poly_s(side, xf, yf), _fv_poly_s(side, xs, ys)
        _fv_ib_primal(b) >= 0 || continue
        tk = a / (a - b)
        (t === nothing || _fv_ib_primal(tk) < _fv_ib_primal(t)) && (t = tk)
    end
    return t
end

# Parameter interval of the segment P0 -> P1 strictly inside the polygon,
# returned as the open length fraction (zero when the segment only touches
# the boundary or lies on a side).
function _fv_poly_open_fraction(w::FVConvexPolygonWall, x0, y0, x1, y1)
    lo, hi = zero(x0 + w.x[1]), one(x0 + w.x[1])
    for k in eachindex(w.x)
        side = _fv_poly_side(w, k)
        a, b = _fv_poly_s(side, x0, y0), _fv_poly_s(side, x1, y1)
        pa, pb = _fv_ib_primal(a), _fv_ib_primal(b)
        if pa >= 0 && pb >= 0
            return zero(lo)
        elseif pa >= 0
            r = a / (a - b)
            _fv_ib_primal(r) > _fv_ib_primal(lo) && (lo = r)
        elseif pb >= 0
            r = a / (a - b)
            _fv_ib_primal(r) < _fv_ib_primal(hi) && (hi = r)
        end
    end
    return _fv_ib_primal(hi) > _fv_ib_primal(lo) ? hi - lo : zero(lo)
end

# Fraction of side k inside the closed cell [x0,x1]x[y0,y1] (Liang-Barsky).
# A side lying on a cell face line belongs to the cell on its fluid side only.
function _fv_poly_side_fraction(side, x0, y0, x1, y1)
    ax, ay, dx, dy = side
    pdx, pdy = _fv_ib_primal(dx), _fv_ib_primal(dy)
    z = zero(ax + x0)
    if pdx == 0 && (_fv_ib_primal(ax) == _fv_ib_primal(x0) || _fv_ib_primal(ax) == _fv_ib_primal(x1))
        (_fv_ib_primal(ax) == _fv_ib_primal(x0) ? pdy < 0 : pdy > 0) || return z
    end
    if pdy == 0 && (_fv_ib_primal(ay) == _fv_ib_primal(y0) || _fv_ib_primal(ay) == _fv_ib_primal(y1))
        (_fv_ib_primal(ay) == _fv_ib_primal(y0) ? pdx > 0 : pdx < 0) || return z
    end
    lo, hi = z, one(z)
    for (p, q) in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay))
        pp = _fv_ib_primal(p)
        if pp == 0
            _fv_ib_primal(q) < 0 && return z
        else
            r = q / p
            if pp < 0
                _fv_ib_primal(r) > _fv_ib_primal(lo) && (lo = r)
            else
                _fv_ib_primal(r) < _fv_ib_primal(hi) && (hi = r)
            end
        end
    end
    return _fv_ib_primal(hi) > _fv_ib_primal(lo) ? hi - lo : z
end

# Sutherland-Hodgman clip of a convex vertex list by x <= v / x >= v (axis 1)
# or y <= v / y >= v (axis 2). Clipped points carry the exact line value.
function _fv_poly_clip(px, py, axis, value, below)
    qx, qy = similar(px, 0), similar(py, 0)
    n = length(px)
    inside(x, y) = (c = _fv_ib_primal(axis == 1 ? x : y);
                    below ? c <= _fv_ib_primal(value) : c >= _fv_ib_primal(value))
    for k in 1:n
        l = k == n ? 1 : k + 1
        ax, ay, bx, by = px[k], py[k], px[l], py[l]
        ina, inb = inside(ax, ay), inside(bx, by)
        ina && (push!(qx, ax); push!(qy, ay))
        if ina != inb
            if axis == 1
                t = (value - ax) / (bx - ax)
                push!(qx, oftype(ax, value)); push!(qy, ay + t * (by - ay))
            else
                t = (value - ay) / (by - ay)
                push!(qx, ax + t * (bx - ax)); push!(qy, oftype(ay, value))
            end
        end
    end
    return qx, qy
end

function _fv_poly_cell_area(w::FVConvexPolygonWall, x0, y0, x1, y1)
    px, py = copy(w.x), copy(w.y)
    for (axis, value, below) in ((1, x0, false), (1, x1, true), (2, y0, false), (2, y1, true))
        px, py = _fv_poly_clip(px, py, axis, value, below)
        length(px) < 3 && return zero(x0 + w.x[1])
    end
    n = length(px)
    twice = zero(x0 + w.x[1])
    for k in 1:n
        l = k == n ? 1 : k + 1
        twice += (px[k] - x0) * (py[l] - y0) - (px[l] - x0) * (py[k] - y0)
    end
    return twice / 2
end

function _fv_poly_resolution(w::FVConvexPolygonWall, h, Nx, Ny)
    Lx, Ly = Nx * h, Ny * h
    for k in eachindex(w.x)
        x, y = w.x[k], w.y[k]
        gap = min(x, Lx - x, y, Ly - y)
        _fv_ib_primal(gap - h) >= 0 ||
            _fv_ib_error("polygon vertex $k/domain gap must be >= h",
                         (clamp(round(Int, _fv_ib_primal(x / h + 1//2)), 1, Nx),
                          clamp(round(Int, _fv_ib_primal(y / h + 1//2)), 1, Ny)))
    end
end

"""
    fv_immersed_polygon(Nx, Ny, wall::FVConvexPolygonWall; h=1.0) -> FVPolygonSection2D

Lower a closed convex polygon (fluid inside) on cell centres
`((i-1/2)h,(j-1/2)h)`: fluid/solid tags, `qcut` in the layout of
[`FVImmersedBoundary2D`](@ref), the per-link closure (quadratic when the
opposite cell is fluid, linear otherwise), cell fluid areas, face apertures,
wall length-normal vectors, fluid regions, isolated cells and solid/solid links
crossed twice. See [`FVPolygonSection2D`](@ref).

Conventions: a centre on the boundary is solid (q = 1 on the link from its
fluid neighbour); a crossing at a vertex is counted once; a link collinear
with a side is solid/solid. Contract: every vertex keeps >= h from the domain
sides, so fluid centres stay off the first and last rows and columns and
every cut face and its opposite cell lie inside the domain. No
transversality threshold is applied: the directional ghost does not use the
wall normal. No small-q regularisation is applied. The wall velocity is zero.

The 2D residual applies one closure to every cut;
`fv_immersed_boundary(section)` therefore accepts only sections whose cuts are
all quadratic.
"""
function fv_immersed_polygon(Nx::Int, Ny::Int, wall::FVConvexPolygonWall; h=1.0)
    Nx > 0 && Ny > 0 || throw(ArgumentError("immersed grid dimensions must be positive"))
    isfinite(_fv_ib_primal(h)) && _fv_ib_primal(h) > 0 ||
        throw(ArgumentError("immersed h must be finite and positive"))
    T = promote_type(typeof(float(h)), eltype(wall.x))
    hh = T(h)
    _fv_poly_resolution(wall, hh, Nx, Ny)
    xc(i) = (i - 1//2) * hh
    tag = fill(FV_CELL_FLUID, Nx, Ny)
    for j in 1:Ny, i in 1:Nx
        _fv_poly_solid(wall, xc(i), xc(j)) && (tag[i, j] = FV_CELL_SOLID)
    end
    qcut = zeros(T, 4, Nx, Ny)
    ghost = zeros(UInt8, 4, Nx, Ny)
    double = NTuple{4,Int}[]
    for j in 1:Ny, i in 1:Nx, axis in 1:2
        ex, ey = axis == 1 ? (1, 0) : (0, 1)
        ni, nj = i + ex, j + ey
        ni <= Nx && nj <= Ny || continue
        if tag[i, j] == tag[ni, nj]
            tag[i, j] == FV_CELL_SOLID || continue
            _fv_ib_primal(_fv_poly_open_fraction(wall, xc(i), xc(j), xc(ni), xc(nj))) > 0 &&
                push!(double, (i, j, ni, nj))
            continue
        end
        forward = tag[i, j] == FV_CELL_FLUID
        ip, jp = forward ? (i, j) : (ni, nj)
        si, sj = forward ? (ni, nj) : (i, j)
        q = _fv_poly_exit(wall, xc(ip), xc(jp), xc(si), xc(sj))
        q === nothing && _fv_ib_error("fluid/solid link without wall crossing", (ip, jp), (si, sj))
        0 < _fv_ib_primal(q) <= 1 || _fv_ib_error("cut fraction must lie in (0,1]", (ip, jp))
        d = axis == 1 ? (forward ? 1 : 2) : (forward ? 3 : 4)
        qcut[d, ip, jp] = q
        oi, oj = 2ip - si, 2jp - sj
        quadratic = 1 <= oi <= Nx && 1 <= oj <= Ny && tag[oi, oj] == FV_CELL_FLUID
        ghost[d, ip, jp] = quadratic ? 0x02 : 0x01
    end
    # cell fluid areas, face apertures and wall length-normal vectors
    area = zeros(T, Nx, Ny)
    aperture = zeros(T, 4, Nx, Ny)
    wallvec = zeros(T, 2, Nx, Ny)
    bx0, bx1 = extrema(_fv_ib_primal.(wall.x))
    by0, by1 = extrema(_fv_ib_primal.(wall.y))
    for j in 1:Ny, i in 1:Nx
        x0, x1, y0, y1 = (i - 1) * hh, i * hh, (j - 1) * hh, j * hh
        (_fv_ib_primal(x1) < bx0 || _fv_ib_primal(x0) > bx1 ||
         _fv_ib_primal(y1) < by0 || _fv_ib_primal(y0) > by1) && continue
        area[i, j] = _fv_poly_cell_area(wall, x0, y0, x1, y1)
        aperture[1, i, j] = hh * _fv_poly_open_fraction(wall, x1, y0, x1, y1)
        aperture[2, i, j] = hh * _fv_poly_open_fraction(wall, x0, y0, x0, y1)
        aperture[3, i, j] = hh * _fv_poly_open_fraction(wall, x0, y1, x1, y1)
        aperture[4, i, j] = hh * _fv_poly_open_fraction(wall, x0, y0, x1, y0)
        for k in eachindex(wall.x)
            side = _fv_poly_side(wall, k)
            f = _fv_poly_side_fraction(side, x0, y0, x1, y1)
            # outward normal times length: (dy, -dx)
            wallvec[1, i, j] += f * side[4]
            wallvec[2, i, j] -= f * side[3]
        end
    end
    # fluid regions (4-connected) and isolated cells
    region = zeros(Int32, Nx, Ny)
    sizes = Int[]
    stack = NTuple{2,Int}[]
    for j0 in 1:Ny, i0 in 1:Nx
        (tag[i0, j0] == FV_CELL_FLUID && region[i0, j0] == 0) || continue
        push!(sizes, 0)
        label = Int32(length(sizes))
        region[i0, j0] = label
        push!(stack, (i0, j0))
        while !isempty(stack)
            i, j = pop!(stack)
            sizes[end] += 1
            for (di, dj) in ((1, 0), (-1, 0), (0, 1), (0, -1))
                ii, jj = i + di, j + dj
                1 <= ii <= Nx && 1 <= jj <= Ny || continue
                tag[ii, jj] == FV_CELL_FLUID && region[ii, jj] == 0 || continue
                region[ii, jj] = label
                push!(stack, (ii, jj))
            end
        end
    end
    isolated = NTuple{2,Int}[(i, j) for j in 1:Ny for i in 1:Nx
                             if region[i, j] != 0 && sizes[region[i, j]] == 1]
    return FVPolygonSection2D(wall, hh, qcut, ghost, tag, area, aperture, wallvec,
                              region, length(sizes), isolated, double)
end

"""
    fv_immersed_boundary(section::FVPolygonSection2D; mass=:M3, pressure=:linear)

Lowered [`FVImmersedBoundary2D`](@ref) (zero wall velocity, quadratic closure)
for a polygon section whose cuts are all quadratic. The 2D residual applies one
closure to every cut and reads the opposite cell; a section with a linear link
(opposite cell solid, e.g. near a sharp corner or an isolated cell) is rejected
with the affected cells. M3 needs `wall_flux=0` in [`fv_steady_problem`](@ref).
"""
function fv_immersed_boundary(s::FVPolygonSection2D; mass=:M3, pressure=:linear)
    _, Nx, Ny = size(s.qcut)
    bad = NTuple{2,Int}[(i, j) for j in 1:Ny for i in 1:Nx if any(d -> s.ghost[d, i, j] == 0x01, 1:4)]
    isempty(bad) || _fv_ib_error("linear (opposite-cell solid) links need a per-link closure, " *
                                 "which the 2D residual does not provide; $(length(bad)) cells",
                                 bad[1:min(end, 4)]...)
    wvel = zeros(eltype(s.qcut), 2, 4, Nx, Ny)
    return FVImmersedBoundary2D(copy(s.qcut), wvel, copy(s.tag), s.h,
                                FVImmersedClosure(:quadratic; mass, pressure))
end

"""
    fv_polygon_report(section; bins=10)

Diagnostics of a lowered polygon section: histogram of the cut fractions q
over `bins` equal bins of (0,1], number of cuts, smallest q, number of linear
links attributed to the nearest polygon vertex (one entry per vertex, in the
stored counter-clockwise order), isolated cells, regions and solid/solid
links crossed twice.
"""
function fv_polygon_report(s::FVPolygonSection2D; bins::Int=10)
    bins > 0 || throw(ArgumentError("bins must be positive"))
    _, Nx, Ny = size(s.qcut)
    w = s.wall
    hist = zeros(Int, bins)
    linear = zeros(Int, length(w.x))
    qmin = Inf
    ncut = 0
    for j in 1:Ny, i in 1:Nx, d in 1:4
        q = _fv_ib_primal(s.qcut[d, i, j])
        q > 0 || continue
        ncut += 1
        qmin = min(qmin, q)
        hist[clamp(ceil(Int, q * bins), 1, bins)] += 1
        if s.ghost[d, i, j] == 0x01
            ex, ey = (d == 1) - (d == 2), (d == 3) - (d == 4)
            x = (i - 0.5 + q * ex) * _fv_ib_primal(s.h)
            y = (j - 0.5 + q * ey) * _fv_ib_primal(s.h)
            k = argmin([hypot(x - _fv_ib_primal(w.x[l]), y - _fv_ib_primal(w.y[l])) for l in eachindex(w.x)])
            linear[k] += 1
        end
    end
    edges = collect(range(0.0, 1.0; length=bins + 1))
    return (; ncut, qmin, q_edges=edges, q_histogram=hist, linear_per_vertex=linear,
            nlinear=sum(linear), isolated=length(s.isolated), nregions=s.nregions,
            double_crossings=length(s.double_crossings))
end
