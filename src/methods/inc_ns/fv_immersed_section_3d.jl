# Extruded immersed polygon section for the steady 3D FV residual
# (triangle-duct plan, step 2). A 2D convex polygon section
# (fv_immersed_polygon, cross-section plane (y, z)) is extruded along the
# periodic x axis: the duct wall is every link between a fluid cell and a
# solid cell of the section, crossed at the wall fraction q.
#
# Mapping: section cell (i2, j2) = 3D cross-section cell (j, k); section
# direction e = E, W, N, S (1..4) = 3D direction d = e + 2 (N, S, T, B), so
# qcut[e, j, k], ghost[e, j, k] and face_pair[e, j, k] are the section arrays
# themselves, shared by every x slab.
#
# Wall face of fluid cell P in direction d, opposite cell O = P - e_d:
#   ghost velocity (zero wall velocity), per link: quadratic through O when O
#   is fluid (ghost code 2), linear through P otherwise (code 1), formula
#   _fv_ghost_value of the 2D residual;
#   face value (uP + uG)/2, normal difference (uG - uP)/h;
#   tangential gradient gP + (gP - gO)/2 (quadratic) or gP (linear);
#   given viscosity nuP + (nuP - nuO)/2 (quadratic) or nuP (linear), then the
#   unchanged 9-component hooks _fv_wall_nu3 / _fv3_wall_stress (eta, Psi2);
#   pressure pP + (pP - pO)/2 (closure pressure = linear, quadratic links) or
#   pP (zero gradient: pressure = zero_gradient, or a linear link whose O is
#   solid);
#   mass flux h^2 sx (uP + uG)/2 (M1), zero (M2), or the M1 flux minus
#   h^2 lambda_pair (M3: one lambda per (solid body, fluid region) pair,
#   affine pair row -Q - A lambda + sum h^2 sx u_f with Q = 0, A = h^2 nfaces).
# Non-immersed problems never reach this file: the 3D kernel of
# fv_steady_residual_3d.jl is unchanged. No energy, conformation, mean-flow
# unknown or adjoint with an immersed section (the adjoint refuses in
# fv_adjoint_3d.jl); the axial flow is driven by a fixed force, see
# fv_force_secant.

"""
    FVImmersedSection3D

Extruded immersed polygon section of a 3D duct (periodic x axis, cross-section
`(y, z)`), built by [`fv_immersed_section_3d`](@ref) and lowered (M3 pairs) by
[`fv_steady_problem`](@ref)`(Nx, Ny, Nz; immersed = ...)`.

- `qcut[e, j, k]` (`e` = N, S, T, B, i.e. 3D direction `e + 2`): wall
  fraction in `(0, 1]` on the link from fluid cell `(·, j, k)`, zero if uncut.
- `ghost[e, j, k]` (`UInt8`): per-link closure, 2 = quadratic (opposite cell
  fluid), 1 = linear (opposite cell solid), 0 = uncut.
- `face_pair[e, j, k]` (`Int32`): M3 pair of the link (0 before lowering or
  without M3).
- `closure`: [`FVImmersedClosure`](@ref); its `mass` (`:M1`, `:M2`, `:M3`) and
  `pressure` (`:linear`, `:zero_gradient`) codes are used, the per-link
  `ghost` array replaces its global ghost code.
- `h`: section spacing; `tag` (`Ny × Nz`), `area` (`Ny × Nz`, fluid area of
  each cell, absolute): host copies of the section, for lowering and for
  [`fv_immersed_mean_velocity`](@ref).
- `flow`: host table of the fragment flow-rate reconstruction used by
  [`fv_immersed_mean_velocity`](@ref): one entry per section cell with a fluid
  fragment, `(A, j, k, w)` = fragment area, reference fluid cell and weight,
  and `total`, the fluid area of the section.
- `mass`: `nothing`, or the lowered `FVImmersedMass` (faces packed as
  `(d, i, j, k)` columns over every x slab).

The wall velocity is zero.
"""
struct FVImmersedSection3D{Q<:AbstractArray,G<:AbstractArray,P<:AbstractArray,H,TG,AR,F,M}
    qcut::Q
    ghost::G
    face_pair::P
    closure::FVImmersedClosure
    h::H
    tag::TG
    area::AR
    flow::F
    mass::M
end

const _FVImmersedProblem3D = FVSteadyProblem3D{<:FVGrid3D,<:Any,<:Any,<:Any,<:Any,<:Any,
                                               <:FVImmersedSection3D,Nothing,Nothing,Nothing}
const _FVImmersedLawProblem3D = FVSteadyProblem3D{<:FVGrid3D,<:Any,<:Any,<:Any,<:Any,<:FVLawViscosity,
                                                  <:FVImmersedSection3D,Nothing,Nothing,Nothing}

_fv3_adapt_section(to, s::FVImmersedSection3D) =
    FVImmersedSection3D(to(s.qcut), to(s.ghost), to(s.face_pair), s.closure, s.h, s.tag, s.area,
                        s.flow, _fv_adapt_mass(to, s.mass))

# ------------------------------------------------------------ fragment table
# Inward distance to the nearest side of the counter-clockwise convex polygon
# w (positive inside).
function _fv3_wall_distance(w::FVConvexPolygonWall, x, y)
    n = length(w.x)
    d = Inf
    for k in 1:n
        l = k == n ? 1 : k + 1
        dx, dy = w.x[l] - w.x[k], w.y[l] - w.y[k]
        d = min(d, (dx * (y - w.y[k]) - dy * (x - w.x[k])) / hypot(dx, dy))
    end
    return d
end

# Area and centroid of the part of the square [x0, x0+h] x [y0, y0+h] inside
# w (Sutherland-Hodgman clipping by each side half-plane).
function _fv3_fragment(w::FVConvexPolygonWall, x0, y0, h)
    P = [(x0, y0), (x0 + h, y0), (x0 + h, y0 + h), (x0, y0 + h)]
    n = length(w.x)
    for k in 1:n
        isempty(P) && break
        l = k == n ? 1 : k + 1
        ax, ay, dx, dy = w.x[k], w.y[k], w.x[l] - w.x[k], w.y[l] - w.y[k]
        out = NTuple{2,Float64}[]
        for m in eachindex(P)
            a, b = P[m], P[m == length(P) ? 1 : m + 1]
            fa = dx * (a[2] - ay) - dy * (a[1] - ax)
            fb = dx * (b[2] - ay) - dy * (b[1] - ax)
            fa >= 0 && push!(out, a)
            if (fa >= 0) != (fb >= 0)
                t = fa / (fa - fb)
                push!(out, (a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])))
            end
        end
        P = out
    end
    length(P) < 3 && return 0.0, 0.0, 0.0
    A = 0.0
    cx = 0.0
    cy = 0.0
    for m in eachindex(P)
        a, b = P[m], P[m == length(P) ? 1 : m + 1]
        c = a[1] * b[2] - b[1] * a[2]
        A += c
        cx += (a[1] + b[1]) * c
        cy += (a[2] + b[2]) * c
    end
    A /= 2
    A > 0 || return 0.0, 0.0, 0.0
    return A, cx / (6A), cy / (6A)
end

# Fragment flow-rate table of a polygon section: for every section cell with
# a fluid fragment, (A, j, k, w) such that the fragment integral of u is
# A w u[j, k]. Uncut fluid cells: their own centre value (w = 1). Elsewhere
# u(x_f) = u_r d(x_f) / d(x_r), x_f the fragment centroid, d the distance to
# the wall and r the fluid centre of the 3 x 3 block farthest from the wall
# (u ~ tau d near a straight wall and u = 0 on it; no ghost value). Fragments
# without a fluid centre nearby (only in a polygon tip) contribute u = 0 but
# keep their area in `total`, the fluid area of the section.
function _fv3_fragment_table(s::FVPolygonSection2D)
    w, h = s.wall, Float64(_fv_ib_primal(s.h))
    _, Ny, Nz = size(s.qcut)
    total = 0.0
    A = Float64[]
    J = Int[]
    K = Int[]
    W = Float64[]
    for k in 1:Nz, j in 1:Ny
        Af, xf, yf = _fv3_fragment(w, (j - 1) * h, (k - 1) * h, h)
        Af > 0 || continue
        total += Af
        if s.tag[j, k] != FV_CELL_SOLID && all(e -> iszero(_fv_ib_primal(s.qcut[e, j, k])), 1:4)
            push!(A, Af); push!(J, j); push!(K, k); push!(W, 1.0)
            continue
        end
        best = 0.0
        jr = 0
        kr = 0
        for kk in max(1, k - 1):min(Nz, k + 1), jj in max(1, j - 1):min(Ny, j + 1)
            s.tag[jj, kk] == FV_CELL_SOLID && continue
            d = _fv3_wall_distance(w, (jj - 0.5) * h, (kk - 0.5) * h)
            if d > best
                best = d
                jr = jj
                kr = kk
            end
        end
        best > 0 || continue
        push!(A, Af); push!(J, jr); push!(K, kr)
        push!(W, max(_fv3_wall_distance(w, xf, yf), 0.0) / best)
    end
    return (; A, j = J, k = K, w = W, total)
end

"""
    fv_immersed_section_3d(section::FVPolygonSection2D; mass = :M3, pressure = :linear)
        -> FVImmersedSection3D

Extrude a lowered convex polygon section ([`fv_immersed_polygon`](@ref),
section plane = 3D `(y, z)`) into an immersed duct wall for the 3D residual,
keeping the per-link closure of the section (quadratic when the opposite cell
is fluid, linear otherwise). Pass the result (or the section itself, with
these defaults) as `immersed` to [`fv_steady_problem`](@ref)`(Nx, Ny, Nz; ...)`
with periodic `W`/`E` sides, `Ny × Nz` equal to the section grid and the
section spacing `h`. `mass = :M3` (default) adds one compatibility unknown per
(solid body, fluid region) pair with zero wall flux. Checks the section
contract: no fluid cell on the cross-section border, a cut fraction in
`(0, 1]` on exactly the fluid/solid links, and a fluid opposite cell on every
quadratic link.
"""
function fv_immersed_section_3d(s::FVPolygonSection2D; mass = :M3, pressure = :linear)
    closure = FVImmersedClosure(:quadratic; mass, pressure)
    _, Ny, Nz = size(s.qcut)
    for k in 1:Nz, j in 1:Ny
        s.tag[j, k] == FV_CELL_SOLID && continue
        (j == 1 || j == Ny || k == 1 || k == Nz) &&
            _fv_ib_error("fluid cell on the cross-section border", (j, k))
        for e in 1:4
            sj, sk = j + (e == 1) - (e == 2), k + (e == 3) - (e == 4)
            q, gh = s.qcut[e, j, k], s.ghost[e, j, k]
            if s.tag[sj, sk] == FV_CELL_SOLID
                0 < _fv_ib_primal(q) <= 1 && (gh == 0x01 || gh == 0x02) ||
                    _fv_ib_error("wall link needs a cut fraction in (0,1] and a ghost code", (j, k), (sj, sk))
                if gh == 0x02
                    oj, ok = 2j - sj, 2k - sk
                    1 <= oj <= Ny && 1 <= ok <= Nz && s.tag[oj, ok] != FV_CELL_SOLID ||
                        _fv_ib_error("quadratic link needs a fluid opposite cell", (j, k), (oj, ok))
                end
            else
                iszero(_fv_ib_primal(q)) && gh == 0x00 ||
                    _fv_ib_error("fluid/fluid link carries a wall cut", (j, k), (sj, sk))
            end
        end
    end
    return FVImmersedSection3D(copy(s.qcut), copy(s.ghost), zeros(Int32, 4, Ny, Nz), closure, s.h,
                               copy(s.tag), copy(s.area), _fv3_fragment_table(s), nothing)
end

# 4-connected components of the solid (solid = true) or fluid cells of a
# section tag, no periodic wrap (scan k outer, j inner).
function _fv3_section_components(tag::AbstractMatrix, solid::Bool)
    Ny, Nz = size(tag)
    labels = zeros(Int32, Ny, Nz)
    stack = NTuple{2,Int}[]
    n = 0
    for k0 in 1:Nz, j0 in 1:Ny
        ((tag[j0, k0] == FV_CELL_SOLID) == solid && labels[j0, k0] == 0) || continue
        n += 1
        labels[j0, k0] = n
        push!(stack, (j0, k0))
        while !isempty(stack)
            j, k = pop!(stack)
            for (dj, dk) in ((1, 0), (-1, 0), (0, 1), (0, -1))
                jj, kk = j + dj, k + dk
                1 <= jj <= Ny && 1 <= kk <= Nz || continue
                ((tag[jj, kk] == FV_CELL_SOLID) == solid && labels[jj, kk] == 0) || continue
                labels[jj, kk] = n
                push!(stack, (jj, kk))
            end
        end
    end
    return labels
end

# M3 lowering on the grid: pairs (solid body, fluid region) discovered k outer,
# j inner, e = 1:4 (the 2D order, for the 3D/2D guard), faces over every x
# slab, affine pair rows with the per-link closure coefficients.
function _fv3_lower_section(s::FVImmersedSection3D, g::FVGrid3D)
    s.closure.mass == 0x03 || return FVImmersedSection3D(s.qcut, s.ghost, zeros(Int32, size(s.qcut)),
                                                          s.closure, s.h, s.tag, s.area, s.flow, nothing)
    Nx, Ny, Nz = g.Nx, g.Ny, g.Nz
    bodies = _fv3_section_components(s.tag, true)
    regions = _fv3_section_components(s.tag, false)
    pairmap = zeros(Int32, 4, Ny, Nz)
    pairs = NTuple{2,Int32}[]
    faces = Vector{NTuple{4,Int}}[]
    for k in 1:Nz, j in 1:Ny
        s.tag[j, k] == FV_CELL_SOLID && continue
        for e in 1:4
            s.ghost[e, j, k] == 0x00 && continue
            sj, sk = j + (e == 1) - (e == 2), k + (e == 3) - (e == 4)
            key = (bodies[sj, sk], regions[j, k])
            p = findfirst(==(key), pairs)
            if p === nothing
                push!(pairs, key); push!(faces, NTuple{4,Int}[]); p = length(pairs)
            end
            pairmap[e, j, k] = p
            for i in 1:Nx
                push!(faces[p], (e + 2, i, j, k))
            end
        end
    end
    np = length(pairs)
    T = promote_type(eltype(s.qcut), typeof(g.h))
    h2 = T(g.h) * T(g.h)
    A = T[length(f) * h2 for f in faces]
    nlocal = fv_nunknowns(g)
    faceptr = Int32[1]; flat = NTuple{4,Int}[]
    rowptr = Int32[1]; rowcol = Int32[]; rowval = T[]
    for p in 1:np
        append!(flat, faces[p]); push!(faceptr, length(flat) + 1)
        coef = Dict{Int,T}()
        for (d, i, j, k) in faces[p]
            e = d - 2
            q = T(s.qcut[e, j, k])
            scale = h2 * _fv3_sign(d) / 2
            comp = e <= 2 ? 2 : 3
            cP = s.ghost[e, j, k] == 0x01 ? 2 - inv(q) : 3 - 2 * inv(q)
            r = fv_index(g, i, j, k, comp)
            coef[r] = get(coef, r, zero(T)) + scale * cP
            if s.ghost[e, j, k] == 0x02
                oi, oj, ok = _fv3_step(i, j, k, isodd(d) ? d + 1 : d - 1)
                r = fv_index(g, oi, oj, ok, comp)
                coef[r] = get(coef, r, zero(T)) + scale * (1 - q) / (1 + q)
            end
        end
        coef[nlocal + p] = -A[p]
        for c in sort!(collect(keys(coef)))
            push!(rowcol, c); push!(rowval, coef[c])
        end
        push!(rowptr, length(rowcol) + 1)
    end
    packed = zeros(Int32, 4, length(flat))
    for (l, f) in enumerate(flat)
        packed[:, l] .= f
    end
    m = FVImmersedMass(pairmap, Int32[p[1] for p in pairs], Int32[p[2] for p in pairs],
                       zeros(T, np), A, zeros(T, np), fill(false, np),
                       faceptr, packed, rowptr, rowcol, rowval)
    return FVImmersedSection3D(s.qcut, s.ghost, pairmap, s.closure, s.h, s.tag, s.area, s.flow, m)
end

# Builder branch of fv_steady_problem(Nx, Ny, Nz; immersed = ...).
function _fv3_immersed_steady_problem(Nx, Ny, Nz, immersed; h, bc, solid, energy, conformation,
                                      u_mean_target, kwargs...)
    sec = immersed isa FVPolygonSection2D ? fv_immersed_section_3d(immersed) : immersed
    sec isa FVImmersedSection3D ||
        throw(ArgumentError("3D immersed walls take an FVImmersedSection3D or an FVPolygonSection2D"))
    solid === nothing || throw(ArgumentError("an immersed section defines the solid cells; omit solid"))
    energy === nothing || throw(ArgumentError("energy is not available with an immersed 3D section"))
    conformation === nothing ||
        throw(ArgumentError("conformation is not available with an immersed 3D section"))
    u_mean_target === nothing ||
        throw(ArgumentError("an immersed 3D section uses a fixed axial force (see fv_force_secant), " *
                            "not u_mean_target"))
    _fv_bc_code(bc.W) == FV_BC_PERIODIC && _fv_bc_code(bc.E) == FV_BC_PERIODIC ||
        throw(ArgumentError("an immersed 3D section requires periodic W/E (x) sides"))
    size(sec.qcut) == (4, Ny, Nz) ||
        throw(DimensionMismatch("section grid $(size(sec.qcut)[2:3]) does not match Ny × Nz = ($Ny, $Nz)"))
    isapprox(_fv_ib_primal(sec.h), _fv_ib_primal(h); rtol = 1e-12) ||
        throw(ArgumentError("section spacing $(sec.h) does not match h = $h"))
    mask = Bool[sec.tag[j, k] == FV_CELL_SOLID for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    base = fv_steady_problem(Nx, Ny, Nz; h, bc, solid = mask, kwargs...)
    return FVSteadyProblem3D(base.grid, base.tag, base.nu, base.bvel, base.src, base.visc,
                             _fv3_lower_section(sec, base.grid), nothing, nothing, nothing)
end

fv_adapt(to, p::_FVImmersedProblem3D) =
    FVSteadyProblem3D(p.grid, to(p.tag), to(p.nu), to(p.bvel), to(p.src), _fv_adapt_viscosity(to, p.visc),
                      _fv3_adapt_section(to, p.immersed), nothing, nothing, nothing)

# ------------------------------------------------------------------ residual
# Wall face of a fluid cell: Dirichlet kind on a cross-section direction whose
# neighbour lies inside the domain (hence a solid section cell).
@inline function _fv3_ib_cut(g, i, j, k, d)
    d >= 3 || return false
    _, jj, kk = _fv3_step(i, j, k, d)
    return 1 <= jj <= g.Ny && 1 <= kk <= g.Nz
end

# Ghost velocities (zero wall velocity) and wall pressure of the cut face d of
# cell (i, j, k); O is read only on quadratic links.
@inline function _fv3_ib_ghost(U, g, qcut, ghost, closure, i, j, k, d)
    uP, vP, wP, pP = _fv3_cell(U, g, i, j, k)
    e = d - 2
    @inbounds q = qcut[e, j, k]
    @inbounds gh = ghost[e, j, k]
    oi, oj, ok = _fv3_step(i, j, k, isodd(d) ? d + 1 : d - 1)
    zw = zero(q)
    if gh == 0x02
        uO, vO, wO, pO = _fv3_cell(U, g, oi, oj, ok)
        uG = _fv_ghost_value(uO, uP, zw, q, 2)
        vG = _fv_ghost_value(vO, vP, zw, q, 2)
        wG = _fv_ghost_value(wO, wP, zw, q, 2)
        pf = closure.pressure == 0x01 ? pP + (pP - pO) / 2 : pP + zero(pO)
    else
        z0 = zero(uP)
        uG = _fv_ghost_value(z0, uP, zw, q, 1)
        vG = _fv_ghost_value(z0, vP, zw, q, 1)
        wG = _fv_ghost_value(z0, wP, zw, q, 1)
        pf = pP + zero(pP)
    end
    return uG, vG, wG, pf, gh, oi, oj, ok
end

@inline function _fv3_ib_face_values(U, tag, bvel, g, qcut, ghost, closure, i, j, k, d)
    uP, vP, wP, pP = _fv3_cell(U, g, i, j, k)
    kind, ii, jj, kk = _fv_face_kind(g, tag, i, j, k, d)
    zb = _fv_array_zero(bvel) + _fv_array_zero(qcut)
    if kind == _FV_F_INT
        uN, vN, wN, pN = _fv3_cell(U, g, ii, jj, kk)
        return (uP + uN) / 2 + zb, (vP + vN) / 2 + zb, (wP + wN) / 2 + zb, (pP + pN) / 2 + zb
    elseif kind == _FV_F_OUTLET
        return uP + zb, vP + zb, wP + zb, zero(pP) + zb
    elseif _fv3_ib_cut(g, i, j, k, d)
        uG, vG, wG, pf, _, _, _, _ = _fv3_ib_ghost(U, g, qcut, ghost, closure, i, j, k, d)
        return (uP + uG) / 2 + zb, (vP + vG) / 2 + zb, (wP + wG) / 2 + zb, pf + zb
    else
        uw, vw, ww = _fv3_dirichlet_velocity(g, bvel, i, j, k, d)
        return zero(uP) + uw + zb, zero(vP) + vw + zb, zero(wP) + ww + zb, pP + zb
    end
end

@inline function _fv3_ib_cell_grad(U, tag, bvel, g, qcut, ghost, closure, i, j, k)
    fe = _fv3_ib_face_values(U, tag, bvel, g, qcut, ghost, closure, i, j, k, 1)
    fw = _fv3_ib_face_values(U, tag, bvel, g, qcut, ghost, closure, i, j, k, 2)
    fn = _fv3_ib_face_values(U, tag, bvel, g, qcut, ghost, closure, i, j, k, 3)
    fs = _fv3_ib_face_values(U, tag, bvel, g, qcut, ghost, closure, i, j, k, 4)
    ft = _fv3_ib_face_values(U, tag, bvel, g, qcut, ghost, closure, i, j, k, 5)
    fb = _fv3_ib_face_values(U, tag, bvel, g, qcut, ghost, closure, i, j, k, 6)
    ih = inv(g.h)
    return ((fe[1] - fw[1]) * ih, (fn[1] - fs[1]) * ih, (ft[1] - fb[1]) * ih,
            (fe[2] - fw[2]) * ih, (fn[2] - fs[2]) * ih, (ft[2] - fb[2]) * ih,
            (fe[3] - fw[3]) * ih, (fn[3] - fs[3]) * ih, (ft[3] - fb[3]) * ih,
            (fe[4] - fw[4]) * ih, (fn[4] - fs[4]) * ih, (ft[4] - fb[4]) * ih)
end

"""
    _fv3_ib_cell_residual(U, tag, nu, bvel, src, g, i, j, k, visc, qcut, ghost, closure, face_pair)

`_fv3_cell_residual` with the immersed wall branch (file header).
Branches depend on integer geometry only (tags, ghost and closure codes,
pair indices), never on values.
"""
@inline function _fv3_ib_cell_residual(U, tag, nu, bvel, src, g::FVGrid3D, i, j, k, visc,
                                       qcut, ghost, closure, face_pair)
    uP, vP, wP, pP = _fv3_cell(U, g, i, j, k)
    h = g.h
    @inbounds nuP = nu[i, j, k]
    z = zero(uP) + zero(nuP) + zero(eltype(bvel)) + zero(eltype(src)) + _fv_visc_zero(visc) +
        _fv_array_zero(qcut)
    @inbounds tP = tag[i, j, k]
    if tP == FV_CELL_SOLID
        return z + uP, z + vP, z + wP, z + pP
    end
    gP = _fv3_ib_cell_grad(U, tag, bvel, g, qcut, ghost, closure, i, j, k)
    Ru = z; Rv = z; Rw = z; Rc = z
    h2 = h * h
    for d in 1:6
        n = _fv3_axis(d)
        sx = _fv3_sign(d)
        vf = _fv_face_viscosity(visc, d)
        uPn = _fv3_pick3(n, uP, vP, wP)
        kind, ii, jj, kk = _fv_face_kind(g, tag, i, j, k, d)
        if kind == _FV_F_INT
            uN, vN, wN, pN = _fv3_cell(U, g, ii, jj, kk)
            gN = _fv3_ib_cell_grad(U, tag, bvel, g, qcut, ghost, closure, ii, jj, kk)
            @inbounds nuN = nu[ii, jj, kk]
            du = (uN - uP) / h + z
            dv = (vN - vP) / h + z
            dw = (wN - wP) / h + z
            Gt = _fv3_mean9(gP, gN)
            Gf = _fv3_face_grad(Gt, n, sx, du, dv, dw)
            nuf = _fv_face_nu3(vf, nuP, nuN, Gf, i, j, k, ii, jj, kk)
            uNn = _fv3_pick3(n, uN, vN, wN)
            F = _fv3_interior_mass_flux(h, g.conv, uPn, uNn, pP, pN,
                                        gP[9 + n], gN[9 + n], nuf, sx)
            Ru += g.conv * (_fv_posp(F) * uP + _fv_negp(F) * uN)
            Rv += g.conv * (_fv_posp(F) * vP + _fv_negp(F) * vN)
            Rw += g.conv * (_fv_posp(F) * wP + _fv_negp(F) * wN)
            t1, t2, t3 = _fv3_face_stress(vf, _fv3_traction(nuf, n, sx, du, dv, dw, Gt),
                                          Gf, n, sx, i, j, k, ii, jj, kk)
            Ru -= h2 * t1; Rv -= h2 * t2; Rw -= h2 * t3
            pf = (pP + pN) / 2 + z
            Rc += F
        elseif kind == _FV_F_OUTLET
            F = h2 * sx * uPn
            Ru += g.conv * F * uP
            Rv += g.conv * F * vP
            Rw += g.conv * F * wP
            pf = zero(pP) + z
            Rc += F
        elseif _fv3_ib_cut(g, i, j, k, d)
            uG, vG, wG, pw, gh, oi, oj, ok = _fv3_ib_ghost(U, g, qcut, ghost, closure, i, j, k, d)
            du = (uG - uP) / h + z
            dv = (vG - vP) / h + z
            dw = (wG - wP) / h + z
            if gh == 0x02
                gO = _fv3_ib_cell_grad(U, tag, bvel, g, qcut, ghost, closure, oi, oj, ok)
                Gt = ntuple(m -> gP[m] + (gP[m] - gO[m]) / 2, Val(9))
                @inbounds nuO = nu[oi, oj, ok]
                nug = nuP + (nuP - nuO) / 2
            else
                Gt = _fv3_first9(gP)
                nug = nuP + zero(nuP)
            end
            Gf = _fv3_face_grad(Gt, n, sx, du, dv, dw)
            nuw = _fv_wall_nu3(vf, nug, Gf, i, j, k)
            ufn = _fv3_pick3(n, (uP + uG) / 2, (vP + vG) / 2, (wP + wG) / 2)
            F = closure.mass == 0x02 ? z : h2 * sx * ufn + z
            if closure.mass == 0x03
                @inbounds pair = face_pair[d - 2, j, k]
                if pair != 0
                    @inbounds F -= h2 * U[fv_nunknowns(g) + pair]
                end
            end
            Ru += g.conv * (_fv_posp(F) * uP + _fv_negp(F) * uG)
            Rv += g.conv * (_fv_posp(F) * vP + _fv_negp(F) * vG)
            Rw += g.conv * (_fv_posp(F) * wP + _fv_negp(F) * wG)
            t1, t2, t3 = _fv3_wall_stress(vf, _fv3_traction(nuw, n, sx, du, dv, dw, Gt),
                                          Gf, n, sx, i, j, k)
            Ru -= h2 * t1; Rv -= h2 * t2; Rw -= h2 * t3
            pf = pw + z
            Rc += F
        else
            uw, vw, ww = _fv3_dirichlet_velocity(g, bvel, i, j, k, d)
            uw += z; vw += z; ww += z
            du = (uw - uP) * 2 / h
            dv = (vw - vP) * 2 / h
            dw = (ww - wP) * 2 / h
            Gt = _fv3_first9(gP)
            Gf = _fv3_face_grad(Gt, n, sx, du, dv, dw)
            nuw = _fv_wall_nu3(vf, nuP, Gf, i, j, k)
            F = h2 * sx * _fv3_pick3(n, uw, vw, ww)
            Ru += g.conv * (_fv_posp(F) * uP + _fv_negp(F) * uw)
            Rv += g.conv * (_fv_posp(F) * vP + _fv_negp(F) * vw)
            Rw += g.conv * (_fv_posp(F) * wP + _fv_negp(F) * ww)
            t1, t2, t3 = _fv3_wall_stress(vf, _fv3_traction(nuw, n, sx, du, dv, dw, Gt),
                                          Gf, n, sx, i, j, k)
            Ru -= h2 * t1; Rv -= h2 * t2; Rw -= h2 * t3
            pf = pP + z
            Rc += F
        end
        if n == 1
            Ru += h2 * sx * pf
        elseif n == 2
            Rv += h2 * sx * pf
        else
            Rw += h2 * sx * pf
        end
    end
    b = fv_index(g, i, j, k, 0)
    h3 = h2 * h
    @inbounds begin
        Ru -= h3 * src[b + 1]
        Rv -= h3 * src[b + 2]
        Rw -= h3 * src[b + 3]
        Rc -= h3 * src[b + 4]
    end
    if tP == FV_CELL_PINNED
        Rc = z + pP
    end
    return Ru, Rv, Rw, Rc
end

@kernel function _fv3_ib_residual_kernel!(R, @Const(U), @Const(tag), @Const(nu), @Const(bvel),
                                          @Const(src), g, visc, @Const(qcut), @Const(ghost),
                                          closure, @Const(face_pair))
    i, j, k = @index(Global, NTuple)
    ru, rv, rw, rc = _fv3_ib_cell_residual(U, tag, nu, bvel, src, g, i, j, k, visc,
                                           qcut, ghost, closure, face_pair)
    b = fv_index(g, i, j, k, 0)
    @inbounds begin
        R[b + 1] = ru
        R[b + 2] = rv
        R[b + 3] = rw
        R[b + 4] = rc
    end
end

# One affine M3 row per pair: -Q - A lambda + sum_faces h^2 sx u_f.
@kernel function _fv3_ib_mass_residual_kernel!(R, @Const(U), g, @Const(qcut), @Const(ghost), closure,
                                               @Const(faceptr), @Const(faces), @Const(Q), @Const(A))
    p = @index(Global)
    nlocal = fv_nunknowns(g)
    h2 = g.h * g.h
    @inbounds value = -Q[p] - A[p] * U[nlocal + p] + _fv_array_zero(qcut)
    @inbounds for l in faceptr[p]:(faceptr[p + 1] - 1)
        d = Int(faces[1, l]); i = Int(faces[2, l]); j = Int(faces[3, l]); k = Int(faces[4, l])
        uP, vP, wP, _ = _fv3_cell(U, g, i, j, k)
        uG, vG, wG, _, _, _, _, _ = _fv3_ib_ghost(U, g, qcut, ghost, closure, i, j, k, d)
        ufn = _fv3_axis(d) == 2 ? (vP + vG) / 2 : (wP + wG) / 2
        value += h2 * _fv3_sign(d) * ufn
    end
    @inbounds R[nlocal + p] = value
end

"""
    fv_residual!(R, U, prob::FVSteadyProblem3D; ...)   (immersed section)

Residual of a 3D problem with an [`FVImmersedSection3D`](@ref): one kernel over
the cells (wall branch in the file header of fv_immersed_section_3d.jl), then
the M3 pair rows unless `mass_rows = false` (coloured assembly: the affine
rows are filled from their lowered coefficients).
"""
function fv_residual!(R, U, prob::_FVImmersedProblem3D; workgroup::Int = 64, sync::Bool = true,
                      mass_rows::Bool = true)
    g = prob.grid
    sec = prob.immersed
    n = fv_nunknowns(prob)
    length(U) == n || throw(DimensionMismatch("length(U) = $(length(U)), expected $n"))
    length(R) == n || throw(DimensionMismatch("length(R) = $(length(R)), expected $n"))
    backend = KernelAbstractions.get_backend(U)
    _fv3_ib_residual_kernel!(backend, workgroup)(R, U, prob.tag, prob.nu, prob.bvel, prob.src, g,
                                                 prob.visc, sec.qcut, sec.ghost, sec.closure,
                                                 sec.face_pair; ndrange = (g.Nx, g.Ny, g.Nz))
    m = sec.mass
    if mass_rows && m isa FVImmersedMass && length(m.Q) > 0
        _fv3_ib_mass_residual_kernel!(backend, workgroup)(R, U, g, sec.qcut, sec.ghost, sec.closure,
                                                          m.faceptr, m.faces, m.Q, m.A;
                                                          ndrange = length(m.Q))
    end
    sync && KernelAbstractions.synchronize(backend)
    return R
end

function fv_residual(U, prob::_FVImmersedProblem3D)
    T = promote_type(eltype(U), eltype(prob.nu), eltype(prob.bvel), eltype(prob.src),
                     _fv_visc_eltype(prob.visc), eltype(prob.immersed.qcut),
                     _fv_mass_eltype(prob.immersed.mass))
    R = similar(U, T)
    return fv_residual!(R, U, prob)
end

# The affine M3 rows have constant coefficients (no slip law in 3D).
function _fv_mass_jacobian!(nzval, asm, prob::_FVImmersedProblem3D, backend, U = nothing)
    m = prob.immersed.mass
    m isa FVImmersedMass || return
    _fv_mass_jacobian_kernel!(backend, 256)(nzval, asm.nzrow, asm.nzcol, fv_nunknowns(prob.grid),
                                            m.rowptr, m.rowcol, m.rowval; ndrange = asm.nnz)
    return nothing
end

"""
    fv_jacobian_pattern(prob::FVSteadyProblem3D)   (immersed section)

Pattern of the 3D problem without walls, widened for the immersed section:
every row of a fluid cell that has a cut face, or a face neighbour with one,
depends on the four flow fields of all cells reachable in two face steps
(ghost through the opposite cell, extrapolated gradient and viscosity, wall
pressure); the momentum and unpinned continuity rows of a cell with an M3 cut
depend on the pair lambda; the pair rows carry their lowered support.
"""
function fv_jacobian_pattern(prob::_FVImmersedProblem3D)
    S = invoke(fv_jacobian_pattern, Tuple{FVSteadyProblem3D}, prob)
    g = prob.grid
    tag = Array(prob.tag)
    sec = prob.immersed
    ghost = Array(sec.ghost)
    fp = Array(sec.face_pair)
    n = fv_nunknowns(prob)
    nlocal = fv_nunknowns(g)
    I = Int[]; J = Int[]
    hascut(c) = c[1] != 0 && tag[c[1], c[2], c[3]] != FV_CELL_SOLID &&
                any(e -> ghost[e, c[2], c[3]] != 0x00, 1:4)
    cells = NTuple{3,Int}[]
    for k in 1:g.Nz, j in 1:g.Ny, i in 1:g.Nx
        tag[i, j, k] == FV_CELL_SOLID && continue
        P = (i, j, k)
        nbs = ntuple(d -> _fv3_nb(g, tag, P, d), 6)
        (hascut(P) || any(hascut, nbs)) || continue
        empty!(cells); push!(cells, P)
        for c in nbs
            c[1] == 0 && continue
            push!(cells, c)
            for d in 1:6
                c2 = _fv3_nb(g, tag, c, d)
                c2[1] == 0 || push!(cells, c2)
            end
        end
        unique!(cells)
        nrows = tag[i, j, k] == FV_CELL_PINNED ? 3 : 4
        for a in 1:nrows, c in cells, comp in 1:4
            push!(I, fv_index(g, i, j, k, a)); push!(J, fv_index(g, c[1], c[2], c[3], comp))
        end
        for e in 1:4
            pair = fp[e, j, k]
            pair == 0 && continue
            for a in 1:nrows
                push!(I, fv_index(g, i, j, k, a)); push!(J, nlocal + pair)
            end
        end
    end
    m = sec.mass
    if m isa FVImmersedMass
        rowptr = Array(m.rowptr); rowcol = Array(m.rowcol)
        for p in 1:(length(rowptr) - 1), l in rowptr[p]:(rowptr[p + 1] - 1)
            push!(I, nlocal + p); push!(J, Int(rowcol[l]))
        end
    end
    return S .| sparse(I, J, trues(length(I)), n, n, |)
end

# ------------------------------------------------------------------ flow rate
"""
    fv_immersed_mean_velocity(prob, U; method = :fragment) -> Real
    fv_immersed_mean_velocity(prob, u::AbstractArray{<:Any,3}; method = :fragment) -> Real

Mean axial velocity of an immersed-section duct, averaged over the x slabs.
`U` is a state vector of `prob`; `u` an `Nx × Ny × Nz` array of axial values
at cell centres (e.g. an analytic field). Host computation; the flow rate is
the polygon area times this value.

- `method = :fragment` (default): `sum_f A_f u(x_f) / sum_f A_f` over the
  fluid fragments of the section cells (square clipped by the polygon, area
  `A_f`, centroid `x_f`). Uncut fluid cells use their centre value; elsewhere
  `u(x_f) = u_r d(x_f) / d(x_r)`, `d` the distance to the wall and `r` the
  fluid centre of the 3 × 3 block farthest from the wall, so `u = 0` on the
  wall and no ghost value enters.
- `method = :centre`: the plain cell quadrature `sum_{fluid centres} u_c A_c / A`
  (`A_c` the fluid area of the section cell, `A` the total fluid area); first
  order on cut cells.
"""
function fv_immersed_mean_velocity(prob::_FVImmersedProblem3D, u::AbstractArray{<:Any,3};
                                   method::Symbol = :fragment)
    g = prob.grid
    size(u) == (g.Nx, g.Ny, g.Nz) || throw(DimensionMismatch("u must be $(g.Nx) × $(g.Ny) × $(g.Nz)"))
    uh = Array(u)
    if method === :fragment
        f = prob.immersed.flow
        total = zero(eltype(uh)) * zero(eltype(f.A))
        for l in eachindex(f.A), i in 1:g.Nx
            total += f.A[l] * f.w[l] * uh[i, f.j[l], f.k[l]]
        end
        return total / (g.Nx * f.total)
    end
    method === :centre || throw(ArgumentError("method must be :fragment or :centre"))
    tag = Array(prob.tag)
    area = prob.immersed.area
    total = zero(eltype(uh)) * zero(eltype(area))
    for k in 1:g.Nz, j in 1:g.Ny, i in 1:g.Nx
        tag[i, j, k] == FV_CELL_SOLID && continue
        total += uh[i, j, k] * area[j, k]
    end
    return total / (g.Nx * sum(area))
end
fv_immersed_mean_velocity(prob::_FVImmersedProblem3D, U::AbstractVector; method::Symbol = :fragment) =
    fv_immersed_mean_velocity(prob, fv_fields(prob, U)[1]; method)

"""
    fv_force_secant(mean_velocity, F0, F1; target = 1.0, tol = 1e-8, maxit = 20)
        -> (; force, mean, iterations, converged)

Secant iteration on a fixed axial force `F` until `|mean_velocity(F) - target|
<= tol`; `mean_velocity(F)` solves the problem driven by `F` and returns its
mean velocity (e.g. [`fv_immersed_mean_velocity`](@ref) of the Newton
solution). `F0`, `F1` are the two starting forces; `iterations` counts the
secant updates after the two starting evaluations.
"""
function fv_force_secant(mean_velocity, F0::Real, F1::Real; target::Real = 1.0, tol::Real = 1e-8,
                         maxit::Int = 20)
    U0 = mean_velocity(F0)
    U1 = mean_velocity(F1)
    it = 0
    while abs(U1 - target) > tol && it < maxit && U1 != U0
        F2 = F1 - (U1 - target) * (F1 - F0) / (U1 - U0)
        F0, U0 = F1, U1
        F1 = F2
        U1 = mean_velocity(F1)
        it += 1
    end
    return (; force = F1, mean = U1, iterations = it, converged = abs(U1 - target) <= tol)
end
