# Triangle-duct plan, step 2b: Newtonian Poiseuille flow in an equilateral
# triangular duct through the extruded immersed polygon, CPU Float64. Runnable alone:
#   julia --project=. test/analytical/incns_fv3d_immersed_poiseuille.jl
# Exact axial velocity u = G L1 L2 L3 / (mu H_t) (L_i inward distances to the
# sides, H_t = a sqrt(3)/2), flow rate Q = sqrt(3) G a^4 / (320 mu), mean
# velocity G a^2 / (80 mu). Grids N = 24/48/96 (one x slab), translations
# delta in {0, 0.25, 0.37, 0.5}h of the triangle (lower-left vertex at
# 6.13/24 + delta h in y and z). Orders are least-squares slopes over the three
# grids, per translation: velocity in Linf and RMS over the fluid centres;
# flow rate in two stages (cell quadrature sum u_c A_c / A applied to the
# analytic centre values, then to the computed ones), with the default
# fragment reconstruction of fv_immersed_mean_velocity (value at the centroid
# of each fluid fragment, u = 0 at the wall, no ghost value; gated) and with
# the plain centre quadrature (method = :centre; printed, not gated, first
# order on cut cells). Everything runs inside one outer testset
# so that a failed order does not stop the file; plain tables and a velocity
# error diagnostic are printed. Then the fixed-force secant to unit mean velocity.
using KrakeNN, Test, LinearAlgebra, Printf

const _P3_A = 0.5
const _P3_G = 1.0
const _P3_MU = 1.0
const _P3_HT = _P3_A * sqrt(3.0) / 2
const _P3_Q = sqrt(3.0) * _P3_G * _P3_A^4 / (320 * _P3_MU)
const _P3_BC = (W = :periodic, E = :periodic, S = :wall, N = :wall, B = :wall, T = :wall)
const _P3_GRIDS = (24, 48, 96)
const _P3_SHIFTS = (0.0, 0.25, 0.37, 0.5)
const _P3_RTOL = 1e-11
const _P3_KEYS = (:linf, :rms, :q_exact_values, :q_computed, :qrec_exact_values, :qrec_computed,
                  :linf_no_linear, :linf_far)

_p3_anchor(N, delta) = 6.13 / 24 + delta / N

function _p3_section(N, delta)
    h, A = 1 / N, _p3_anchor(N, delta)
    w = FVConvexPolygonWall([A, A + _P3_A, A + _P3_A / 2], [A, A, A + _P3_HT])
    return fv_immersed_polygon(N, N, w; h)
end

function _p3_exact(N, delta, y, z)
    A = _p3_anchor(N, delta)
    l1 = z - A
    l2 = sqrt(3.0) / 2 * (A + _P3_A - y) - (z - A) / 2
    l3 = sqrt(3.0) / 2 * (y - A) - (z - A) / 2
    return _P3_G * l1 * l2 * l3 / (_P3_MU * _P3_HT)
end

_p3_problem(s, force) =
    fv_steady_problem(1, size(s.tag)...; h = s.h, bc = _P3_BC, nu = _P3_MU, conv = false,
                      immersed = fv_immersed_section_3d(s), source = (x, y, z) -> (force, 0.0, 0.0, 0.0))

function _p3_solve(p)
    U = zeros(fv_nunknowns(p))
    R0 = norm(fv_residual(U, p), Inf)
    status = fv_newton!(fv_newton_solver(p), U; atol = 0.0, rtol = _P3_RTOL, maxit = 8)
    return U, status, R0, norm(fv_residual(U, p), Inf)
end

_p3_slope(hs, es) = (x = log.(collect(hs)); y = log.(collect(es)); xm = sum(x) / length(x);
                     sum((x .- xm) .* (y .- sum(y) / length(y))) / sum((x .- xm) .^ 2))

# ---------------------------------------------------------------- geometry
# Inward distance to the nearest side of the counter-clockwise polygon w
# (positive inside).
function _p3_wall_distance(w, x, y)
    n = length(w.x)
    d = Inf
    for k in 1:n
        l = k == n ? 1 : k + 1
        dx, dy = w.x[l] - w.x[k], w.y[l] - w.y[k]
        d = min(d, -(dy * (x - w.x[k]) - dx * (y - w.y[k])) / hypot(dx, dy))
    end
    return d
end

_p3_vertex_distance(w, x, y) = minimum(hypot(x - w.x[k], y - w.y[k]) for k in eachindex(w.x))

# Area and centroid of the part of the square [x0, x0+h] x [y0, y0+h] inside w
# (Sutherland-Hodgman clipping by each side half-plane).
function _p3_fragment(w, x0, y0, h)
    P = [(x0, y0), (x0 + h, y0), (x0 + h, y0 + h), (x0, y0 + h)]
    n = length(w.x)
    for k in 1:n
        isempty(P) && break
        l = k == n ? 1 : k + 1
        ax, ay, dx, dy = w.x[k], w.y[k], w.x[l] - w.x[k], w.y[l] - w.y[k]
        f(p) = dx * (p[2] - ay) - dy * (p[1] - ax)     # >= 0 inside
        out = NTuple{2,Float64}[]
        for m in eachindex(P)
            a, b = P[m], P[m == length(P) ? 1 : m + 1]
            fa, fb = f(a), f(b)
            fa >= 0 && push!(out, a)
            if (fa >= 0) != (fb >= 0)
                t = fa / (fa - fb)
                push!(out, (a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])))
            end
        end
        P = out
    end
    length(P) < 3 && return 0.0, (0.0, 0.0)
    A = 0.0; cx = 0.0; cy = 0.0
    for m in eachindex(P)
        a, b = P[m], P[m == length(P) ? 1 : m + 1]
        c = a[1] * b[2] - b[1] * a[2]
        A += c; cx += (a[1] + b[1]) * c; cy += (a[2] + b[2]) * c
    end
    A /= 2
    A > 0 || return 0.0, (0.0, 0.0)
    return A, (cx / (6A), cy / (6A))
end

# Fragment reconstruction of the flow rate: each section cell with a fluid
# fragment contributes A_f u(x_f), x_f the fragment centroid. Uncut fluid
# cells keep their centre value. Elsewhere u(x_f) = u_r d(x_f) / d(x_r), with
# r the fluid centre of the 3 x 3 block farthest from the wall (u ~ tau d near
# a straight wall, u = 0 on it; no ghost value). `u` is Ny x Nz.
function _p3_fragment_flow(s, u)
    w, h = s.wall, s.h
    Ny, Nz = size(s.tag)
    Q = 0.0
    areamismatch = 0.0
    for k in 1:Nz, j in 1:Ny
        A, xf = _p3_fragment(w, (j - 1) * h, (k - 1) * h, h)
        areamismatch = max(areamismatch, abs(A - s.area[j, k]))
        A > 0 || continue
        if s.tag[j, k] != FV_CELL_SOLID && all(e -> s.qcut[e, j, k] == 0, 1:4)
            Q += A * u[j, k]
            continue
        end
        best = 0.0; ur = 0.0
        for kk in max(1, k - 1):min(Nz, k + 1), jj in max(1, j - 1):min(Ny, j + 1)
            s.tag[jj, kk] == FV_CELL_SOLID && continue
            d = _p3_wall_distance(w, (jj - 0.5) * h, (kk - 0.5) * h)
            d > best && (best = d; ur = u[jj, kk])
        end
        best > 0 && (Q += A * ur * max(_p3_wall_distance(w, xf...), 0.0) / best)
    end
    return Q, areamismatch
end

# Closure of the wall links of section cell (j, k): "lin", "quad" or "-".
function _p3_links(s, j, k)
    kinds = String[]
    qmin = Inf
    for e in 1:4
        q = s.qcut[e, j, k]
        q > 0 || continue
        push!(kinds, s.ghost[e, j, k] == 0x01 ? "lin" : "quad")
        qmin = min(qmin, q)
    end
    return isempty(kinds) ? "-" : join(kinds, "/"), qmin
end
_p3_has_linear(s, j, k) = any(e -> s.qcut[e, j, k] > 0 && s.ghost[e, j, k] == 0x01, 1:4)

# ---------------------------------------------------------------- runs
const _P3_RESULTS = Dict{Tuple{Int,Float64},NamedTuple}()

@testset "2b triangle Poiseuille (incns_fv3d_immersed_poiseuille)" begin
    @testset "2b solve N=$N delta=$delta" for delta in _P3_SHIFTS, N in _P3_GRIDS
        h = 1 / N
        s = _p3_section(N, delta)
        p = _p3_problem(s, _P3_G)
        U, status, R0, Rend = _p3_solve(p)
        @test status.converged
        u, v, w, _ = fv_fields(p, U)
        exact = zeros(1, N, N)
        for k in 1:N, j in 1:N
            p.tag[1, j, k] == FV_CELL_SOLID && continue
            exact[1, j, k] = _p3_exact(N, delta, (j - 0.5) * h, (k - 0.5) * h)
        end
        fluid = findall(!=(FV_CELL_SOLID), p.tag)
        umax = maximum(abs, exact)
        @test norm(v[fluid], Inf) <= 1e-8 * umax
        @test norm(w[fluid], Inf) <= 1e-8 * umax
        # velocity diagnostic
        err = abs.(u .- exact)
        cells = [(c[2], c[3]) for c in fluid]
        (emax, l) = findmax(c -> err[1, c...], cells)
        jm, km = cells[l]
        kinds, qmin = _p3_links(s, jm, km)
        xm, ym = (jm - 0.5) * h, (km - 0.5) * h
        nolin = [err[1, c...] for c in cells if !_p3_has_linear(s, c...)]
        far = [err[1, c...] for c in cells if _p3_vertex_distance(s.wall, (c[1] - 0.5) * h, (c[2] - 0.5) * h) > 3h]
        top = sort(cells; by = c -> -err[1, c...])[1:min(5, end)]
        area = sum(s.area)
        _, mis = _p3_fragment_flow(s, exact[1, :, :])    # clipping cross-check only
        apoly = sqrt(3.0) * _P3_A^2 / 4
        @test p.immersed.flow.total ≈ sum(s.area) rtol = 1e-12
        _P3_RESULTS[(N, delta)] = (;
            linf = emax, rms = sqrt(sum(abs2, [err[1, c...] for c in cells]) / length(cells)),
            q_exact_values = abs(fv_immersed_mean_velocity(p, exact; method = :centre) * area - _P3_Q),
            q_computed = abs(fv_immersed_mean_velocity(p, U; method = :centre) * area - _P3_Q),
            qrec_exact_values = abs(fv_immersed_mean_velocity(p, exact) * apoly - _P3_Q),
            qrec_computed = abs(fv_immersed_mean_velocity(p, U) * apoly - _P3_Q),
            linf_no_linear = maximum(nolin; init = 0.0), linf_far = maximum(far; init = 0.0),
            umax, R0, Rend, tol = _P3_RTOL * R0, iterations = status.iterations,
            area_mismatch = mis, nlinear = count(==(0x01), s.ghost),
            qmin_all = minimum(s.qcut[s.qcut .> 0]))
        println(@sprintf("2b-diag N=%d delta=%.2f umax=%.6e maxerr=%.6e at cell (j,k)=(%d,%d) vertex_dist/h=%.4f wall_dist/h=%.4f links=%s qmin=%.4e area_frac=%.4f",
                         N, delta, umax, emax, jm, km, _p3_vertex_distance(s.wall, xm, ym) / h,
                         _p3_wall_distance(s.wall, xm, ym) / h, kinds, qmin, s.area[jm, km] / h^2))
        for c in top
            kd, qm = _p3_links(s, c...)
            xc, yc = (c[1] - 0.5) * h, (c[2] - 0.5) * h
            println(@sprintf("2b-diag   top cell (%d,%d) err=%.6e vertex_dist/h=%.4f links=%s qmin=%.4e area_frac=%.4f",
                             c[1], c[2], err[1, c[1], c[2]], _p3_vertex_distance(s.wall, xc, yc) / h, kd, qm, s.area[c...] / h^2))
        end
    end

    println("2b-table N delta linf rms linf_no_linear linf_far(>3h) q_exact_values q_computed qrec_exact_values qrec_computed R0 R_final tol iterations nlinear qmin area_mismatch")
    for delta in _P3_SHIFTS, N in _P3_GRIDS
        r = _P3_RESULTS[(N, delta)]
        println(@sprintf("2b-table %d %.2f %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.3e %.3e %.3e %d %d %.3e %.3e",
                         N, delta, r.linf, r.rms, r.linf_no_linear, r.linf_far, r.q_exact_values,
                         r.q_computed, r.qrec_exact_values, r.qrec_computed, r.R0, r.Rend, r.tol,
                         r.iterations, r.nlinear, r.qmin_all, r.area_mismatch))
    end
    println("2b-orders delta quantity fitted pairwise(24->48) pairwise(48->96)")
    hs = [1 / N for N in _P3_GRIDS]
    for delta in _P3_SHIFTS, key in _P3_KEYS
        e = [getfield(_P3_RESULTS[(N, delta)], key) for N in _P3_GRIDS]
        println(@sprintf("2b-orders %.2f %s %.3f %.3f %.3f", delta, key, _p3_slope(hs, e),
                         log2(e[1] / e[2]), log2(e[2] / e[3])))
    end

    @testset "2b orders delta=$delta" for delta in _P3_SHIFTS
        r = [_P3_RESULTS[(N, delta)] for N in _P3_GRIDS]
        order(key) = _p3_slope(hs, [getfield(x, key) for x in r])
        if delta == 0.0
            # D36, author decision 2026-11-18: keep the 1.8 gate as a known failure.
            # HPC jobs 28530489/28532661 (triangle steps 2b/2c): Linf order 1.45;
            # maximum error in corner cells within one cell of a vertex.
            # RMS order >= 2.7 at every placement; four-placement envelope 1.83;
            # solver residual ~1e-19.
            @test_broken order(:linf) >= 1.8
        else
            @test order(:linf) >= 1.8
        end
        @test order(:rms) >= 1.8
        # flow rate gated on the library fragment reconstruction only; the plain
        # centre quadrature (q_exact_values, q_computed) is printed, not gated
        @test order(:qrec_exact_values) >= 1.8
        @test order(:qrec_computed) >= 1.8
    end

    @testset "2b fixed-force secant to unit mean velocity" begin
        s = _p3_section(24, 0.0)
        function mean_at(force)
            p = _p3_problem(s, force)
            U, status, _, _ = _p3_solve(p)
            status.converged || error("Newton did not converge at force $force")
            return fv_immersed_mean_velocity(p, U)
        end
        r = fv_force_secant(mean_at, 1.0, 2.0; target = 1.0, tol = 1e-8)
        println(@sprintf("2b-secant force=%.10e mean=%.12f iterations=%d expected=%.6e",
                         r.force, r.mean, r.iterations, 80 * _P3_MU / _P3_A^2))
        @test r.converged
        @test abs(r.mean - 1) <= 1e-8
        @test r.force ≈ 80 * _P3_MU / _P3_A^2 rtol = 0.05
        @test_throws ArgumentError fv_steady_problem(1, 24, 24; h = 1 / 24, bc = _P3_BC, nu = _P3_MU,
            immersed = fv_immersed_section_3d(s), u_mean_target = 1.0)
        @test_throws ArgumentError fv_adjoint_workspace(fv_newton_solver(_p3_problem(s, 1.0)),
                                                        FVUniformViscosity())
    end
end
