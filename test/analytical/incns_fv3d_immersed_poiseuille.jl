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
# analytic centre values, then to the computed ones). Then the fixed-force
# secant to unit mean velocity.
using KrakeNN, Test, LinearAlgebra

const _P3_A = 0.5
const _P3_G = 1.0
const _P3_MU = 1.0
const _P3_HT = _P3_A * sqrt(3.0) / 2
const _P3_Q = sqrt(3.0) * _P3_G * _P3_A^4 / (320 * _P3_MU)
const _P3_BC = (W = :periodic, E = :periodic, S = :wall, N = :wall, B = :wall, T = :wall)
const _P3_GRIDS = (24, 48, 96)
const _P3_SHIFTS = (0.0, 0.25, 0.37, 0.5)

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
    status = fv_newton!(fv_newton_solver(p), U; atol = 0.0, rtol = 1e-11, maxit = 8)
    return U, status
end

_p3_slope(hs, es) = (x = log.(collect(hs)); y = log.(collect(es)); xm = sum(x) / length(x);
                     sum((x .- xm) .* (y .- sum(y) / length(y))) / sum((x .- xm) .^ 2))

const _P3_RESULTS = Dict{Tuple{Int,Float64},NamedTuple}()

@testset "2b triangle Poiseuille N=$N delta=$delta" for delta in _P3_SHIFTS, N in _P3_GRIDS
    h = 1 / N
    s = _p3_section(N, delta)
    p = _p3_problem(s, _P3_G)
    U, status = _p3_solve(p)
    @test status.converged
    u, v, w, _ = fv_fields(p, U)
    exact = zeros(1, N, N)
    for k in 1:N, j in 1:N
        p.tag[1, j, k] == FV_CELL_SOLID && continue
        exact[1, j, k] = _p3_exact(N, delta, (j - 0.5) * h, (k - 0.5) * h)
    end
    fluid = findall(!=(FV_CELL_SOLID), p.tag)
    err = [u[c] - exact[c] for c in fluid]
    umax = maximum(abs, exact)
    @test norm(v[fluid], Inf) <= 1e-8 * umax
    @test norm(w[fluid], Inf) <= 1e-8 * umax
    area = sum(s.area)
    _P3_RESULTS[(N, delta)] = (; linf = norm(err, Inf), rms = sqrt(sum(abs2, err) / length(err)),
        q_exact_values = abs(fv_immersed_mean_velocity(p, exact) * area - _P3_Q),
        q_computed = abs(fv_immersed_mean_velocity(p, U) * area - _P3_Q),
        area_error = abs(area - sqrt(3.0) * _P3_A^2 / 4),
        linear = count(==(0x01), s.ghost), qmin = minimum(s.qcut[s.qcut .> 0]))
end

@testset "2b orders delta=$delta" for delta in _P3_SHIFTS
    hs = [1 / N for N in _P3_GRIDS]
    r = [_P3_RESULTS[(N, delta)] for N in _P3_GRIDS]
    orders = map(key -> _p3_slope(hs, [getfield(x, key) for x in r]),
                 (linf = :linf, rms = :rms, q_exact_values = :q_exact_values, q_computed = :q_computed))
    pairwise = map(key -> [log(getfield(r[l], key) / getfield(r[l+1], key)) / log(2) for l in 1:2],
                   (linf = :linf, rms = :rms, q_exact_values = :q_exact_values, q_computed = :q_computed))
    @info "2b triangle Poiseuille" delta errors=r orders pairwise
    @test orders.linf >= 1.8
    @test orders.rms >= 1.8
    @test orders.q_exact_values >= 1.8
    @test orders.q_computed >= 1.8
end

@testset "2b fixed-force secant to unit mean velocity" begin
    s = _p3_section(24, 0.0)
    mean(force) = (p = _p3_problem(s, force); U, status = _p3_solve(p);
                   status.converged || error("Newton did not converge at force $force");
                   fv_immersed_mean_velocity(p, U))
    r = fv_force_secant(mean, 1.0, 2.0; target = 1.0, tol = 1e-8)
    @info "2b secant" r.force r.mean r.iterations expected=80 * _P3_MU / _P3_A^2
    @test r.converged
    @test abs(r.mean - 1) <= 1e-8
    @test r.force ≈ 80 * _P3_MU / _P3_A^2 rtol = 0.05
    @test_throws ArgumentError fv_steady_problem(1, 24, 24; h = 1 / 24, bc = _P3_BC, nu = _P3_MU,
        immersed = fv_immersed_section_3d(s), u_mean_target = 1.0)
    @test_throws ArgumentError fv_adjoint_workspace(fv_newton_solver(_p3_problem(s, 1.0)), FVUniformViscosity())
end
