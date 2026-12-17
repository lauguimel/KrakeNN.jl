# Triangle-duct plan, step 3b: manufactured solution in the equilateral
# triangle duct through the extruded immersed polygon, Giesekus Reiner-Rivlin
# stress (closed-form eta and Psi2), CPU Float64. Runnable alone:
#   julia --project=. test/analytical/incns_fv3d_immersed_mms.jl
# Triangle side a = sqrt(3) (hydraulic diameter D_h = 1, height H_t = 3/2),
# base horizontal, apex on the grid symmetry plane y = Ly/2; grids N = 50/100/200
# cells per D_h (h = 1/N), base at z0 = 3.37h (apex offset 0.37h at every N).
# Exact fields, with L1, L2, L3 the inward distances to the sides and
# phi = 8 L1 L2 L3 (max 1):
#   u = phi (axial), psi = beta phi^2 (beta = 0.05; psi = beta 64 (L1L2L3)^2),
#   v = d psi/dz, w = -d psi/dy (divergence free, v = w = 0 and grad psi = 0 on
#   the walls), p = 0.2 cos(2(y - Ly/2)) cos z.
# Stress tau = 2 eta(gdot) D + 4 Psi2(gdot) D.D, gdot = sqrt(2 (D:D + eps^2/2)),
# as in the FV law hooks. The forcing is the continuous operator applied to the
# exact fields, by nested ForwardDiff: f = conv (u.grad)u - div tau + grad p,
# zero continuity source. Analytic identities are checked first. Errors of
# u, v, w, p (pressure gauge aligned per fluid region) at the cell centres;
# least-squares orders over the 3 grids. Gate (plan 3b): v and w RMS order
# >= 1.5 with conv = false; Linf orders printed only (the corner offsets change
# with N, see 2b); conv = true is run once, printed only.
# Cost: N = 200 is a 353 x 307 section (433k unknowns), six Newton solves in all.
using KrakeNN, Test, LinearAlgebra, ForwardDiff, Printf

const _MS_A = sqrt(3.0)
const _MS_HT = 1.5
const _MS_C = 8.0
const _MS_BETA = 0.05
const _MS_P0 = 0.2
const _MS_EPS = 1e-4
const _MS_THETA_ETA = [1.0, 1.0, 0.4, 0.4]   # eta_s, eta_p0, lambda, alpha
const _MS_THETA_PSI = [1.0, 0.4, 0.4]        # eta_p0, lambda, alpha
const _MS_GRIDS = (50, 100, 200)
const _MS_BC = (W = :periodic, E = :periodic, S = :wall, N = :wall, B = :wall, T = :wall)

function _ms_geometry(N)
    h = 1 / N
    Ny = ceil(Int, _MS_A * N) + 6
    Nz = ceil(Int, 3.37 + _MS_HT * N) + 3
    yc = Ny * h / 2
    return (; N, h, Ny, Nz, yc, yA = yc - _MS_A / 2, z0 = 3.37h)
end

function _ms_wall(g)
    return FVConvexPolygonWall([g.yA, g.yA + _MS_A, g.yc], [g.z0, g.z0, g.z0 + _MS_HT])
end

function _ms_distances(g, y, z)
    l1 = z - g.z0
    l2 = sqrt(3.0) / 2 * (g.yA + _MS_A - y) - (z - g.z0) / 2
    l3 = sqrt(3.0) / 2 * (y - g.yA) - (z - g.z0) / 2
    return l1, l2, l3
end

function _ms_velocity(g, y, z)
    l1, l2, l3 = _ms_distances(g, y, z)
    phi = _MS_C * l1 * l2 * l3
    phiy = _MS_C * sqrt(3.0) / 2 * l1 * (l2 - l3)
    phiz = _MS_C * (l2 * l3 - l1 * (l2 + l3) / 2)
    return phi, 2 * _MS_BETA * phi * phiz, -2 * _MS_BETA * phi * phiy
end

_ms_pressure(g, y, z) = _MS_P0 * cos(2 * (y - g.yc)) * cos(z)

function _ms_stress(Gm, newtonian::Bool)
    D = (Gm + transpose(Gm)) / 2
    newtonian && return 2 * D
    gdot = KrakeNN.gnf_shear_rate(sum(abs2, D) + _MS_EPS^2 / 2)
    eta = law_value(GiesekusViscosityLaw(), (gdot,), _MS_THETA_ETA)
    psi = law_value(GiesekusPsi2Law(), (gdot,), _MS_THETA_PSI)
    return 2 * eta * D + 4 * psi * (D * D)
end

# Velocity gradient G[i, j] = d u_i / d x_j (x column zero: periodic axis).
function _ms_gradient(g, X)
    J = ForwardDiff.jacobian(Y -> collect(_ms_velocity(g, Y[1], Y[2])), X)
    return hcat(zero(J[:, 1]), J)
end

function _ms_forcing(g, y, z; conv::Bool, newtonian::Bool = false, pressure::Bool = true)
    X = [y, z]
    Js = ForwardDiff.jacobian(Y -> vec(_ms_stress(_ms_gradient(g, Y), newtonian)), X)
    div = [Js[i + 3, 1] + Js[i + 6, 2] for i in 1:3]     # d tau_iy/dy + d tau_iz/dz
    Gm = _ms_gradient(g, X)
    _, v, w = _ms_velocity(g, y, z)
    c = [v * Gm[i, 2] + w * Gm[i, 3] for i in 1:3]
    gp = pressure ? ForwardDiff.gradient(Y -> _ms_pressure(g, Y[1], Y[2]), X) : zeros(2)
    return (conv * c[1] - div[1], conv * c[2] - div[2] + gp[1], conv * c[3] - div[3] + gp[2], 0.0)
end

_ms_viscosity() = FVReinerRivlinViscosity(
    FVLawViscosity(GiesekusViscosityLaw(), copy(_MS_THETA_ETA); eps = _MS_EPS),
    FVLawViscosity(GiesekusPsi2Law(), copy(_MS_THETA_PSI); eps = _MS_EPS))

function _ms_slope(hs, es)
    x = log.(collect(hs))
    y = log.(collect(es))
    xm = sum(x) / length(x)
    ym = sum(y) / length(y)
    return sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)
end

function _ms_run(N, conv)
    g = _ms_geometry(N)
    s = fv_immersed_polygon(g.Ny, g.Nz, _ms_wall(g); h = g.h)
    t_build = @elapsed p = fv_steady_problem(1, g.Ny, g.Nz; h = g.h, bc = _MS_BC, conv,
        immersed = fv_immersed_section_3d(s), viscosity = _ms_viscosity(),
        source = (x, y, z) -> _ms_forcing(g, y, z; conv))
    G = p.grid
    U = zeros(fv_nunknowns(p))
    exact = zeros(4, g.Ny, g.Nz)
    cells = [(c[2], c[3]) for c in findall(!=(FV_CELL_SOLID), p.tag)]
    for (j, k) in cells
        y, z = (j - 0.5) * g.h, (k - 0.5) * g.h
        u, v, w = _ms_velocity(g, y, z)
        exact[:, j, k] .= (u, v, w, _ms_pressure(g, y, z))
        for c in 1:4
            U[fv_index(G, 1, j, k, c)] = exact[c, j, k]
        end
    end
    R0 = norm(fv_residual(U, p), Inf)
    solver = fv_newton_solver(p)
    t_solve = @elapsed status = fv_newton!(solver, U; atol = 1e-10 * g.h^2, rtol = 0.0, maxit = 30)
    Rend = norm(fv_residual(U, p), Inf)
    fields = fv_fields(p, U)
    err = zeros(4, length(cells))
    for (l, (j, k)) in enumerate(cells), c in 1:3
        err[c, l] = fields[c][1, j, k] - exact[c, j, k]
    end
    for r in 1:s.nregions                  # pressure gauge per fluid region
        idx = [l for (l, (j, k)) in enumerate(cells) if s.region[j, k] == r]
        d = [fields[4][1, cells[l]...] - exact[4, cells[l]...] for l in idx]
        err[4, idx] .= d .- sum(d) / length(d)
    end
    linf = [norm(err[c, :], Inf) for c in 1:4]
    rms = [sqrt(sum(abs2, err[c, :]) / length(cells)) for c in 1:4]
    scale = [norm(exact[c, :, :], Inf) for c in 1:4]
    return (; N, Ny = g.Ny, Nz = g.Nz, n = fv_nunknowns(p), linf, rms, scale, status, R0, Rend,
            tol = 1e-10 * g.h^2, t_build, t_solve, nlinear = count(==(0x01), s.ghost),
            isolated = length(s.isolated))
end

@testset "3b manufactured solution, triangle duct (incns_fv3d_immersed_mms)" begin
    @testset "3b analytic identities" begin
        g = _ms_geometry(50)
        pts = [(g.yc + 0.1, g.z0 + 0.4), (g.yc - 0.37, g.z0 + 0.2), (g.yc + 0.05, g.z0 + 1.1)]
        @test all(pt -> sum(_ms_distances(g, pt...)) ≈ _MS_HT, pts)
        # no-slip and grad psi = 0 on the three sides (v, w are the psi derivatives)
        vertices = ((g.yA, g.z0), (g.yA + _MS_A, g.z0), (g.yc, g.z0 + _MS_HT))
        wallvals = Float64[]
        for m in 1:3, t in (0.13, 0.5, 0.81)
            a, b = vertices[m], vertices[m == 3 ? 1 : m + 1]
            append!(wallvals, abs.(_ms_velocity(g, a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))))
        end
        @test maximum(wallvals) <= 1e-14
        # divergence free
        divs = [begin
                    Gm = _ms_gradient(g, [pt...])
                    Gm[2, 2] + Gm[3, 3]
                end for pt in pts]
        @test maximum(abs, divs) <= 1e-13
        # Newtonian limit, no pressure: f_x = -nu lap(phi) = nu C H_t (lap(L1L2L3) = -H_t)
        fx = [_ms_forcing(g, pt...; conv = false, newtonian = true, pressure = false)[1] for pt in pts]
        @test all(f -> f ≈ _MS_C * _MS_HT, fx)
        # mirror about y = yc: u, v, p even, w odd (psi even)
        mirror = Float64[]
        for pt in pts
            y, z = pt
            a = (_ms_velocity(g, y, z)..., _ms_pressure(g, y, z))
            b = (_ms_velocity(g, 2g.yc - y, z)..., _ms_pressure(g, 2g.yc - y, z))
            append!(mirror, (a[1] - b[1], a[2] - b[2], a[3] + b[3], a[4] - b[4]))
        end
        @test maximum(abs, mirror) <= 1e-13
    end

    hs = [1 / N for N in _MS_GRIDS]
    names = ("u", "v", "w", "p")
    for conv in (false, true)
        runs = [_ms_run(N, conv) for N in _MS_GRIDS]
        for r in runs
            println(@sprintf("3b-run conv=%s N=%d Ny=%d Nz=%d n=%d iterations=%d converged=%s R0=%.3e R_final=%.3e tol=%.3e build=%.1fs solve=%.1fs linear_links=%d isolated=%d",
                             conv, r.N, r.Ny, r.Nz, r.n, r.status.iterations, r.status.converged,
                             r.R0, r.Rend, r.tol, r.t_build, r.t_solve, r.nlinear, r.isolated))
            for c in 1:4
                println(@sprintf("3b-err conv=%s N=%d %s linf=%.6e rms=%.6e max|exact|=%.6e",
                                 conv, r.N, names[c], r.linf[c], r.rms[c], r.scale[c]))
            end
            @test r.status.converged
        end
        orders = Dict{Tuple{String,Symbol},Float64}()
        for c in 1:4, norm_name in (:linf, :rms)
            e = [getfield(r, norm_name)[c] for r in runs]
            orders[(names[c], norm_name)] = _ms_slope(hs, e)
            println(@sprintf("3b-orders conv=%s %s %s fitted=%.3f pairwise=%.3f %.3f", conv, names[c],
                             norm_name, orders[(names[c], norm_name)], log2(e[1] / e[2]), log2(e[2] / e[3])))
        end
        if !conv
            @testset "3b orders v, w (conv=false)" begin
                @test orders[("v", :rms)] >= 1.5
                @test orders[("w", :rms)] >= 1.5
            end
        end
    end
end
