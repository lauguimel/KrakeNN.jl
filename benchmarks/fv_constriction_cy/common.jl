# Shared helpers of the steady FV Carreau-Yasuda twin fit on the periodic
# constriction (run_twin_fit.jl, test/analytical/fv_constriction_cy_test.jl).
# Not part of the package API.
#
# Physical case: channel of length 8 (periodic in x) and height 4, walls at
# y = 0 and y = 4, two semicircular obstacles of radius 1.5 centred at (4, 0)
# and (4, 4) (throat gap 1), uniform body force G = 5 along x, Carreau-Yasuda
# fluid eta0 = 1, eta_inf = 0.02, lambda = 5, n = 0.7, a = 2.
#
# Units. The LBM version of this exact case,
# benchmarks/validation/gnf_calibration/common.jl, works in reduced units:
# length L = one unit of the 8 x 4 domain (m lattice nodes, lines 11-12),
# kinematic viscosity nu0 = eta0 (density 1), time L^2/nu0, reduced force
# G* = G_lat m^3 / nu0^2 (line 12, gc_force at line 49), reduced relaxation
# time k* = lambda nu0 / m^2 and eta_inf* = eta_inf / eta0 (lines 13-15, the
# closure map gc_closure4 at lines 52-53); its README (lines 10-12, 20-24:
# true eta_inf* = 0.02, k* = 5, n = 0.7, reference force G* = 5) gives the truth.
# The FV problem is written directly in these reduced units: h is a length in
# units of L, the FV viscosity is kinematic with rho = 1, eta0 = nu0 = 1, the
# FV source is the body force per unit mass (momentum rows subtract h^2 s_x,
# src/methods/inc_ns/fv_steady_residual.jl:526 and docstring line 148), so
# source = G* = 5, lambda = k* = 5 and eta_inf = eta_inf* = 0.02. The LBM
# calibration ran at 0.1-0.3 G* because of its Mach limit; FV has no such
# limit and runs at G* itself. Navier-Stokes (conv = true) by default, as the
# LBM case includes inertia.
#
# Curved walls. Immersed walls closer than 3h to the domain sides are refused
# (src/methods/inc_ns/fv_immersed_walls.jl:161-181), so the computational
# domain is padded with P solid cells at the bottom and the top: height
# 4 + 2 P h, Nx = 8/h, Ny = 4/h + 2P. The lower wall is one FVProfileWall
# y = P h + b(x) (solid below), the upper one y = P h + 4 - b(x) (solid above),
# b(x) = sqrt(1.5^2 - (x - 4)^2) for |x - 4| < 1.5, 0 elsewhere. FVProfileWall
# is piecewise linear (fv_immersed_walls.jl:9-31): the semicircle is a
# polyline through 2 nq + 1 points equally spaced in angle (nq per quarter),
# built mirror-symmetric about x = 4. The vertical tangents at x = 2.5 and 5.5
# become finite slopes (about 2/dphi = 326 for nq = 256); the root finder
# (fv_immersed_walls.jl:83-106) solves each segment for horizontal links and
# evaluates the polyline for vertical ones, so steep segments are allowed.
# The flat parts lie on cell faces (P h, P h + 4) and the semicircle top on a
# face (P h + 1.5 when 1.5/h is an integer), so no segment lies on a link.
#
# Seam. The lowering skips links across the periodic seam
# (fv_immersed_walls.jl:275). The profiles are flat at x = 0 and x = 8, so the
# two seam columns have the same tags and no cut crosses the seam; the test
# checks it (no cut fraction on the seam faces, same tags, Poiseuille columns).
#
# Optional fifth unknown: the body force. With cy_fit_setup(case; fit_G = true)
# the fit variables are x = (ln eta_inf, ln lambda, n, a, ln G). G is written
# into the solver problem with fv_set_params!(s, FVUniformSource(1), [G])
# (copied into s.prob.src, fv_adjoint.jl:308): it fills the x-momentum source
# of every cell (src/methods/inc_ns/fv_adjoint.jl:231-234), the same layout
# constriction_problem fills through the source function (fv_steady_residual.jl:830-838), so G = case.G reproduces the built
# array exactly. The momentum row of every non-solid cell contains -h^2 s_x
# (fv_steady_residual.jl:526), so dR/dG = -h^2 on the u rows and
# dJ/dG = -lambda' dR/dG = h^2 sum_fluid lambda_u. It is evaluated from the SAME
# adjoint state lambda as the law gradient (one transposed solve per gradient):
# fv_steady_adjoint returns lambda in its stats (fv_adjoint.jl:1153, 1160), and
# the package's own parameter-dual contraction for FVUniformSource
# (_fv_param_cotangent!, fv_adjoint.jl:1024-1056: one residual evaluation with
# a dual source, then -lambda' dR/dtheta) turns it into dJ/dG.

using KrakeNN, LinearAlgebra, Printf, Random, Statistics
isdefined(@__MODULE__, :gc_bfgs) ||
    include(joinpath(@__DIR__, "..", "validation", "gnf_calibration", "bfgs.jl"))

const CY_LX = 8.0          # channel length (periodic)
const CY_HEIGHT = 4.0      # wall-to-wall height
const CY_R = 1.5           # obstacle radius
const CY_XC = 4.0          # obstacle centre abscissa
const CY_G = 5.0           # body force per unit mass (reduced G*)
const CY_ETA0 = 1.0        # zero-shear kinematic viscosity, fixed in the fit
const CY_EPS = 1e-3        # shear-rate regularisation of FVLawViscosity (see cy_viscosity)
# True law, KrakeNN order of ClassicalLaw(CarreauYasuda): [eta0, eta_inf, lambda, a, n]
# (src/platform/closures/law.jl:65-91).
const CY_THETA_TRUE = [1.0, 0.02, 5.0, 2.0, 0.7]
# Fit variables x = (ln eta_inf, ln lambda, n, a).
const CY_XNAMES = ("ln_eta_inf", "ln_lambda", "n", "a")
# With the body force as fifth unknown: x = (ln eta_inf, ln lambda, n, a, ln G).
const CY_XNAMES_G = (CY_XNAMES..., "ln_G")
cy_theta(x) = [CY_ETA0, exp(x[1]), exp(x[2]), x[4], x[3]]
cy_x(theta) = [log(theta[2]), log(theta[3]), theta[5], theta[4]]
cy_x_of(eta_inf, lambda, n, a) = [log(eta_inf), log(lambda), n, a]
# dJ/dx from dJ/dtheta (theta order [eta0, eta_inf, lambda, a, n]).
cy_chain(x, g) = [g[2] * exp(x[1]), g[3] * exp(x[2]), g[5], g[4]]
# Body force of a 5-entry x (fit_G); x[5] = ln G.
cy_G(x) = exp(x[5])
cy_valid(theta) = all(isfinite, theta) && 0 < theta[2] < theta[1] && theta[3] > 0 &&
                  0.25 < theta[4] < 10 && 0.05 < theta[5] < 1.5
const CY_X_TRUE = cy_x(CY_THETA_TRUE)
# Near-Newtonian law solved first from rest (the default fit start).
const CY_X_EASY = cy_x_of(0.2, 1.0, 0.95, 2.0)

"CPU backend description; run_twin_fit.jl builds the CUDA one after `using CUDA, CUDSS`."
const CY_CPU = (; name = "cpu", to = Array, linsolve = CPUBackendTag(), sync = () -> nothing)

"""
Carreau-Yasuda law model for the FV residual. eps > 0 keeps the law
differentiable at rest for any a (FVLawViscosity accepts eps = 0 only for
a >= 2, src/methods/inc_ns/fv_law.jl:57-75, and fv_set_params! re-validates at
every parameter change, fv_adjoint.jl:284), and gives finite a-derivatives
((lambda gamma)^a at gamma = 0). Its effect on eta is below 1e-5 relative.
"""
cy_viscosity(theta; eps = CY_EPS) =
    FVLawViscosity(ClassicalLaw(CarreauYasuda(theta...)), Float64.(collect(theta)), (); eps)

"eta(gamma) of the Carreau-Yasuda law at theta (the package's own evaluation)."
cy_eta(theta, gamma) = KrakeNN.law_value(ClassicalLaw(CarreauYasuda(theta...)), (gamma,), theta)

# ------------------------------------------------------------------ geometry
"""
    cy_bump(nq) -> (x, b)

Polyline of the semicircle b(x) = sqrt(R^2 - (x - xc)^2) on [xc - R, xc + R],
nq segments per quarter, equally spaced in angle, mirror-symmetric about xc.
"""
function cy_bump(nq::Integer)
    phi = range(0, pi / 2; length = nq + 1)
    xl = [CY_XC - CY_R * cos(p) for p in phi]
    yl = [CY_R * sin(p) for p in phi]
    xl[1] = CY_XC - CY_R; yl[1] = 0.0
    xl[end] = CY_XC; yl[end] = CY_R
    xr = reverse(2CY_XC .- xl[1:end-1])
    yr = reverse(yl[1:end-1])
    return vcat(xl, xr), vcat(yl, yr)
end

"Profile b(x) over the whole channel [0, 8] (zero outside the bump), or b = 0."
function cy_profile(; bump::Bool = true, nq::Integer = 256)
    bump || return [0.0, CY_LX], [0.0, 0.0]
    xb, yb = cy_bump(nq)
    return vcat(0.0, xb, CY_LX), vcat(0.0, yb, 0.0)
end

"Exact fluid area of the physical channel (per unit depth)."
cy_exact_area(; bump::Bool = true) = CY_LX * CY_HEIGHT - (bump ? pi * CY_R^2 : 0.0)

"""
    constriction_problem(; h, P = 4, law = CY_THETA_TRUE, bump = true, G = CY_G,
        eps = CY_EPS, conv = true, convection = :upwind, nq = 256,
        backend = CY_CPU, T = Float64) -> NamedTuple

Host FV steady problem of the padded constriction. `h` must be 1/n (n integer);
`law` is a Carreau-Yasuda parameter vector [eta0, eta_inf, lambda, a, n] or
`nothing` (Newtonian, nu = eta0 = 1). `bump = false` keeps only the flat
padded walls (plane Poiseuille check). `backend` = (; name, to, linsolve, sync)
is stored for cy_solver. Returns (; prob, walls, ib, solid, h, P, Nx, Ny, y0,
G, theta, eps, bump, nq, conv, convection, backend).
"""
function constriction_problem(; h, P::Integer = 4, law = CY_THETA_TRUE, bump::Bool = true,
        G::Real = CY_G, eps::Real = CY_EPS, conv::Bool = true, convection::Symbol = :upwind,
        nq::Integer = 256, backend = CY_CPU, T::Type{<:Real} = Float64)
    n = round(Int, 1 / h)
    (n >= 2 && isapprox(n * h, 1; rtol = 1e-12)) || throw(ArgumentError("h must be 1/n with n >= 2, got $h"))
    P >= 3 || throw(ArgumentError("P must be >= 3 (3h wall/domain gap)"))
    hh = 1 / n
    Nx, Ny = 8n, 4n + 2P
    # The profile walls must span [0, Nx h] exactly (fv_immersed_walls.jl:171): use h = 1/2^k.
    Nx * hh == CY_LX || throw(ArgumentError("Nx*h = $(Nx * hh) is not exactly $CY_LX: use h = 1/2^k"))
    y0 = P * hh
    xs, b = cy_profile(; bump, nq)
    walls = (FVProfileWall(xs, y0 .+ b; solid = :below),
             FVProfileWall(xs, (y0 + CY_HEIGHT) .- b; solid = :above))
    ib = fv_immersed_walls(Nx, Ny; walls, h = hh, closure = :quadratic, mass = :M3, pressure = :linear)
    theta = law === nothing ? nothing : Float64.(collect(law))
    kw = theta === nothing ? (; nu = CY_ETA0) : (; viscosity = cy_viscosity(theta; eps))
    Gf = Float64(G)
    prob = fv_steady_problem(Nx, Ny; h = hh, conv, convection, immersed = ib, wall_flux = 0.0,
        bc = (W = :periodic, E = :periodic, S = :wall, N = :wall),
        source = (x, y) -> (Gf, 0.0, 0.0), T, kw...)
    solid = Array(prob.tag) .== FV_CELL_SOLID
    return (; prob, walls, ib, solid, h = hh, P = Int(P), Nx, Ny, y0, G = Gf, theta, eps = Float64(eps),
            bump, nq = Int(nq), conv, convection, backend)
end

"Newton solver of the case on its backend."
cy_solver(case) = fv_newton_solver(case.prob; to = case.backend.to, linsolve = case.backend.linsolve)

"Cell-centre coordinates of cell (i, j) in the padded domain."
cy_xy(case, i, j) = ((i - 0.5) * case.h, (j - 0.5) * case.h)

# ------------------------------------------------------------------ Newton
"Newton tolerance: ||R||inf <= atol_rel * G * h^2 (the cell-integrated force)."
cy_atol(case; atol_rel = 1e-10) = atol_rel * case.G * case.h^2

cy_accepted(st, atol) = st.converged ||
    (st.stagnated && !isempty(st.inf) && last(st.inf) <= 100atol)

"""
    cy_newton!(s, U, Ubest, atol; warm = true, sync = () -> nothing) -> (ok, iterations, attempt)

Solve in place: warm Newton from U, then pseudo-transient continuation (PTC)
from U, from `Ubest`, and from rest. On failure U is restored.
"""
function cy_newton!(s, U, Ubest, atol; warm::Bool = true, sync = () -> nothing)
    U0 = copy(U)
    attempts = warm ? (:warm, :warm_ptc, :best_ptc, :rest_ptc, :rest_ptc_small) :
                      (:rest_ptc, :rest_ptc_small)
    its = 0
    for a in attempts
        if a === :warm || a === :warm_ptc
            copyto!(U, U0)
        elseif a === :best_ptc
            Ubest === nothing && continue
            copyto!(U, Ubest)
        else
            fill!(U, 0)
        end
        kw = a === :warm ? (; atol, rtol = 1e-12, maxit = 30) :
             a === :rest_ptc_small ? (; atol, rtol = 1e-12, maxit = 300, dtau0 = 0.01, dtau_max = 1e4) :
                                     (; atol, rtol = 1e-12, maxit = 200, dtau0 = 0.1, dtau_max = 1e4)
        st = fv_newton!(s, U; kw...)
        sync()
        its += st.iterations
        cy_accepted(st, atol) && return true, its, a
        @printf("   newton attempt %s failed after %d iterations (||R||inf %.2e)\n", a, st.iterations,
                isempty(st.inf) ? NaN : last(st.inf))
        flush(stdout)
    end
    copyto!(U, U0)
    return false, its, :failed
end

"Solve a case from rest (no law parameters involved). Returns (s, U, ok, iterations)."
function cy_solve_rest(case; atol = cy_atol(case))
    s = cy_solver(case)
    U = case.backend.to(zeros(fv_nunknowns(case.prob)))
    ok, its, _ = cy_newton!(s, U, nothing, atol; warm = false, sync = case.backend.sync)
    return s, U, ok, its
end

# ------------------------------------------------------------------ observations
"""
    cy_window(case; halfwidth = CY_R) -> Vector{Int}

State indices of u and v at every non-solid cell whose centre has
|x - 4| <= halfwidth (all fluid y): the throat window.
"""
function cy_window(case; halfwidth = CY_R)
    g = case.prob.grid
    idx = Int[]
    for j in 1:case.Ny, i in 1:case.Nx
        case.solid[i, j] && continue
        x, _ = cy_xy(case, i, j)
        abs(x - CY_XC) <= halfwidth || continue
        push!(idx, fv_index(g, i, j, 1), fv_index(g, i, j, 2))
    end
    return idx
end

"Window misfit J = 1/2 sum (u - u*)^2 / sum (u*)^2 over the window indices."
struct CYWindowMisfit
    index::Vector{Int}
    data::Vector{Float64}
    norm2::Float64
end
CYWindowMisfit(index::Vector{Int}, data::AbstractVector) =
    CYWindowMisfit(index, Vector{Float64}(data), sum(abs2, data))
cy_misfit(case, Ustar; halfwidth = CY_R) =
    (idx = cy_window(case; halfwidth); CYWindowMisfit(idx, Array(Ustar)[idx]))

"Loss and residual vector from a host or device state."
function cy_loss(m::CYWindowMisfit, U)
    r = Array(U)[m.index] .- m.data
    return sum(abs2, r) / (2m.norm2), r
end

"Loss and its state gradient dJ/dU (host vector of length n)."
function cy_loss_grad_u(m::CYWindowMisfit, U, n::Integer)
    J, r = cy_loss(m, U)
    gU = zeros(n)
    gU[m.index] .= r ./ m.norm2
    return J, gU
end

"The same misfit as a package FVStateObs (value = U/sqrt(D), target = u*/sqrt(D))."
cy_stateobs(m::CYWindowMisfit) =
    FVStateObs(reshape(copy(m.index), 1, :), ones(1, length(m.index)), m.data ./ sqrt(m.norm2),
               1 / sqrt(m.norm2))

# ------------------------------------------------------------------ data on a finer grid, noise
# Optional, less idealised data (run_twin_fit.jl, CYFIT_DATA_H, CYFIT_NOISE):
# the velocity data are computed on a finer grid of spacing h_data = h/r
# (r integer), restricted to the fit-grid window cells, then perturbed by
# additive Gaussian noise. Still a numerical twin, now with a grid gap and noise.
#
# Index <-> coordinate convention (constriction_problem, cy_xy): cell (i, j)
# has its centre at ((i - 0.5) h, (j - 0.5) h) and its faces at (i - 1) h, i h;
# rows 1..P and Ny-P+1..Ny are solid padding, the channel bottom is y0 = P h.
# The padding P is a number of CELLS, so the fine case uses P_f = r P: then
# y0_f = r P (h/r) = P h = y0, and both grids describe the same physical walls
# (same polylines, same y0) in the same absolute coordinates. With P_f = P the
# fine walls would sit (r - 1) P h_f lower in absolute y and the index map
# below would be shifted.
#
# Restriction. With x and y measured from the same origin, the fine cells
# (a, b), a in (i-1) r + 1 : i r, b in (j-1) r + 1 : j r, tile the coarse cell
# (i, j) exactly: their faces (a - 1) h/r include the coarse faces (i - 1) h
# and i h (Nx_f = r Nx, Ny_f = r Ny). The mean of their centres is
# ((i - 1) r + (r + 1)/2 - 1/2) h/r = (i - 0.5) h, the coarse centre (for r = 2
# the coarse centre is the common corner of the 2 x 2 fine cells). The coarse
# value is the average of the r x r fine values: a finite-volume value is a
# cell average, and the average of the fine cell averages is the average over
# the coarse cell, so the restriction compares like with like; at a coarse
# centre it differs from the point value by (r^2 - 1) h_f^2 / 24 * Laplacian(u)
# (second-order, the symmetric offsets cancel the first-order term). A coarse
# window cell is kept only if it is fluid on the coarse grid AND all its r x r
# fine cells are fluid on the fine grid; near the curved walls a coarse fluid
# cell can contain fine solid cells, whose values are not velocities of the
# fluid, and these cells are dropped from the misfit.

"""
    cy_ratio(h, h_data) -> Int

Integer ratio r = h / h_data >= 1; throws otherwise.
"""
function cy_ratio(h::Real, h_data::Real)
    r = round(Int, h / h_data)
    (r >= 1 && isapprox(r * h_data, h; rtol = 1e-12)) ||
        throw(ArgumentError("the data spacing must be h/r with r an integer >= 1: h = $h, h_data = $h_data"))
    return r
end

"""
    cy_data_case(case, h_data; law = case.theta) -> case_f

Same physical case at the data spacing h_data = case.h / r: same polyline (nq),
body force, convection, eps and backend, padding P_f = r P so that the channel
bottom y0 is at the same physical place (see the comment block above).
"""
function cy_data_case(case, h_data::Real; law = case.theta)
    r = cy_ratio(case.h, h_data)
    cf = constriction_problem(; h = h_data, P = r * case.P, law, bump = case.bump, G = case.G,
                              eps = case.eps, conv = case.conv, convection = case.convection,
                              nq = case.nq, backend = case.backend)
    isapprox(cf.y0, case.y0; rtol = 1e-14) || error("data grid y0 $(cf.y0) differs from the fit grid y0 $(case.y0)")
    (cf.Nx == r * case.Nx && cf.Ny == r * case.Ny) || error("data grid is not an r-refinement of the fit grid")
    return cf
end

"""
    cy_restrict(case, case_f, Uf; halfwidth = CY_R) -> NamedTuple

Restrict the fine state Uf (host or device) of case_f to the fit-grid window
cells of case (|x - 4| <= halfwidth, same order as cy_window: u then v per
cell). Returns (; index, data, kept, dropped, ratio): fit-grid state indices,
restricted u and v (average of the r x r fine cells), number of kept cells and
of coarse fluid window cells dropped because a covering fine cell is solid.
"""
function cy_restrict(case, case_f, Uf; halfwidth = CY_R)
    r = cy_ratio(case.h, case_f.h)
    isapprox(case_f.y0, case.y0; rtol = 1e-14) || throw(ArgumentError("fine and coarse y0 differ"))
    (case_f.Nx == r * case.Nx && case_f.Ny == r * case.Ny) ||
        throw(ArgumentError("case_f is not an r-refinement of case"))
    g, gf = case.prob.grid, case_f.prob.grid
    Uh = Array(Uf)
    idx = Int[]; data = Float64[]; dropped = 0
    for j in 1:case.Ny, i in 1:case.Nx
        case.solid[i, j] && continue
        x, _ = cy_xy(case, i, j)
        abs(x - CY_XC) <= halfwidth || continue
        I = (i - 1) * r + 1:i * r
        J = (j - 1) * r + 1:j * r
        if any(case_f.solid[a, b] for a in I, b in J)
            dropped += 1
            continue
        end
        u = sum(Uh[fv_index(gf, a, b, 1)] for a in I, b in J) / r^2
        v = sum(Uh[fv_index(gf, a, b, 2)] for a in I, b in J) / r^2
        push!(idx, fv_index(g, i, j, 1), fv_index(g, i, j, 2))
        push!(data, u, v)
    end
    return (; index = idx, data, kept = length(idx) ÷ 2, dropped, ratio = r)
end

"""
    cy_noisy(data, rel_sd; seed = 1) -> (noisy, sigma)

Additive Gaussian noise, one independent draw per entry (u and v entries
alike), standard deviation sigma = rel_sd * max |data|, from
Random.MersenneTwister(seed) (the stream is reproducible for a given seed and
Julia version; record both). rel_sd = 0 returns an unchanged copy, sigma = 0.
"""
function cy_noisy(data::AbstractVector, rel_sd::Real; seed::Integer = 1)
    (isfinite(rel_sd) && rel_sd >= 0) || throw(ArgumentError("rel_sd must be >= 0, got $rel_sd"))
    d = Vector{Float64}(data)
    rel_sd == 0 && return d, 0.0
    sigma = Float64(rel_sd) * maximum(abs, d)
    rng = MersenneTwister(seed)
    return d .+ sigma .* randn(rng, length(d)), sigma
end

# ------------------------------------------------------------------ fit state
mutable struct CYFit
    case::Any
    s::Any
    map::FVLawParameters
    ws::Any
    m::Union{Nothing,CYWindowMisfit}
    U::Any
    Ubest::Any
    fbest::Float64
    atol::Float64
    solved::Bool
    xlast::Vector{Float64}
    oklast::Bool
    n_eval::Int
    n_fail::Int
    n_grad::Int
    newton_its::Int
    t_newton::Float64
    t_grad::Float64
    fitG::Bool                  # body force G = exp(x[5]) is a fit unknown
    srcmap::FVUniformSource     # x-momentum source map (G)
    wsG::Any                    # adjoint workspace of srcmap (lazy)
    G::Float64                  # body force currently in F.s.prob.src
end

"""
    cy_fit_setup(case; atol = cy_atol(case), fit_G = false) -> CYFit

One Newton solver for the whole fit (pattern, colouring and symbolic analysis
built once, the law swapped by fv_set_params!), the state on the backend.
`case` must have a Carreau-Yasuda law. `fit_G = true`: x has a fifth entry
ln G and every solve also writes G into the x-momentum source (the Newton
tolerance stays cy_atol(case), i.e. scaled with the case G).
"""
function cy_fit_setup(case; atol = cy_atol(case), fit_G::Bool = false)
    case.theta === nothing && throw(ArgumentError("the fit needs a Carreau-Yasuda case"))
    s = cy_solver(case)
    U = case.backend.to(zeros(fv_nunknowns(case.prob)))
    return CYFit(case, s, FVLawParameters(5), nothing, nothing, U, copy(U), Inf, Float64(atol), false,
                 Float64[], false, 0, 0, 0, 0, 0.0, 0.0, fit_G, FVUniformSource(1), nothing, case.G)
end

"Number of fit variables (4, or 5 with the body force)."
cy_nx(F::CYFit) = F.fitG ? 5 : 4

function cy_check_x(F::CYFit, x)
    length(x) == cy_nx(F) ||
        throw(DimensionMismatch("x has $(length(x)) entries, the fit has $(cy_nx(F)) unknowns"))
    return nothing
end

"Write the body force G (x-momentum source of every cell) into the solver problem."
function cy_set_G!(F::CYFit, G::Real)
    fv_set_params!(F.s, F.srcmap, [Float64(G)])
    F.G = Float64(G)
    return F
end

"Set the law (and G when fitted) at x and solve (warm when a state exists). Returns (ok, iterations)."
function cy_solve_at!(F::CYFit, x)
    cy_check_x(F, x)
    fv_set_params!(F.s, F.map, cy_theta(x))
    F.fitG && cy_set_G!(F, cy_G(x))
    t = @elapsed ok, its, _ = cy_newton!(F.s, F.U, F.solved ? F.Ubest : nothing, F.atol;
                                         warm = F.solved, sync = F.case.backend.sync)
    F.t_newton += t
    F.newton_its += its
    ok && (F.solved = true)
    return ok, its
end

"""
    cy_continue!(F, x_from, x_to; steps = 8) -> Bool

Homotopy in x from the converged state at x_from to x_to, warm-started, step
halved on failure (at most 8 halvings). Leaves F.U converged at x_to on success.
"""
function cy_continue!(F::CYFit, x_from, x_to; steps::Integer = 8)
    s_done = 0.0; ds = 1 / steps; halvings = 0
    copyto!(F.Ubest, F.U)
    while s_done < 1
        s_try = min(1.0, s_done + ds)
        x = x_from .+ s_try .* (x_to .- x_from)
        ok, its = cy_solve_at!(F, x)
        if ok
            s_done = s_try
            copyto!(F.Ubest, F.U)
            @printf("   continuation s = %.4f  newton it %d\n", s_done, its)
        else
            copyto!(F.U, F.Ubest)
            halvings += 1
            halvings > 8 && return false
            ds /= 2
            @printf("   continuation step failed at s = %.4f, step halved to %.4g\n", s_try, ds)
        end
        flush(stdout)
    end
    return true
end

"""
    cy_true_state!(F, x_true; x_easy = CY_X_EASY, steps = 8) -> Ustar

Solve the near-Newtonian law x_easy from rest and continue to x_true; returns
a copy of the converged state (F.U is left there). With fit_G, a 4-entry
x_easy is solved at the true G (ln G = x_true[5]).
"""
function cy_true_state!(F::CYFit, x_true; x_easy = CY_X_EASY, steps::Integer = 8)
    F.fitG && length(x_easy) == 4 && (x_easy = vcat(x_easy, x_true[5]))
    ok, its = cy_solve_at!(F, x_easy)
    ok || error("Newton from rest failed at the near-Newtonian law x = $x_easy")
    @printf("   solved x_easy from rest: newton it %d\n", its)
    cy_continue!(F, x_easy, x_true; steps) || error("continuation to the true law failed")
    return copy(F.U)
end

"""
    cy_twin_data!(F, x_true, x_start; x_easy = CY_X_EASY, steps = 8) -> (Ustar, Ustart)

Twin data at x_true and the converged start state at x_start: solve the
near-Newtonian law x_easy from rest, continue to x_true (data state), then to
x_start (fit start). F.U is left at x_start; F.Ubest = Ustart, F.fbest = Inf.
With fit_G, a 4-entry x_easy is solved at the true G (ln G = x_true[5]) and
the continuation to x_start moves the law and ln G together.
"""
function cy_twin_data!(F::CYFit, x_true, x_start; x_easy = CY_X_EASY, steps::Integer = 8)
    Ustar = cy_true_state!(F, x_true; x_easy, steps)
    cy_continue!(F, x_true, x_start; steps) || error("continuation to the start law failed")
    Ustart = copy(F.U)
    copyto!(F.Ubest, Ustart)
    F.fbest = Inf
    return Ustar, Ustart
end

"Objective at x (Inf when x is invalid or Newton fails); leaves U converged at x."
function cy_fval!(F::CYFit, x)
    theta = cy_theta(x)
    F.n_eval += 1
    F.xlast = copy(x); F.oklast = false
    if !cy_valid(theta) || (F.fitG && !(isfinite(cy_G(x)) && cy_G(x) > 0))
        F.n_fail += 1
        return Inf
    end
    ok, _ = cy_solve_at!(F, x)
    if !ok
        F.n_fail += 1
        return Inf
    end
    J, _ = cy_loss(F.m, F.U)
    F.oklast = isfinite(J)
    if J < F.fbest
        F.fbest = J
        copyto!(F.Ubest, F.U)
    end
    return J
end

"""
    cy_source_cotangent!(F, λ) -> Float64

dJ/dG = -λ' dR/dG at F.U for a given adjoint state λ (device vector): the
package's parameter-dual contraction of FVUniformSource(1) (one residual
evaluation with a dual source, no linear solve), at the G currently in the
solver problem. Equals h^2 sum of λ over the u rows of the non-solid cells.
"""
function cy_source_cotangent!(F::CYFit, λ)
    F.wsG === nothing && (F.wsG = fv_adjoint_workspace(F.s, F.srcmap; chunk = 1))
    copyto!(F.wsG.λ, λ)
    cot = KrakeNN._fv_param_cotangent!(F.wsG, F.srcmap, F.s, F.U, [F.G])
    return Float64(cot[1])
end

"""
Adjoint gradient dJ/dtheta (5 entries, theta order) at the converged state F.U:
analytic dJ/dU of the window misfit, then fv_steady_adjoint with
FVLawParameters (re-assembly + refactorisation at U, one transposed solve,
law-parameter contraction). The misfit has no explicit theta dependence.
With fit_G a sixth entry dJ/dG is appended, contracted from the same adjoint
state (cy_source_cotangent!): still one transposed solve per gradient.
"""
function cy_theta_gradient!(F::CYFit, theta)
    F.ws === nothing && (F.ws = fv_adjoint_workspace(F.s, F.map; chunk = 4))
    J, gU = cy_loss_grad_u(F.m, F.U, length(F.U))
    gG = NaN
    t = @elapsed begin
        cot, st = fv_steady_adjoint(F.s, F.U, gU; params = F.map, θ = theta, ws = F.ws)
        F.fitG && (gG = cy_source_cotangent!(F, st.λ))
        F.case.backend.sync()
    end
    F.t_grad += t
    F.n_grad += 1
    g = Vector{Float64}(Array(cot))
    return J, (F.fitG ? push!(g, gG) : g)
end

"dJ/dx at x (re-solves if the last evaluation was elsewhere)."
function cy_fgrad!(F::CYFit, x)
    (F.oklast && F.xlast == x) || (isfinite(cy_fval!(F, x)) || error("gradient requested at a failed point"))
    _, g = cy_theta_gradient!(F, cy_theta(x))
    F.fitG || return cy_chain(x, g)
    return push!(cy_chain(x, g), g[6] * cy_G(x))     # dJ/dln G = G dJ/dG
end

"""
    fit_cy(F, x0; maxiter = 60, max_step = [0.3, 0.5, 0.1, 0.5], gtol_rel = 1e-8,
           ftol = 1e-12, ftarget = 1e-14, callback = nothing) -> NamedTuple

Minimise the window misfit over x = (ln eta_inf, ln lambda, n, a), eta0 = 1
fixed (plus ln G when F.fitG; a 4-entry max_step then gets 0.3 for ln G),
with the BFGS of benchmarks/validation/gnf_calibration/bfgs.jl (the
optimiser of benchmarks/fv3d/v5d_fit_carreau.jl). F.m must hold the data and
F.U a converged state near x0 (warm start). `callback(rec, F)` per accepted
point. Leaves F.U at the optimum.
"""
function fit_cy(F::CYFit, x0; maxiter::Integer = 60, max_step = [0.3, 0.5, 0.1, 0.5],
                gtol_rel = 1e-8, ftol = 1e-12, ftarget = 1e-14, callback = nothing)
    F.m === nothing && throw(ArgumentError("set the misfit data (F.m) before fitting"))
    cy_check_x(F, x0)
    F.fitG && length(max_step) == 4 && (max_step = vcat(max_step, 0.3))
    cb = callback === nothing ? nothing : (rec -> callback(rec, F))
    res = gc_bfgs(x -> cy_fval!(F, x), x -> cy_fgrad!(F, x), x0; maxiter, gtol_rel, ftol, ftarget,
                  xtol = 1e-10, max_step, callback = cb)
    (F.oklast && F.xlast == res.x) || cy_fval!(F, res.x)
    return res
end

# ------------------------------------------------------------------ law metrics
"Max and median of |eta_fit/eta_true - 1| on npts log-spaced shear rates in [lo, hi]."
function cy_law_error(theta_fit, theta_true; lo = 0.1, hi = 10.0, npts = 65)
    gs = 10 .^ range(log10(lo), log10(hi); length = npts)
    e = [abs(cy_eta(theta_fit, g) / cy_eta(theta_true, g) - 1) for g in gs]
    return (; max = maximum(e), median = median(e), lo, hi, npts)
end

# ------------------------------------------------------------------ several flows of one fluid
# Joint fit on K steady flows of the same fluid driven by different body forces
# G_1..G_K (run_twin_fit.jl, CYFIT_FORCES). One flow visits a narrow band of
# shear rates, where several Carreau-Yasuda constant sets give nearly the same
# curve; flows at forces a factor apart visit different bands, so their union
# constrains the law over a wider range.
#
# Unknowns x = (ln eta_inf, ln lambda, n, a, ln G_1, ..., ln G_K) (eta0 = 1
# fixed); with fit_G = false only the four law entries, each G_k fixed at its
# true value. Each flow has its own CYFit (same grid and geometry, its own
# Newton solver, state, adjoint workspaces, warm starts, data and misfit
# normalisation sum (d_k)^2), built with fitG = true so that its 5-entry
# x_k = (law, ln G_k) also writes G_k into its own source. Total loss
# J = sum_k J_k; dJ/dlaw = sum_k dJ_k/dlaw, dJ/dln G_k = dJ_k/dln G_k (G_k
# enters flow k only). One adjoint solve per flow per gradient.

mutable struct CYMultiFit
    flows::Vector{CYFit}
    fitG::Bool                  # ln G_k are fit unknowns (else fixed at lnG)
    lnG::Vector{Float64}        # true ln G_k of the flows (used when !fitG)
    xlast::Vector{Float64}
    oklast::Bool
    Jlast::Vector{Float64}      # per-flow loss at the last evaluation
    n_eval::Int
    n_fail::Int
end

"""
    cy_multi_setup(cases; atol_rel = 1e-10, fit_G = true) -> CYMultiFit

One CYFit per case (each case built at its own true body force G_k; the
Newton tolerance of flow k is atol_rel G_k h^2).
"""
function cy_multi_setup(cases; atol_rel::Real = 1e-10, fit_G::Bool = true)
    flows = CYFit[cy_fit_setup(c; atol = cy_atol(c; atol_rel), fit_G = true) for c in cases]
    return CYMultiFit(flows, fit_G, [log(c.G) for c in cases], Float64[], false,
                      fill(NaN, length(cases)), 0, 0)
end

cy_nflows(M::CYMultiFit) = length(M.flows)
cy_nx(M::CYMultiFit) = 4 + (M.fitG ? cy_nflows(M) : 0)
function cy_check_x(M::CYMultiFit, x)
    length(x) == cy_nx(M) ||
        throw(DimensionMismatch("x has $(length(x)) entries, the joint fit has $(cy_nx(M)) unknowns"))
    return nothing
end
"5-entry x of flow k (law, ln G_k) from the joint x."
cy_flow_x(M::CYMultiFit, x, k::Integer) = vcat(x[1:4], M.fitG ? x[4 + k] : M.lnG[k])
"Body forces G_k at the joint x."
cy_forces(M::CYMultiFit, x) = [exp(cy_flow_x(M, x, k)[5]) for k in 1:cy_nflows(M)]
"Noise seed of flow k derived from the run seed (flow k = 1..K)."
cy_flow_seed(seed::Integer, k::Integer) = 1000 * seed + k

"Joint objective at x: sum of the per-flow losses (Inf if any flow fails)."
function cy_multi_fval!(M::CYMultiFit, x)
    cy_check_x(M, x)
    M.n_eval += 1
    M.xlast = copy(x); M.oklast = false
    fill!(M.Jlast, NaN)
    J = 0.0
    for (k, F) in enumerate(M.flows)
        Jk = cy_fval!(F, cy_flow_x(M, x, k))
        M.Jlast[k] = Jk
        if !isfinite(Jk)
            M.n_fail += 1
            return Inf
        end
        J += Jk
    end
    M.oklast = true
    return J
end

"Joint gradient dJ/dx (re-solves if the last evaluation was elsewhere)."
function cy_multi_fgrad!(M::CYMultiFit, x)
    (M.oklast && M.xlast == x) ||
        (isfinite(cy_multi_fval!(M, x)) || error("gradient requested at a failed point"))
    g = zeros(cy_nx(M))
    for (k, F) in enumerate(M.flows)
        gk = cy_fgrad!(F, cy_flow_x(M, x, k))       # (law 4, ln G_k)
        g[1:4] .+= gk[1:4]
        M.fitG && (g[4 + k] = gk[5])
    end
    return g
end

"""
    cy_true_state_from!(F, x_true; steps = 8, from = nothing) -> Ustar

cy_true_state! (near-Newtonian law from rest at G_k, continuation to x_true);
if that route fails and `from = (U0, x0)` is given (a converged state U0 of
the same grid at the 5-entry x0, e.g. the previous flow), continue from it in
(law, ln G) to x_true instead. F must have fitG = true.
"""
function cy_true_state_from!(F::CYFit, x_true; steps::Integer = 8, from = nothing)
    F.fitG || throw(ArgumentError("cy_true_state_from! needs a CYFit with fitG = true"))
    try
        return cy_true_state!(F, x_true; steps)
    catch e
        (e isa ErrorException && from !== nothing) || rethrow()
        U0, x0 = from
        @printf("   from-rest route failed (%s): continuation in (law, ln G) from the previous flow, G %.6g -> %.6g\n",
                e.msg, exp(x0[5]), exp(x_true[5]))
        flush(stdout)
        copyto!(F.U, U0); copyto!(F.Ubest, U0)
        F.solved = true
        ok, _ = cy_solve_at!(F, x0)
        ok || error("the previous-flow state does not converge on this solver at x0 = $x0")
        cy_continue!(F, x0, x_true; steps) || error("continuation in ln G to the true flow failed")
        return copy(F.U)
    end
end

"""
    cy_multi_twin_data!(M, x_true, x_start; steps = 8) -> Ustars

For each flow k (in order): true state at cy_flow_x(M, x_true, k) (from rest,
or continued from the previous flow if that fails), then continuation to its
start cy_flow_x(M, x_start, k). Returns the fit-grid true states; each F.U is
left at its start (F.Ubest = start state, F.fbest = Inf).
"""
function cy_multi_twin_data!(M::CYMultiFit, x_true, x_start; steps::Integer = 8)
    cy_check_x(M, x_true); cy_check_x(M, x_start)
    Ustars = Any[]
    prev = nothing
    for (k, F) in enumerate(M.flows)
        xt = cy_flow_x(M, x_true, k); xs = cy_flow_x(M, x_start, k)
        @printf("   flow %d (G true %.6g): true state\n", k, exp(xt[5])); flush(stdout)
        Ustar = cy_true_state_from!(F, xt; steps, from = prev)
        prev = (copy(Ustar), xt)
        cy_continue!(F, xt, xs; steps) || error("flow $k: continuation to the start failed")
        copyto!(F.Ubest, F.U)
        F.fbest = Inf
        push!(Ustars, Ustar)
    end
    return Ustars
end

"""
    fit_cy_multi(M, x0; maxiter = 60, max_step = [0.3, 0.5, 0.1, 0.5], lnG_step = 0.3,
                 gtol_rel = 1e-8, ftol = 1e-12, ftarget = 1e-14, callback = nothing)

BFGS on the joint loss (same optimiser and law step caps as fit_cy, cap
lnG_step on each ln G_k). Every F.m must hold its data and every F.U a
converged state near x0. `callback(rec, M)` per accepted point.
"""
function fit_cy_multi(M::CYMultiFit, x0; maxiter::Integer = 60, max_step = [0.3, 0.5, 0.1, 0.5],
                      lnG_step::Real = 0.3, gtol_rel = 1e-8, ftol = 1e-12, ftarget = 1e-14,
                      callback = nothing)
    any(F -> F.m === nothing, M.flows) && throw(ArgumentError("set the misfit data of every flow before fitting"))
    cy_check_x(M, x0)
    cap = M.fitG ? vcat(max_step, fill(Float64(lnG_step), cy_nflows(M))) : collect(max_step)
    cb = callback === nothing ? nothing : (rec -> callback(rec, M))
    res = gc_bfgs(x -> cy_multi_fval!(M, x), x -> cy_multi_fgrad!(M, x), x0; maxiter, gtol_rel, ftol,
                  ftarget, xtol = 1e-10, max_step = cap, callback = cb)
    (M.oklast && M.xlast == res.x) || cy_multi_fval!(M, res.x)
    return res
end

# ------------------------------------------------------------------ cell shear rate
"""
    cy_cell_shear_rate(case, U, uindex) -> (gamma, method)

Shear rate gamma = sqrt(2 S:S) (S = symmetric velocity gradient, no eps) at
the cells whose u unknown is listed in `uindex` (e.g. the u entries of a
misfit index), from the state U (host or device) of `case`.

Method "solver cell gradient": the solver's own cell gradient
KrakeNN._fv_cell_grad (face values / h, with the immersed quadratic ghost at
cut faces; the gradient the FV energy heating term uses,
src/methods/inc_ns/fv_energy.jl:389-394), on the host problem case.prob. The
face viscosity of the residual uses face gradients, so this cell value is
a close proxy, not the exact argument of eta. If that internal call throws
(signature change), falls back to "cell-centre differences": central
differences of the cell-centre u, v (periodic in x), one-sided next to a solid
cell, 0 if both neighbours are solid.
"""
function cy_cell_shear_rate(case, U, uindex::AbstractVector{<:Integer})
    prob = case.prob
    g = prob.grid
    Uh = Vector{Float64}(Array(U))
    cell = Dict(fv_index(g, i, j, 1) => (i, j) for j in 1:case.Ny, i in 1:case.Nx)
    cells = [cell[k] for k in uindex]
    gam(ux, uy, vx, vy) = (sxy = (uy + vx) / 2; sqrt(2 * (ux^2 + vy^2 + 2sxy^2)))
    try
        qcut, wvel, closure = KrakeNN._fv_immersed_args(prob.immersed)
        gamma = map(cells) do (i, j)
            gP = KrakeNN._fv_cell_grad(Uh, prob.tag, prob.bvel, g, i, j, qcut, wvel, closure)
            gam(gP[1], gP[2], gP[3], gP[4])
        end
        return Vector{Float64}(gamma), "solver cell gradient (KrakeNN._fv_cell_grad)"
    catch e
        @printf("   cy_cell_shear_rate: solver cell gradient unavailable (%s), using cell-centre differences\n",
                sprint(showerror, e))
    end
    u, v, _ = fv_fields(prob, Uh)
    S = case.solid; h = case.h; Nx, Ny = case.Nx, case.Ny
    function d(f, i, j, dir)
        if dir == 1
            ip = i == Nx ? 1 : i + 1; im = i == 1 ? Nx : i - 1
            a, b = (ip, j), (im, j)
        else
            a, b = (i, j + 1), (i, j - 1)
        end
        okp = 1 <= a[2] <= Ny && !S[a...]; okm = 1 <= b[2] <= Ny && !S[b...]
        okp && okm && return (f[a...] - f[b...]) / 2h
        okp && return (f[a...] - f[i, j]) / h
        okm && return (f[i, j] - f[b...]) / h
        return 0.0
    end
    gamma = [gam(d(u, i, j, 1), d(u, i, j, 2), d(v, i, j, 1), d(v, i, j, 2)) for (i, j) in cells]
    return gamma, "cell-centre differences"
end

"min, 5 % quantile, median, 95 % quantile, max of a shear-rate sample."
cy_range_stats(gamma) = (; min = minimum(gamma), p05 = quantile(gamma, 0.05), median = median(gamma),
                         p95 = quantile(gamma, 0.95), max = maximum(gamma), cells = length(gamma))
