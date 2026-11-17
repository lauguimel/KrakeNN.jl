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

using KrakeNN, LinearAlgebra, Printf, Statistics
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
cy_theta(x) = [CY_ETA0, exp(x[1]), exp(x[2]), x[4], x[3]]
cy_x(theta) = [log(theta[2]), log(theta[3]), theta[5], theta[4]]
cy_x_of(eta_inf, lambda, n, a) = [log(eta_inf), log(lambda), n, a]
# dJ/dx from dJ/dtheta (theta order [eta0, eta_inf, lambda, a, n]).
cy_chain(x, g) = [g[2] * exp(x[1]), g[3] * exp(x[2]), g[5], g[4]]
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
end

"""
    cy_fit_setup(case; atol = cy_atol(case)) -> CYFit

One Newton solver for the whole fit (pattern, colouring and symbolic analysis
built once, the law swapped by fv_set_params!), the state on the backend.
`case` must have a Carreau-Yasuda law.
"""
function cy_fit_setup(case; atol = cy_atol(case))
    case.theta === nothing && throw(ArgumentError("the fit needs a Carreau-Yasuda case"))
    s = cy_solver(case)
    U = case.backend.to(zeros(fv_nunknowns(case.prob)))
    return CYFit(case, s, FVLawParameters(5), nothing, nothing, U, copy(U), Inf, Float64(atol), false,
                 Float64[], false, 0, 0, 0, 0, 0.0, 0.0)
end

"Set the law at x and solve (warm when a state exists). Returns (ok, iterations)."
function cy_solve_at!(F::CYFit, x)
    fv_set_params!(F.s, F.map, cy_theta(x))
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
    cy_twin_data!(F, x_true, x_start; x_easy = CY_X_EASY, steps = 8) -> (Ustar, Ustart)

Twin data at x_true and the converged start state at x_start: solve the
near-Newtonian law x_easy from rest, continue to x_true (data state), then to
x_start (fit start). F.U is left at x_start; F.Ubest = Ustart, F.fbest = Inf.
"""
function cy_twin_data!(F::CYFit, x_true, x_start; x_easy = CY_X_EASY, steps::Integer = 8)
    ok, its = cy_solve_at!(F, x_easy)
    ok || error("Newton from rest failed at the near-Newtonian law x = $x_easy")
    @printf("   solved x_easy from rest: newton it %d\n", its)
    cy_continue!(F, x_easy, x_true; steps) || error("continuation to the true law failed")
    Ustar = copy(F.U)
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
    if !cy_valid(theta)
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
Adjoint gradient dJ/dtheta (5 entries, theta order) at the converged state F.U:
analytic dJ/dU of the window misfit, then fv_steady_adjoint with
FVLawParameters (re-assembly + refactorisation at U, one transposed solve,
law-parameter contraction). The misfit has no explicit theta dependence.
"""
function cy_theta_gradient!(F::CYFit, theta)
    F.ws === nothing && (F.ws = fv_adjoint_workspace(F.s, F.map; chunk = 4))
    J, gU = cy_loss_grad_u(F.m, F.U, length(F.U))
    t = @elapsed begin
        cot, _ = fv_steady_adjoint(F.s, F.U, gU; params = F.map, θ = theta, ws = F.ws)
        F.case.backend.sync()
    end
    F.t_grad += t
    F.n_grad += 1
    return J, Vector{Float64}(Array(cot))
end

"dJ/dx at x (re-solves if the last evaluation was elsewhere)."
function cy_fgrad!(F::CYFit, x)
    (F.oklast && F.xlast == x) || (isfinite(cy_fval!(F, x)) || error("gradient requested at a failed point"))
    _, g = cy_theta_gradient!(F, cy_theta(x))
    return cy_chain(x, g)
end

"""
    fit_cy(F, x0; maxiter = 60, max_step = [0.3, 0.5, 0.1, 0.5], gtol_rel = 1e-8,
           ftol = 1e-12, ftarget = 1e-14, callback = nothing) -> NamedTuple

Minimise the window misfit over x = (ln eta_inf, ln lambda, n, a), eta0 = 1
fixed, with the BFGS of benchmarks/validation/gnf_calibration/bfgs.jl (the
optimiser of benchmarks/fv3d/v5d_fit_carreau.jl). F.m must hold the data and
F.U a converged state near x0 (warm start). `callback(rec, F)` per accepted
point. Leaves F.U at the optimum.
"""
function fit_cy(F::CYFit, x0; maxiter::Integer = 60, max_step = [0.3, 0.5, 0.1, 0.5],
                gtol_rel = 1e-8, ftol = 1e-12, ftarget = 1e-14, callback = nothing)
    F.m === nothing && throw(ArgumentError("set the misfit data (F.m) before fitting"))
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
