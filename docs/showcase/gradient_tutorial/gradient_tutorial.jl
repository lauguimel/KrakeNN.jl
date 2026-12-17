#!/usr/bin/env julia
# Docs tutorial "How the gradient is computed" (docs/src/users/
# how-the-gradient-is-computed.md): the gradient of a velocity misfit with
# respect to the viscosity of a 2D channel, computed four ways. CPU, Float64,
# small grid, a few seconds.
#
# Case. 2D steady finite-volume channel of height 1, GT_NX × GT_NY cells,
# periodic along x, no-slip walls at y = 0 and y = 1, uniform body force 1
# along x, Stokes residual (conv = false). Uniform kinematic viscosity ν, the
# only parameter: θ = [ν] (FVUniformViscosity).
#
# Data. The u profile of the same channel at ν = GT_NU_TRUE, column i = 1, all
# cells across, plus Gaussian noise of standard deviation GT_NOISE × max u
# (seed GT_SEED). Misfit J(ν) = ½ Σ_k (u_k(ν) − d_k)² (FVStateObs).
#
# Gradient at ν = GT_NU, four ways:
#   1. adjoint     fv_steady_gradient: one transposed solve (∂R/∂u)ᵀ λ = ∂J/∂u,
#                  then dJ/dν = −λᵀ ∂R/∂ν.
#   2. adjoint, by hand: build ∂J/∂u = u − d at the measured cells, call
#                  fv_steady_adjoint, read λ.
#   3. tangent     fv_steady_tangent: one solve (∂R/∂u) du = −(∂R/∂ν) δν, then
#                  dJ = (∂J/∂u) · du. One such solve per parameter.
#   4. finite difference: central, re-solving the flow at ν ± GT_FD_STEP × ν.
# Exact reference. With conv = false the discrete equations are linear in
# (u, p) and ν multiplies the viscous term only, so the discrete solution obeys
# u(ν) = u(1)/ν exactly. Hence du/dν = −u/ν and
#   dJ/dν = −(1/ν) Σ_k (u_k − d_k) u_k,
# exact for the discrete problem (no truncation error), used to judge 1–4.
#
# Run (no PBS needed; from the repository root):
#   julia -C x86-64-v3 --project=docs/showcase/gradient_tutorial -e 'using Pkg; Pkg.instantiate()'
#   julia -C x86-64-v3 --project=docs/showcase/gradient_tutorial docs/showcase/gradient_tutorial/gradient_tutorial.jl
# -C x86-64-v3 is needed on Aqua CPUs (AVX-512: native Julia 1.12 code can
# crash or give wrong adjoints); it is harmless elsewhere. On Aqua, run it
# inside a job (e.g. an interactive one), not on the login node.
#
# Settings (environment variables, defaults in brackets): GT_NX [4], GT_NY
# [32], GT_NU_TRUE [0.1], GT_NU [0.15], GT_NOISE [0.01], GT_SEED [1],
# GT_FD_STEP [1e-4], GT_OUT [<this folder>/output].
#
# Output: GT_OUT/gradient_tutorial_results.txt (the same lines are printed).

using KrakeNN, LinearAlgebra, Printf, Random

envnum(T, k, d) = parse(T, get(ENV, k, string(d)))
const GT_NX = envnum(Int, "GT_NX", 4)
const GT_NY = envnum(Int, "GT_NY", 32)
const GT_NU_TRUE = envnum(Float64, "GT_NU_TRUE", 0.1)
const GT_NU = envnum(Float64, "GT_NU", 0.15)
const GT_NOISE = envnum(Float64, "GT_NOISE", 0.01)
const GT_SEED = envnum(Int, "GT_SEED", 1)
const GT_FD_STEP = envnum(Float64, "GT_FD_STEP", 1e-4)
const GT_OUT = get(ENV, "GT_OUT", joinpath(@__DIR__, "output"))

# Step 1. The problem: R(u, ν) = 0 on a periodic channel.
channel(nu) = fv_steady_problem(GT_NX, GT_NY; h = 1 / GT_NY, nu, conv = false,
                                bc = (W = :periodic, E = :periodic, S = :wall, N = :wall),
                                source = (x, y) -> (1.0, 0.0, 0.0))

# Step 2. The forward solve (Newton; the factors of ∂R/∂u are kept).
function solve!(s, U)
    st = fv_newton!(s, U; atol = 1e-12, rtol = 0.0)
    st.converged || error("Newton did not converge: ", st)
    return U
end

function main()
    mkpath(GT_OUT)
    lines = String[]
    say(x...) = (l = string(x...); println(l); push!(lines, l))

    # Synthetic data at the true viscosity.
    ptrue = channel(GT_NU_TRUE)
    Utrue = solve!(fv_newton_solver(ptrue), zeros(fv_nunknowns(ptrue)))
    profile = LineProfile(:u, [(1, j) for j in 1:GT_NY])
    clean = fv_obs_values(FVStateObs(ptrue, profile, zeros(GT_NY)), Utrue)
    rng = MersenneTwister(GT_SEED)
    data = clean .+ GT_NOISE * maximum(clean) .* randn(rng, GT_NY)

    # Step 3. The misfit J = ½ Σ (u_k − d_k)² on the same cells.
    prob = channel(GT_NU)
    obj = FVStateObs(prob, profile, data)
    map = FVUniformViscosity()
    θ = [GT_NU]

    s = fv_newton_solver(prob)
    U = solve!(s, zeros(fv_nunknowns(prob)))
    u = fv_obs_values(obj, U)
    J = fv_objective(obj, U, prob)

    # Exact reference for this discrete problem.
    exact = -sum((u .- data) .* u) / GT_NU

    # 1. Adjoint, one call.
    t = @elapsed r = fv_steady_gradient(s, U, θ, obj; params = map)
    g_adj = r.grad[1]

    # 2. Adjoint by hand: ∂J/∂u, then the transposed solve.
    gU = zeros(length(U))
    for (k, q) in enumerate(obj.index[1, :])
        gU[q] = u[k] - data[k]
    end
    cot, st = fv_steady_adjoint(s, U, gU; params = map, θ)
    g_hand = cot[1]

    # 3. Tangent (forward) sensitivity along δν = 1.
    dU = fv_steady_tangent(s, U, θ, [1.0]; params = map)
    g_tan = dot(gU, Array(dU))

    # 4. Central finite difference: two more flow solves.
    sfd = fv_newton_solver(prob)
    Jat(ν) = (fv_set_params!(sfd, map, [ν]); V = solve!(sfd, copy(U)); fv_objective(obj, V, prob))
    δ = GT_FD_STEP * GT_NU
    g_fd = (Jat(GT_NU + δ) - Jat(GT_NU - δ)) / (2δ)

    rel(g) = abs(g - exact) / abs(exact)
    say("# gradient_tutorial results")
    say(@sprintf("grid %d x %d, nu_true = %.4g, nu = %.4g, noise = %.3g, seed = %d",
                 GT_NX, GT_NY, GT_NU_TRUE, GT_NU, GT_NOISE, GT_SEED))
    say(@sprintf("J(nu)                         = %.10e", J))
    say(@sprintf("exact  -(1/nu) sum (u-d) u    = %.10e", exact))
    say(@sprintf("adjoint (fv_steady_gradient)  = %.10e   rel. diff %.2e   %.3f s", g_adj, rel(g_adj), t))
    say(@sprintf("adjoint by hand (lambda)      = %.10e   rel. diff %.2e", g_hand, rel(g_hand)))
    say(@sprintf("tangent (fv_steady_tangent)   = %.10e   rel. diff %.2e", g_tan, rel(g_tan)))
    say(@sprintf("central difference, step %.1e = %.10e   rel. diff %.2e", δ, g_fd, rel(g_fd)))
    say(@sprintf("adjoint residual |J^T lambda - dJ/du|_inf = %.2e", st.residual_inf))
    say(@sprintf("|lambda|_inf = %.4e, nonzero entries %d of %d",
                 norm(st.λ, Inf), count(!iszero, Array(st.λ)), length(st.λ)))

    path = joinpath(GT_OUT, "gradient_tutorial_results.txt")
    open(path, "w") do io
        foreach(l -> println(io, l), lines)
    end
    println("wrote ", path)
end

main()
