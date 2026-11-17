# Steady FV Carreau-Yasuda constriction (benchmarks/fv_constriction_cy): curved
# immersed profile walls in a padded periodic channel, law-parameter adjoint,
# twin recovery smoke. CPU, Float64, coarse grids (h = 1/8, 1/16).
#
# Gates:
# (a) builder: solid tags symmetric about y = mid-height and about x = 4; fluid
#     area within 2 % of 8*4 - pi*1.5^2; padding bands solid; no cut on the
#     periodic seam faces; two M3 body/region pairs.
# (b) flat padded walls (no bump), Newtonian, body force: plane Poiseuille
#     u = G/(2 eta0) (y - y0)(4 - (y - y0)). The quadratic ghost and the FV
#     Laplacian are exact for a quadratic profile with the walls on faces, so
#     the error may be at round-off on both grids; the gate is "max relative
#     error <= 1e-9 on both grids, or it decreases by >= 3.5 from h to h/2".
#     Seam: first and last cell columns identical, v = 0.
# (c) adjoint gradient of the window misfit w.r.t. (eta_inf, lambda, a, n) at
#     the true law with a perturbed target vs central differences (relative
#     step 1e-4), relative error <= 1e-5 per component; the analytic-dJ/dU path
#     equals fv_steady_gradient with the equivalent FVStateObs.
# (d) twin recovery smoke: start 10 % off the truth, 15 BFGS iterations reduce
#     the loss by >= 1e3.
using KrakeNN, Test, LinearAlgebra, Printf
isdefined(@__MODULE__, :constriction_problem) ||
    include(joinpath(@__DIR__, "..", "..", "benchmarks", "fv_constriction_cy", "common.jl"))

@testset "FV constriction Carreau-Yasuda" begin
    @testset "(a) builder: symmetry, area, padding, seam" begin
        for h in (1 / 8, 1 / 16)
            case = constriction_problem(; h)
            S = case.solid
            Nx, Ny, P = case.Nx, case.Ny, case.P
            @test size(S) == (Nx, Ny)
            @test all(S[i, j] == S[i, Ny + 1 - j] for i in 1:Nx, j in 1:Ny)
            @test all(S[i, j] == S[Nx + 1 - i, j] for i in 1:Nx, j in 1:Ny)
            area = count(.!S) * case.h^2
            exact = cy_exact_area()
            @info "constriction fluid area" h area exact relative = area / exact - 1
            @test abs(area / exact - 1) <= 0.02
            @test all(S[:, 1:P]) && all(S[:, Ny-P+1:Ny])
            # seam columns: flat-channel pattern, identical, no cut on the seam faces
            flat = [j <= P || j > Ny - P for j in 1:Ny]
            @test S[1, :] == flat && S[Nx, :] == flat
            @test all(iszero, case.ib.qcut[1, Nx, :]) && all(iszero, case.ib.qcut[2, 1, :])
            @test count(>(0), case.ib.qcut) > 0
            @test case.ib.surface !== nothing && case.ib.surface.open_walls
            @test KrakeNN._fv_npairs(case.prob.immersed) == 2
            # cut points lie on the polyline walls
            k_err = 0.0
            for j in 1:Ny, i in 1:Nx, d in 1:4
                q = case.ib.qcut[d, i, j]; q > 0 || continue
                x = (i - 0.5 + q * ((d == 1) - (d == 2))) * case.h
                y = (j - 0.5 + q * ((d == 3) - (d == 4))) * case.h
                w = case.walls[case.ib.surface.wall[d, i, j]]
                k_err = max(k_err, abs(y - KrakeNN._fv_profile_y(w, x)))
            end
            @test k_err <= 1e-12
        end
    end

    @testset "(b) flat padded walls: plane Poiseuille and seam" begin
        errs = Float64[]
        for h in (1 / 8, 1 / 16)
            case = constriction_problem(; h, law = nothing, bump = false)
            s, U, ok, its = cy_solve_rest(case; atol = cy_atol(case; atol_rel = 1e-12))
            @test ok
            u, v, _ = fv_fields(case.prob, U)
            fl = .!case.solid
            ue = [(y = (j - 0.5) * case.h - case.y0; case.G / (2CY_ETA0) * y * (CY_HEIGHT - y))
                  for i in 1:case.Nx, j in 1:case.Ny]
            umax = maximum(ue[fl])
            e = maximum(abs.(u[fl] .- ue[fl])) / umax
            push!(errs, e)
            @info "plane Poiseuille" h newton_iterations = its rel_max_err = e umax
            @test maximum(abs.(v[fl])) <= 1e-9 * umax
            @test maximum(abs.(u[1, :] .- u[case.Nx, :])) <= 1e-12 * umax
            @test maximum(abs.(u .- u[1:1, :])) <= 1e-12 * umax
        end
        ratio = errs[1] / max(errs[2], floatmin())
        @info "plane Poiseuille error ratio h -> h/2" errs ratio
        @test all(<=(1e-9), errs) || ratio >= 3.5
    end

    @testset "(c) law gradient vs central differences" begin
        case = constriction_problem(; h = 1 / 8)
        F = cy_fit_setup(case; atol = cy_atol(case; atol_rel = 1e-12))
        ok, _ = cy_solve_at!(F, CY_X_EASY)
        @test ok
        @test cy_continue!(F, CY_X_EASY, CY_X_TRUE; steps = 6)
        Ustar = copy(F.U)
        idx = cy_window(case)
        d = Array(Ustar)[idx]
        dmax = maximum(abs, d)
        target = d .+ 0.05dmax .* sin.(0.37 .* (1:length(d)))
        F.m = CYWindowMisfit(idx, target)
        theta = copy(CY_THETA_TRUE)
        J0, g = cy_theta_gradient!(F, theta)
        @test J0 > 0 && all(isfinite, g)
        # same gradient through the package objective path
        ref = fv_steady_gradient(F.s, F.U, theta, cy_stateobs(F.m); params = F.map, ws = F.ws)
        @test abs(ref.J - J0) <= 1e-12 * J0
        @test norm(ref.grad[2:5] - g[2:5]) <= 1e-10 * norm(g[2:5])
        for k in 2:5
            # central differences at two steps, Richardson-extrapolated (O(step^4))
            function central(step)
                vals = Float64[]
                for sgn in (-1, 1)
                    th = copy(theta); th[k] += sgn * step
                    fv_set_params!(F.s, F.map, th)
                    V = copy(Ustar)
                    ok, _, _ = cy_newton!(F.s, V, nothing, F.atol; warm = true)
                    @test ok
                    push!(vals, first(cy_loss(F.m, V)))
                end
                return (vals[2] - vals[1]) / (2step)
            end
            step = 1e-4 * theta[k]
            fd = (4 * central(step / 2) - central(step)) / 3
            rel = abs(fd - g[k]) / max(abs(g[k]), eps())
            @info "law gradient vs FD" parameter = ("eta0", "eta_inf", "lambda", "a", "n")[k] adjoint = g[k] fd rel
            @test rel <= 1e-5
        end
        fv_set_params!(F.s, F.map, theta)
    end

    @testset "(d) twin recovery smoke" begin
        case = constriction_problem(; h = 1 / 8)
        F = cy_fit_setup(case)
        x0 = cy_x_of(1.1 * 0.02, 1.1 * 5.0, 1.1 * 0.7, 1.1 * 2.0)
        Ustar, _ = cy_twin_data!(F, CY_X_TRUE, x0; steps = 6)
        F.m = cy_misfit(case, Ustar)
        J0 = first(cy_loss(F.m, F.U))
        res = fit_cy(F, x0; maxiter = 15,
                     callback = (rec, F) -> @printf("   smoke iter %2d  J %.3e  |g| %.3e\n", rec.iter, rec.f, rec.gnorm))
        @info "twin recovery smoke" J0 J = res.f reduction = J0 / max(res.f, floatmin()) stop = res.stop iterations = res.iterations theta = cy_theta(res.x)
        @test J0 > 0
        @test res.f <= J0 / 1e3
    end
end
