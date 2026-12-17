#!/usr/bin/env julia
# Home-page showcase of the KrakeNN.jl docs: a neural network learns a
# viscosity law from synthetic PIV of a 3D duct flow. Illustration, not a
# validation result; every frame is one real iteration of the fit below.
#
# Case (the V5 duct of benchmarks/fv3d, smaller grid): periodic square duct
# Nx × Ny × Nz = 2N × N × N, h = 1/N, uniform x body force, voxel bar on the
# floor (benchmarks/fv3d/v5_common.jl: fv5_obstacle). Truth = steady 3D FV
# Newton solve with a Carreau–Yasuda law (FVLawViscosity of ClassicalLaw).
# Synthetic PIV = the three fitted V5 planes (stereo z-plane through the bar,
# stereo x-plane in the wake, 2C y-plane through the bar centre), windows 2h,
# light sheet, vectors whose footprint touches the bar dropped, Gaussian noise
# 2 % of max |u|, plus the flow rate (1 % noise). Same solver for truth and
# fit (synthetic data, inverse crime accepted for an illustration).
#
# Fit: the choices of V5 stage e (benchmarks/fv3d/v5e_fit_mlp.jl).
# LearnedViscosity(TinyMLP{1,H,L}; monotone = true) in the FVLawViscosity slot,
# input u1 = (ln γ̇ − ln γ_ref)/s with γ_ref = 4 U_b/Ly from the measured flow
# rate (U_b = Q/(Ly Lz)) and s = 2; stress strictly increasing in γ̇; skip slope
# set to s and nu_ref = ν_start γ_ref, so the start is the Newtonian law
# ν = ν_start (2 ν0, the wrong start of stages d and e) with a small network
# part (output weights 0.01). Objective fv5_objective (planes / σ_u² +
# flow-rate term); gradient fv_steady_gradient (discrete adjoint). Optimiser
# (SHOWCASE_OPT): bfgs (default) = gc_bfgs with the stage-e settings (step
# capped at 0.5 per variable, Armijo backtracking, gtol_rel 1e-6, ftol 1e-10),
# one snapshot per accepted iteration; adam = the earlier cosine-decayed Adam
# (60 iterations of it did not recover the law: misfit stalled at 6–11 × the
# noise level, job 28315898). Each Newton solve is warm-started from the
# previous state (fv5_solve!: warm, then best state with pseudo-transient
# continuation, then rest). The law error is measured over the observed shear
# range only (fv5_law_error: 5–95 % quantiles of the truth γ̇ in the plane
# footprints), which at λ = 5 sits mostly in the power-law part of the truth;
# the zero-shear plateau lies outside it and is not constrained by the planes.
#
# Output (SHOWCASE_OUT, default <this folder>/output):
#   static.toml, static_*.bin        case, PIV data, truth plane, law grid
#   snapshots/iter_<k>.toml/.bin     θ, misfit, law curve, plane fields per iteration
#   piv_fit_3d.gif, piv_fit_3d_frame.png   (render_piv_fit.jl)
#
# Environment:
#   SHOWCASE_PROBE=1    truth + ONE fit iteration + render ONE frame, timings
#   SHOWCASE_N (32)     Ny = Nz = N, Nx = 2N
#   SHOWCASE_OPT (bfgs) | adam
#   SHOWCASE_ITERS (120 bfgs, 60 adam) maximum iterations (frames ≤ ITERS + 1;
#                       BFGS may stop earlier on its gradient/objective tests)
#   SHOWCASE_MAX_STEP (0.5)  BFGS step cap per variable
#   SHOWCASE_LR (0.08), SHOWCASE_LR_END (0.008)  Adam step, cosine decay
#   SHOWCASE_H (8), SHOWCASE_L (1)   network width / hidden layers (stage e)
#   SHOWCASE_SCALE (2)  input scale s
#   SHOWCASE_MONOTONE (1)  0 = free network ν = ν_s exp(MLP(u1)), the old setup
#   SHOWCASE_NU_START (2.0)  start law ν = SHOWCASE_NU_START × ν0 (Newtonian)
#   SHOWCASE_SEED (3)   noise seed (and initial weights when SHOWCASE_MONOTONE=0)
#   SHOWCASE_NET_SEED (7)  initial-weight seed of the monotone network (stage e)
#   SHOWCASE_RENDER (1) 0 = compute only (render later with render_piv_fit.jl)
#   FV3D_BACKEND (cuda) | cpu;  FV5_LINSOLVE (krylov: GMRES + Vanka multigrid,
#   the V5 setting) | direct (cuDSS);  other FV5_* knobs of v5_common.jl.
#
# Cost (deduced from the V5 runs, not measured at this size): per iteration one
# warm Newton solve + one adjoint solve, roughly ∝ cells^1.1–1.3 with the Krylov
# solver; GPU memory ∝ cells^(4/3) (≈ 18 GB at N = 48, so a few GB at N = 32).
# Run the probe first and multiply its "fit iteration" time by SHOWCASE_ITERS.

const SHOWCASE_PROBE = get(ENV, "SHOWCASE_PROBE", "0") == "1"
haskey(ENV, "FV3D_BACKEND") || (ENV["FV3D_BACKEND"] = "cuda")
if lowercase(ENV["FV3D_BACKEND"]) == "cuda"
    using CUDA
    CUDA.functional() || error("CUDA not functional")
    using CUDSS
end
const SHOWCASE_REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
isdefined(@__MODULE__, :FV5_COMMON_LOADED) ||
    include(joinpath(SHOWCASE_REPO, "benchmarks", "fv3d", "v5_common.jl"))
include(joinpath(@__DIR__, "render_piv_fit.jl"))

sc_int(name, d) = parse(Int, get(ENV, name, string(d)))
sc_float(name, d) = parse(Float64, get(ENV, name, string(d)))
sc_outdir() = abspath(get(ENV, "SHOWCASE_OUT", joinpath(@__DIR__, "output")))

const SC_TIMES = Dict{String,Float64}()
macro sctime(key, ex)
    quote
        local t0 = time()
        local v = $(esc(ex))
        fv3d_sync()
        SC_TIMES[$(esc(key))] = get(SC_TIMES, $(esc(key)), 0.0) + (time() - t0)
        v
    end
end

function sc_case(N)
    d = Dict{String,Any}("Nx" => 2N, "Ny" => N, "Nz" => N, "nu0" => 0.1, "nuinf" => 0.01,
                         "lambda" => 5.0, "a" => 2.0, "n" => 0.5, "uref" => 0.2,
                         "nu_lat" => 0.2)   # nu_lat: LBM-only key of fv5_case, unused here
    return fv5_case(d)
end

"""Truth: Carreau–Yasuda steady solve from rest (PTC), host fields."""
function sc_truth(c)
    θt = fv5_theta_true(c)
    p = fv5_problem(c, fv5_carreau_visc(θt))
    to = fv3d_to()
    s = fv_newton_solver(p; to, linsolve = fv5_linsolve())
    U = to(KrakeNN._fv_initial_force!(zeros(fv_nunknowns(p)), p))
    ok = false
    for kw in (fv5_newton_ptc(c), fv5_newton_ptc(c; dtau0 = 0.1, maxit = 160))
        fill!(U, 0)
        st = fv_newton!(s, U; kw...)
        fv3d_sync()
        @printf("   truth newton: converged %s, %d iterations, |R|inf %.2e\n", st.converged, st.iterations,
                isempty(st.inf) ? NaN : last(st.inf))
        flush(stdout)
        st.converged && (ok = true; break)
    end
    ok || error("truth solve did not converge")
    u, v, w, _ = fv_fields(s.prob, U)
    solid, _ = fv5_obstacle(c.Nx, c.Ny, c.Nz)
    s = nothing; U = nothing
    fv3d_free()
    return (; u, v, w, solid)
end

"""Synthetic PIV on the three fitted V5 planes + flow rate, as the P tuple of fv5_fit_setup."""
function sc_piv(c, T, rng)
    planes = [pl for pl in fv5_planes(c) if pl.fit]
    ops = fv5_host_ops(c, planes)
    umax = maximum(sqrt.(T.u .^ 2 .+ T.v .^ 2 .+ T.w .^ 2))
    σ = 0.02 * umax
    masks = Matrix{Float64}[]; data = Any[]; clean = Any[]
    for op in ops
        m, _ = fv5_mask_footprint(op, T.solid)
        cl = piv_apply(op, (T.u, T.v, T.w))
        push!(masks, m)
        push!(clean, Tuple(Matrix{Float64}(x .* m) for x in cl))
        push!(data, Tuple(Matrix{Float64}((x .+ σ .* randn(rng, size(x))) .* m) for x in cl))
    end
    Qc = fv5_flow_rate(T.u, T.solid, c.h)
    σQ = 0.01 * abs(Qc)
    Qn = Qc + σQ * randn(rng)
    return (; planes, ops, masks, data, clean, sigma_u = σ, Q = Qn, sigma_Q = σQ, variant = "synthetic",
            meta = Dict{String,Any}("u_max" => umax, "Q_clean" => Qc)), umax
end

# display plane: the 2C y-plane through the bar centre (V5 "y_wake", x–z section)
sc_display_index(P) = findfirst(pl -> pl.name == "y_wake", P.planes)

function sc_fine_op(c, yc)
    pl = PIVPlane(; normal = :y, position = yc, xs = ((1:c.Nx) .- 0.5) .* c.h, ys = ((1:c.Nz) .- 0.5) .* c.h)
    return piv_operator(pl, zeros(c.Nx, c.Ny, c.Nz); h = (c.h, c.h, c.h))
end

"""Initial weights in the TinyMLP layout: O(1) hidden weights, near-zero output (ν ≈ ν_s)."""
function sc_init_theta(H, L, rng)
    θ = Float64[]
    append!(θ, 1.2 .* randn(rng, H)); append!(θ, 0.4 .* randn(rng, H))          # layer 1: W (H×1), b
    for _ in 2:L
        append!(θ, randn(rng, H * H) ./ sqrt(H)); append!(θ, 0.2 .* randn(rng, H))  # W (H×H), b
    end
    append!(θ, 0.01 .* randn(rng, H)); push!(θ, 0.0)                              # output w, b
    return θ
end

"""
Weights the network actually multiplies by, in the plain TinyMLP layout (what
render_piv_fit.jl draws): with `mono`, every weight is softplus(raw) and the
biases are raw; the trailing skip-slope parameter is dropped.
"""
function sc_display_theta(x, H, L, mono)
    nm = 2H + (L - 1) * (H * H + H) + H + 1
    θ = Float64.(x[1:nm])
    mono || return θ
    sp = KrakeNN._law_softplus
    o = 0
    θ[(o + 1):(o + H)] .= sp.(θ[(o + 1):(o + H)]); o += 2H
    for _ in 2:L
        θ[(o + 1):(o + H * H)] .= sp.(θ[(o + 1):(o + H * H)]); o += H * H + H
    end
    θ[(o + 1):(o + H)] .= sp.(θ[(o + 1):(o + H)])
    return θ
end

function sc_write_snapshot(out, k, x, J, nobs, lr, eta, γp, le, c, F, fine, Pd, idx, wall;
                           H, L, mono, extra = Dict{String,Any}())
    u, v, w, _ = fv_fields(F.s.prob, F.U)
    sf = piv_apply(fine, (u, v, w))                    # (u, w) on the plane at cell centres
    sp = piv_apply(Pd.ops[idx], (u, v, w))             # (u, w) at the PIV vectors
    Q = fv5_flow_rate(u, fv5_obstacle(c.Nx, c.Ny, c.Nz)[1], c.h)
    d = joinpath(out, "snapshots")
    fv5_wbin(joinpath(d, @sprintf("iter_%03d.bin", k)), vcat(vec(sf[1]), vec(sf[2]), vec(sp[1]), vec(sp[2])))
    open(joinpath(d, @sprintf("iter_%03d.toml", k)), "w") do io
        r = Dict{String,Any}("iter" => k, "J" => J, "misfit" => 2J / nobs, "lr" => lr,
                             "theta" => sc_display_theta(x, H, L, mono), "theta_raw" => x,
                             "eta" => [eta(x, γ) for γ in γp],
                             "law_err_max" => le.max, "law_err_rms" => le.rms, "Q" => Q, "wall" => wall)
        merge!(r, extra)
        TOML.print(io, r; sorted = true)
    end
end

function sc_write_static(out, c, T, P, umax, gr, γp, ηt, ηs, H, L, nθ, fine, idx, niter, γref, s, νs;
                         optimizer, mono)
    _, ob = fv5_obstacle(c.Nx, c.Ny, c.Nz)
    pl = P.planes[idx].plane
    tf = piv_apply(fine, (T.u, T.v, T.w))
    jc = clamp(floor(Int, pl.position / c.h) + 1, 1, c.Ny)
    fv5_wbin(joinpath(out, "static_truth_plane.bin"), vcat(vec(tf[1]), vec(tf[2])))
    fv5_wbin(joinpath(out, "static_piv.bin"), vcat(vec(P.data[idx][1]), vec(P.data[idx][2]), vec(P.masks[idx])))
    fv5_wbin(joinpath(out, "static_solid_plane.bin"), Float64.(vec(T.solid[:, jc, :])))
    zplane = P.planes[findfirst(q -> q.name == "z_mid", P.planes)].plane
    xplane = P.planes[findfirst(q -> q.name == "x_wake", P.planes)].plane
    st = Dict{String,Any}(
        "Nx" => c.Nx, "Ny" => c.Ny, "Nz" => c.Nz, "h" => c.h, "Lx" => c.Lx, "Ly" => c.Ly, "Lz" => c.Lz,
        "obstacle_lo" => [(first(ob.i) - 1) * c.h, (first(ob.j) - 1) * c.h, (first(ob.k) - 1) * c.h],
        "obstacle_hi" => [last(ob.i) * c.h, last(ob.j) * c.h, last(ob.k) * c.h],
        "plane_y" => pl.position, "piv_xs" => collect(pl.xs), "piv_zs" => collect(pl.ys),
        "piv_window" => collect(pl.window), "fine_xs" => collect(((1:c.Nx) .- 0.5) .* c.h),
        "fine_zs" => collect(((1:c.Nz) .- 0.5) .* c.h), "other_planes" =>
            Dict("z_mid" => zplane.position, "x_wake" => xplane.position),
        "sigma_u" => P.sigma_u, "u_max" => umax, "Q_data" => P.Q, "Q_clean" => P.meta["Q_clean"],
        "nu0" => c.nu0, "lambda" => c.lambda, "theta_true" => fv5_theta_true(c),
        "gamma_lo" => gr.lo, "gamma_hi" => gr.hi, "gamma_grid" => γp, "eta_true" => ηt, "eta_start" => ηs,
        "H" => H, "L" => L, "n_params" => nθ, "n_obs" => fv5_nobs(P), "iterations" => niter,
        "gamma_ref" => γref, "input_scale" => s, "nu_start" => νs, "probe" => SHOWCASE_PROBE,
        "optimizer" => optimizer, "monotone" => mono,
        "layout" => "snapshot theta: effective TinyMLP weights (softplus(raw) for weights when monotone), flat: W1 (H×1) col-major, b1 (H), [W_l (H×H) col-major, b_l (H)] for l = 2..L, w_out (H), b_out; theta_raw: optimiser variables (monotone: + raw skip slope last)",
        "bin_layout" => "Float64 little-endian; plane arrays Nx×Nz (fine) or nsa×nsb (PIV), column-major")
    open(io -> TOML.print(io, st; sorted = true), joinpath(out, "static.toml"), "w")
end

function sc_main()
    fv3d_banner("piv_fit_showcase" * (SHOWCASE_PROBE ? " (probe)" : ""))
    t_all = time()
    out = sc_outdir(); mkpath(joinpath(out, "snapshots"))
    N = sc_int("SHOWCASE_N", FV3D_GPU ? 32 : 8)
    opt = lowercase(get(ENV, "SHOWCASE_OPT", "bfgs"))
    opt in ("bfgs", "adam") || error("SHOWCASE_OPT must be bfgs or adam, got $opt")
    optname = opt == "bfgs" ? "BFGS" : "Adam"
    iters_default = opt == "bfgs" ? 120 : 60
    niter = SHOWCASE_PROBE ? 1 : sc_int("SHOWCASE_ITERS", iters_default)
    H = sc_int("SHOWCASE_H", 8); L = sc_int("SHOWCASE_L", 1)
    mono = get(ENV, "SHOWCASE_MONOTONE", "1") == "1"
    lr0 = sc_float("SHOWCASE_LR", 0.08); lr1 = sc_float("SHOWCASE_LR_END", 0.008)
    rng = MersenneTwister(sc_int("SHOWCASE_SEED", 3))
    c = sc_case(N)
    @printf("   grid %d x %d x %d (%d cells), TinyMLP{1,%d,%d} %s, %s, max iterations %d, linsolve %s\n", c.Nx,
            c.Ny, c.Nz, c.Nx * c.Ny * c.Nz, H, L, mono ? "monotone" : "free", optname, niter,
            get(ENV, "FV5_LINSOLVE", "krylov"))
    flush(stdout)

    T = @sctime "truth solve" sc_truth(c)
    P, umax = @sctime "PIV data" sc_piv(c, T, rng)
    gr = @sctime "shear range" fv5_gamma_range(c, T)
    nobs = fv5_nobs(P)
    @printf("   sigma_u %.3e (2 %% of max |u| %.4f), %d observations + flow rate, observed shear rate %.3g-%.3g (lambda*gamma %.3g-%.3g)\n",
            P.sigma_u, umax, nobs, gr.lo, gr.hi, c.lambda * gr.lo, c.lambda * gr.hi)
    flush(stdout)

    # network law, stage-e parameterisation (v5e_fit_mlp.jl): u1 = (ln γ̇ − ln γ_ref)/s,
    # γ_ref = 4 U_b / Ly from the measured flow rate, s = 2
    s = sc_float("SHOWCASE_SCALE", 2.0)
    epsl = 1e-3                                       # monotonicity margin of LearnedViscosity
    γref = 4 * (P.Q / (c.Ly * c.Lz)) / c.Ly
    shift = log(γref)
    νs = sc_float("SHOWCASE_NU_START", 2.0) * c.nu0
    if mono
        # ν = nu_ref exp(slope u1 + h(u1) − ln γ̇); slope = s and nu_ref = ν_s γ_ref give ν = ν_s exp(h)
        law = LearnedViscosity(TinyMLP{1,H,L}(; shift = (shift,), scale = (s,)); nu_ref = νs * exp(shift),
                               monotone = true, epsilon = epsl)
        θ0 = law_init(law; rng = MersenneTwister(sc_int("SHOWCASE_NET_SEED", 7)))
        θ0[end] = KrakeNN._law_invsoftplus(s - epsl)
    else
        law = LearnedViscosity(TinyMLP{1,H,L}(; shift = (shift,), scale = (s,)); nu_ref = νs, monotone = false)
        θ0 = sc_init_theta(H, L, rng)
    end
    nθ = law_nparams(law)
    length(θ0) == nθ || error("init layout: $(length(θ0)) parameters, law has $nθ")
    eta = (θ, γ) -> KrakeNN.law_value(law, (γ,), θ)
    γwide = γref .* exp.(range(log(1e-4), log(1e4); length = 81))
    valid = θ -> all(isfinite, θ) && all(γ -> (ν = eta(θ, γ); isfinite(ν) && 1e-3νs <= ν <= 1e3νs), γwide)
    γp = fv5_plot_grid(gr; n = 121, pad = 10.0)
    θt = fv5_theta_true(c)
    ηt = [fv5_carreau_eta(θt, γ) for γ in γp]
    idx = sc_display_index(P)
    fine = sc_fine_op(c, P.planes[idx].plane.position)
    sc_write_static(out, c, T, P, umax, gr, γp, ηt, [eta(θ0, γ) for γ in γp], H, L, nθ, fine, idx, niter,
                    γref, s, νs; optimizer = optname, mono)
    @printf("   %d parameters, gamma_ref %.4g, scale %.3g, nu_start %.4g; start law error max %.3f\n", nθ, γref,
            s, νs, fv5_law_error(γ -> eta(θ0, γ), c, gr).max)
    flush(stdout)

    visc = FVLawViscosity(law, copy(θ0); eps = fv5_float("FV5_MLP_EPS", 1e-2))
    F = @sctime "fit setup" fv5_fit_setup(c, P, visc, nθ; thetafun = identity, chain = (x, g) -> g, valid)
    snap(k, x, J, lr; extra = Dict{String,Any}()) =
        sc_write_snapshot(out, k, x, J, nobs, lr, eta, γp, fv5_law_error(γ -> eta(x, γ), c, gr), c, F, fine, P,
                          idx, time() - t_all; H, L, mono, extra = merge(Dict{String,Any}("optimizer" => optname), extra))

    if opt == "bfgs"
        # gc_bfgs calls the callback after the gradient at each accepted point, i.e. while
        # F.U is the converged state at rec.x: the snapshot fields belong to that point
        nf = Ref(0)
        fval = x -> (nf[] += 1;
                     nf[] == 1 ? (@sctime "first solve (rest)" fv5_fval!(F, x)) :
                                 (@sctime "step solve (warm)" fv5_fval!(F, x)))
        fgrad = x -> (@sctime "gradient (adjoint)" fv5_fgrad!(F, x))
        cb = rec -> begin
            α = rec.iter == 0 ? 0.0 : rec.alpha            # "lr" key: BFGS step length (0 at the start)
            @sctime "snapshot" snap(rec.iter, rec.x, rec.f, α;
                                    extra = Dict{String,Any}("grad_inf" => rec.gnorm, "step_inf" => rec.step,
                                                             "backtracks" => rec.backtracks))
            le = fv5_law_error(γ -> eta(rec.x, γ), c, gr)
            @printf("ITER %3d  misfit 2J/N %.4e  law err max %.3f rms %.3f  |g|inf %.3e  step %.3e  alpha %.3g  backtracks %d  evals %d  t %.0f s\n",
                    rec.iter, 2rec.f / nobs, le.max, le.rms, rec.gnorm, rec.step, α, rec.backtracks, F.n_eval,
                    time() - t_all)
            flush(stdout)
        end
        res = gc_bfgs(fval, fgrad, copy(θ0); maxiter = niter, gtol_rel = 1e-6, ftol = 1e-10, xtol = 1e-9,
                      max_step = fill(sc_float("SHOWCASE_MAX_STEP", 0.5), nθ), callback = cb)
        lef = fv5_law_error(γ -> eta(res.x, γ), c, gr)
        @printf("SUMMARY showcase BFGS: stop %s after %d iterations, misfit 2J/N %.4e, law err max %.3f rms %.3f over gamma %.3g-%.3g\n",
                res.stop, res.iterations, 2res.f / nobs, lef.max, lef.rms, gr.lo, gr.hi)
        flush(stdout)
        summary = Dict("stop" => String(res.stop), "iterations" => res.iterations,
                       "J" => res.f, "nobs" => nobs, "law_err_max" => lef.max,
                       "law_err_rms" => lef.rms, "gamma_lo" => gr.lo, "gamma_hi" => gr.hi)
        open(joinpath(out, "summary.toml"), "w") do io
            TOML.print(io, summary; sorted = true)
        end
    else
        x = copy(θ0)
        J = @sctime "first solve (rest)" fv5_fval!(F, x)
        isfinite(J) || error("first solve at the start law failed")
        @sctime "snapshot" snap(0, x, J, lr0)
        @printf("ITER %3d  misfit 2J/N %.4e  law err max %.3f\n", 0, 2J / nobs,
                fv5_law_error(γ -> eta(x, γ), c, gr).max); flush(stdout)

        m = zeros(nθ); v = zeros(nθ); β1, β2 = 0.9, 0.999
        for it in 1:niter
            g = @sctime "gradient (adjoint)" fv5_fgrad!(F, x)
            lr = niter == 1 ? lr0 : lr1 + (lr0 - lr1) * (1 + cos(pi * (it - 1) / (niter - 1))) / 2
            m .= β1 .* m .+ (1 - β1) .* g
            v .= β2 .* v .+ (1 - β2) .* g .^ 2
            step = lr .* (m ./ (1 - β1^it)) ./ (sqrt.(v ./ (1 - β2^it)) .+ 1e-12)
            accepted = false
            for shrink in 0:5
                xn = x .- step ./ 2.0^shrink
                Jn = @sctime "step solve (warm)" fv5_fval!(F, xn)
                if isfinite(Jn)
                    x = xn; J = Jn; accepted = true
                    shrink > 0 && @printf("   step accepted after %d halvings\n", shrink)
                    break
                end
            end
            if !accepted
                println("   no admissible step at iteration $it: stopping the fit")
                break
            end
            @sctime "snapshot" snap(it, x, J, lr)
            @printf("ITER %3d  misfit 2J/N %.4e  law err max %.3f  lr %.4f  t %.0f s\n", it, 2J / nobs,
                    fv5_law_error(γ -> eta(x, γ), c, gr).max, lr, time() - t_all)
            flush(stdout)
        end
    end
    n_grad = F.n_grad; n_eval = F.n_eval
    @printf("SUMMARY showcase fit: %s\n", fv5_counter_line(F)); flush(stdout)
    F = nothing; fv3d_free()

    if get(ENV, "SHOWCASE_RENDER", "1") == "1"
        if SHOWCASE_PROBE
            # two single frames: the first includes CairoMakie compilation, the second is the per-frame cost
            @sctime "render frame 1 (incl. compile)" render_piv_fit(out; frames = [1], png = "probe_frame_a.png")
            @sctime "render frame 2" render_piv_fit(out; frames = [0], png = "probe_frame_b.png")
        else
            @sctime "render GIF" render_piv_fit(out)
        end
    end

    println("TIMINGS (s)")
    for k in sort(collect(keys(SC_TIMES)))
        @printf("   %-34s %9.2f\n", k, SC_TIMES[k])
    end
    @printf("   %-34s %9.2f\n", "wall total", time() - t_all)
    if SHOWCASE_PROBE
        # one gradient + one warm solve per iteration (BFGS backtracks add warm solves)
        per_it = get(SC_TIMES, "gradient (adjoint)", 0.0) / max(n_grad, 1) +
                 get(SC_TIMES, "step solve (warm)", 0.0) / max(n_eval - 1, 1) +
                 get(SC_TIMES, "snapshot", 0.0) / 2
        nfull = sc_int("SHOWCASE_ITERS", iters_default)
        frame = get(SC_TIMES, "render frame 2", 0.0)
        @printf("PROBE estimate for SHOWCASE_ITERS=%d at N=%d: fit %.0f s (%.1f s per iteration; warm solves of later iterations may need fewer Newton steps), render %.0f s (%d frames + holds at %.1f s), plus setup %.0f s\n",
                nfull, N, nfull * per_it, per_it, (nfull + 20) * frame + get(SC_TIMES, "render frame 1 (incl. compile)", 0.0),
                nfull + 1, frame, get(SC_TIMES, "truth solve", 0.0) + get(SC_TIMES, "fit setup", 0.0) +
                get(SC_TIMES, "first solve (rest)", 0.0))
    end
    println("outputs in ", out)
    println("PASS piv_fit_showcase")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(sc_main())
end
