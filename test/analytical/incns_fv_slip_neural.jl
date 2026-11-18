# Learned slip law, Newton and joint learned bulk/slip derivatives.
# Frozen gates (2026-11-18, chosen before execution): algebraic identities
# allow 32 eps; channel discrete reference is the half-cell quadratic profile
# plus f(GH/2), to 1e-10. Derivative gates reuse the slip contract: 1e-12 for
# dual Jacobians, 1e-6 for central full-resolve differences, 1e-10 for the
# adjoint linear residual. These are accuracy targets, not measured baselines.
# Active derivative probes must exceed 1e-8 (well above solve roundoff).
isdefined(@__MODULE__, :_sld_adjoint_fd) ||
    include(joinpath(@__DIR__, "incns_fv_slip_derivatives.jl"))

# Public composition recipe: FVLawParameters transfers the host parameter
# slice into similar(p.visc.theta,T), preserving the problem backend. The slip
# slice remains on the host and is lowered to an isbits tuple. FVProblemMap
# then uses the parameter-dual residual reference for BOTH parameter families.
function _sln_joint_problem(p, t)
    nb = law_nparams(p.visc.law)
    ns = length(fv_slip_parameters(p.slip.law))
    th = t isa Array ? t : Array(t)
    length(th) == nb + ns || throw(DimensionMismatch("joint parameter count"))
    # A concrete host Array selects CUDA's bulk copy, avoiding scalar fallback
    # for a host SubArray when CUDA.allowscalar(false) is active.
    pb = fv_param_problem(FVLawParameters(nb), p, th[1:nb])
    return fv_with_slip_parameters(pb, view(th, nb+1:nb+ns))
end

function _sln_joint_case(; Nx=4, Ny=8)
    bulk = LearnedViscosity(TinyMLP{2,2,1}(); nu_ref=0.5, monotone=true)
    tb = law_init(bulk; rng=MersenneTwister(719))
    tb[3:4] .= (0.25, -0.15)
    ts = [-2.0, -1.5, -2.0, -2.5, -0.4, 0.2, 0.6] # H=3
    slip = FVNeuralSlip(ts; stress_scale=0.5, velocity_scale=0.05)
    field = [0.2 * (j-0.5)/Ny for i in 1:Nx, j in 1:Ny]
    p = fv_steady_problem(Nx, Ny; h=1/Ny, conv=true,
        viscosity=FVLawViscosity(bulk, tb, (field,); eps=1e-2),
        bc=(W=:periodic, E=:periodic, S=:wall, N=:wall),
        source=(x,y)->(1.0, 0.0, 0.0), slip=FVSlipWalls(slip; sides=(:N,:S)))
    theta = vcat(tb, ts)
    return p, theta, FVProblemMap(_sln_joint_problem, length(theta))
end

@testset "FV neural slip: algebra and parameter representation" begin
    for T in (Float32, Float64), H in (1, 3)
        theta = T.([-2.0; range(-2; step=0.5, length=H); range(-1; step=0.5, length=H)])
        law = FVNeuralSlip(theta; stress_scale=T(0.5), velocity_scale=T(0.1))
        @test isbitstype(typeof(law))
        @test law.theta isa NTuple{2H+1,T}
        @test fv_slip_parameters(law) == theta
        @test fv_slip_parameters(fv_slip_law(law, Tuple(theta))) == theta
        @test KrakeNN._fv_slip_law_eltype(typeof(law)) === T
        @test fv_slip_velocity(law, zero(T)) === zero(T)
        stresses = T.([-4, -1, -1e-8, 0, 1e-8, 1, 4])
        values = fv_slip_velocity.(Ref(law), stresses)
        @test all(diff(values) .>= 0)
        for tau in stresses
            s = fv_slip_velocity(law, tau)
            @test abs(s + fv_slip_velocity(law, -tau)) <= 32eps(T)*max(abs(s), one(T))
            derivative = ForwardDiff.derivative(t -> fv_slip_velocity(law, t), tau)
            @test isfinite(derivative) && derivative >= 0
        end
        # Positive tanh mixtures are concave on positive stress: ordered secant
        # slopes decrease. This restricts the family, even when H increases.
        slopes = diff(fv_slip_velocity.(Ref(law), T.(0:0.25:2))) ./ T(0.25)
        @test all(diff(slopes) .<= 32eps(T))
        D = ForwardDiff.Dual{KrakeNN.FVParamTag,T,1}
        td = D.(theta, Ref(ForwardDiff.Partials((one(T),))))
        ld = fv_slip_law(law, td)
        @test isbitstype(typeof(ld))
        @test KrakeNN._fv_slip_primal_law(ld).theta == law.theta
        gd = ForwardDiff.partials(fv_slip_velocity(ld, T(0.3)))[1]
        h = T === Float64 ? T(1e-5) : T(1e-2)
        fd = (fv_slip_velocity(fv_slip_law(law, theta .+ h), T(0.3)) -
              fv_slip_velocity(fv_slip_law(law, theta .- h), T(0.3))) / (2h)
        @test abs(gd-fd) <= (T === Float64 ? 1e-8 : 1e-3)*max(abs(gd), eps(T))
    end
    # Stable softplus must remain finite at large finite raw arguments.
    for t in (-1000.0, 1000.0)
        @test isfinite(fv_slip_velocity(FVNeuralSlip((t,t,t)), 0.5))
    end
    @test_throws ArgumentError FVNeuralSlip(())
    @test_throws ArgumentError FVNeuralSlip((1.0, 2.0))
    @test_throws ArgumentError FVNeuralSlip((0.0, Inf, 0.0))
    @test_throws ArgumentError FVNeuralSlip((0.0, 0.0, 0.0); stress_scale=0)
    @test_throws ArgumentError FVNeuralSlip((0.0, 0.0, 0.0); velocity_scale=NaN)
    @test_throws DimensionMismatch fv_slip_law(FVNeuralSlip((0.0,0.0,0.0)), zeros(5))
end

@testset "FV neural slip: exact discrete channel and flow derivative" begin
    law = FVNeuralSlip((-2.0,-1.5,-2.5,-0.4,0.6); stress_scale=0.5, velocity_scale=0.05)
    p = _sl_channel(8; law, conv=true)
    s = fv_newton_solver(p)
    U = zeros(fv_nunknowns(p))
    @test fv_newton!(s, U; atol=1e-13, rtol=0.0, maxit=30).converged
    y = [(j-0.5)*p.grid.h for j in 1:p.grid.Ny]
    ref = _sl_noslip_u.(y) .+ _SL_G*p.grid.h^2/(8 * _SL_NU) .+ fv_slip_velocity(law, _sl_tauw())
    @test norm(fv_fields(p,U)[1][1,:] - ref, Inf) <= 1e-10*norm(ref,Inf)
    theta = fv_slip_parameters(law)
    pm = FVProblemMap(fv_with_slip_parameters, length(theta))
    r = fv_steady_gradient(s,U,theta,fv_flow_rate(p,1); params=pm)
    exact = ForwardDiff.gradient(t -> _SL_H*fv_slip_velocity(fv_slip_law(law,t),_sl_tauw()), theta)
    @test norm(r.grad-exact,Inf) <= 1e-10*norm(exact,Inf)
end

@testset "FV neural slip: joint learned bulk/slip" begin
    p, theta, pm = _sln_joint_case()
    nb = law_nparams(p.visc.law)
    ns = length(theta)-nb
    bulk = [normalize(collect(1.0:nb)); zeros(ns)]
    slip = [zeros(nb); normalize(collect(1.0:ns))]
    coordinates = [("slip $k", [zeros(nb); Float64.(collect(1:ns) .== k)]) for k in 1:ns]
    dirs = [("bulk",bulk), ("slip",slip), ("mixed",normalize(bulk+slip)), coordinates...]
    solver = fv_newton_solver(p)
    U0 = zeros(fv_nunknowns(p))
    @test fv_newton!(solver,U0;atol=1e-13,rtol=0.0,maxit=30).converged
    result = _sld_adjoint_fd(p,U0,theta,fv_flow_rate(p,1),pm,dirs;
                             label="neural bulk + neural slip")
    @test norm(result.grad[1:nb],Inf) > 1e-8
    @test norm(result.grad[nb+1:end],Inf) > 1e-8
    @test all(abs(dot(result.grad,d)) > 1e-8 for (_,d) in dirs)
    rng = MersenneTwister(720)
    U = 0.1randn(rng, fv_nunknowns(p))
    _sld_check_jacobian(p,U,rng;label="neural bulk + neural slip")
    # Bound fields also carry outer duals in general parameter maps. Their
    # derivatives must survive the FINAL correction, but never enter dg/ds.
    D = ForwardDiff.Dual{KrakeNN.FVParamTag,Float64,1}
    v = p.visc
    vd = FVLawViscosity(v.law, D.(v.theta),
        (D.(v.fields[1],Ref(ForwardDiff.Partials((1.0,)))),), v.eps)
    vp = KrakeNN._fv_slip_primal_viscosity(vd)
    @test eltype(vp.theta) === Float64 && eltype(vp.fields[1]) === Float64
    @test vp.theta.values === vd.theta && vp.fields[1].values === vd.fields[1]
    @test (@inferred KrakeNN._fv_slip_local(p.slip.law,vp,0.5,16.0,0.2,0.01,1,1)) isa Tuple{Float64,Float64}
    function local_slip(delta)
        q = FVLawViscosity(v.law,v.theta,(v.fields[1].+delta,),v.eps)
        b = KrakeNN._fv_bind_slip(p.slip,p.nu,q)
        return KrakeNN._fv_slip_solve(b,0.2,16.0,0.5,1,1)
    end
    exact = ForwardDiff.derivative(local_slip,0.0)
    fd = (local_slip(1e-5)-local_slip(-1e-5))/2e-5
    @test abs(exact-fd) <= 1e-6*max(abs(exact),eps())
    # The scalar-parameter GNF path must retain the same implicit derivative.
    function local_gnf(K)
        vgnf = FVGNFViscosity(PowerLaw(K,0.7;nu_min=0.0,nu_max=Inf),0.01;warn=false)
        b = KrakeNN._fv_bind_slip(p.slip,p.nu,vgnf)
        return KrakeNN._fv_slip_solve(b,0.2,16.0,0.5,1,1)
    end
    dg = ForwardDiff.derivative(local_gnf,0.5)
    fdg = (local_gnf(0.5+1e-5)-local_gnf(0.5-1e-5))/2e-5
    @test abs(dg-fdg) <= 1e-6*max(abs(dg),eps())
end

@testset "FV neural slip: joint residual kernel inference" begin
    p, theta, pm = _sln_joint_case()
    D = ForwardDiff.Dual{KrakeNN.FVParamTag,Float64,4}
    S = ForwardDiff.Dual{FVJacobianTag,Float64,4}
    td = D.(theta,Ref(ForwardDiff.Partials((1.0,0.0,0.0,0.0))))
    pd = fv_param_problem(pm,p,td)
    for (U,q) in ((fill(S(0.1),fv_nunknowns(p)),p), (fill(0.1,fv_nunknowns(p)),pd))
        T = promote_type(eltype(U),KrakeNN._fv_visc_eltype(q.visc),KrakeNN._fv_slip_eltype(q.slip))
        args = (zeros(T,length(U)),U,q.tag,q.nu,q.bvel,q.src,q.grid,q.visc,
                nothing,nothing,nothing,nothing,q.slip)
        @test isempty(_fvc4_kernel_issues(KrakeNN._fv_slip_residual_kernel!,args,
                                        (q.grid.Nx,q.grid.Ny)))
    end
end
