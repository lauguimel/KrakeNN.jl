using KrakeNN, Random

N = (6, 5, 4); h = 0.2
solid = falses(N...); solid[3, 2:3, 2] .= true; solid[4, 2, 2] = true    # obstacle
bc = (W = :periodic, E = :periodic, S = :wall, N = :wall, B = :wall, T = :wall)
duct(visc) = fv_steady_problem(N...; h, nu = 0.05, bc, solid, u_mean_target = 0.4,
    source = (x, y, z) -> (0.0, 0.0, 0.0, 0.0), viscosity = visc)
function solve(p)
    s = fv_newton_solver(p); U = zeros(fv_nunknowns(p))
    st = fv_newton!(s, U; atol = 1e-14, rtol = 1e-15, maxit = 40)
    ok = (st.converged || st.stagnated) && last(st.inf) < 1e-11
    ok || error("Newton did not converge")
    println("Newton: converged ", st.converged, ", stagnated ", st.stagnated,
            ", residual ", last(st.inf))
    return s, U
end

carreau = ClassicalLaw(CarreauYasuda(0.05, 0.01, 2.0, 2.0, 0.5))    # a formula
θcy = [0.05, 0.01, 2.0, 2.0, 0.5]                                   # its 5 constants
net = LearnedViscosity(TinyMLP{2,2,1}(); nu_ref = 0.05, monotone = false)   # a network
θnn = law_init(net; rng = MersenneTwister(33)); θnn[3:4] .= (0.3, -0.2)
field = [0.2(i - 0.5)/6 + 0.1(j - 0.5)/5 - 0.15(k - 0.5)/4
         for i in 1:6, j in 1:5, k in 1:4]                          # 2nd input
pc = duct(FVLawViscosity(carreau, θcy, (); eps = 0.0));    sc, Uc = solve(pc)
pn = duct(FVLawViscosity(net, θnn, (field,); eps = 0.02)); sn, Un = solve(pn)

plane = PIVPlane(; normal = :x, position = 0.53, xs = 0.1:0.2:0.9, ys = 0.1:0.2:0.7,
                 stereo = true)
op = piv_operator(plane, zeros(N...); h = (h, h, h))
u, v, w, _ = fv_fields(pc, Uc)
# synthetic data: the Carreau flow, 5 % faster
data = piv_apply(op, (1.05 .* u, 1.05 .* v, 1.05 .* w))
for (p, s, U, θ) in ((pc, sc, Uc, θcy), (pn, sn, Un, θnn))
    J = FVPIVObjective(p, (op,), (data,); sigma_u = 0.05)  # the mismatch with the data
    # one adjoint solve:
    r = fv_steady_gradient(s, U, θ, J; params = FVLawParameters(length(θ)))
    println(length(θ), " parameters, J = ", r.J, ", gradient ", r.grad)
end
