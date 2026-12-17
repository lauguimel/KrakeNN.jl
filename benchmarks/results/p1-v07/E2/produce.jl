# A persistent field export, using the public stages of the existing cost case.
include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using KrakeNN, CUDA, Random
CUDA.functional() || error("E2 requires a CUDA GPU")
N = parse(Int, get(ENV, "EVIDENCE_E2_N", "32"))
tol = parse(Float64, get(ENV, "EVIDENCE_E2_TOL", "1e-10"))
maxsteps = parse(Int, get(ENV, "EVIDENCE_E2_MAXSTEPS", "300000"))
ctx = start_run("E2"; backend="CUDA", precision="Float64",
    stopping="Forward tol=$tol check_every=500 max_steps=$maxsteps; GMRES tol=1e-10 restart=200 maxiter=50000")
net = DenseNet(1, (8, 8); activation=:tanh, output=:exp, scale=(5.0,))
theta = law_init(net; rng=MersenneTwister(3)) .* 10
theta[end] = log(0.1)
solid = falses(N, N, N)
solid[:,1,:] .= true; solid[:,N,:] .= true
c = (N+1)/2
for k in 1:N, j in 1:N, i in 1:N
    (i-c)^2+(j-c)^2+(k-c)^2 <= (N/6)^2 && (solid[i,j,k] = true)
end
solid = Array{Bool}(solid)
closure = LBMLawViscosity(net, CUDA.CuArray(theta); eps=1e-3,
    nu_scale=1.0, gamma_scale=Float64(N)^2)
F = (1/N^3, 0.0, 0.0)
r = run_gnf3d_periodic_steady(; is_solid=solid, closure, F, tol,
    check_every=500, max_steps=maxsteps, backend=CUDA.CUDABackend())
lin = gnf3d_linearise(r.f, r.tau, solid, closure, F)
op = GNF3DStepOperator(lin; backend=CUDA.CUDABackend())
fluid = .!solid
gux = zeros(size(solid)); gux[fluid] .= N/count(fluid)
z = zeros(size(solid))
b = similar(op.chat, op.n)
copyto!(b, gnf3d_velocity_rhs(lin, (gux,z,z)))
lambda, _, info = gnf3d_adjoint_solve(op, b; solver=:gmres,
    tol=1e-10, restart=200, maxiter=50000)
sensitivity = gnf3d_nu_sensitivity(lin, lambda)
ux = Array(r.ux)
# J is mean physical ux = N mean lattice ux. Coordinates are normalized by box size.
rows = ([i,j,k,(i-0.5)/N,(j-0.5)/N,(k-0.5)/N,solid[i,j,k],
         ux[i,j,k]*N,sensitivity[i,j,k]] for k in 1:N for j in 1:N for i in 1:N)
finish_run(ctx, ["i","j","k","x_over_L","y_over_L","z_over_L","solid",
    "ux_physical","dJ_dnu_lattice"], rows;
    extra=Dict("N"=>N,"objective"=>"mean physical ux over fluid nodes",
    "forward_converged"=>r.converged,"forward_steps"=>r.steps,
    "adjoint_converged"=>info.converged,"adjoint_iters"=>info.iters,"adjoint_relres"=>info.relres,
    "status"=>r.converged && info.converged ? "complete" : "failed"))
r.converged && info.converged || error("E2 field saved but forward or adjoint failed to converge")
