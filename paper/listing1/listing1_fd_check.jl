# Finite-difference check of the gradients printed by Listing 1 (not printed in the article).
# Runs the listing, then compares each gradient with a central difference along one random direction.
include(joinpath(@__DIR__, "listing1.jl"))
using LinearAlgebra
function Jof(law, θ, inputs, eps)
    p = duct(FVLawViscosity(law, θ, inputs; eps))
    s, U = solve(p)
    J = FVPIVObjective(p, (op,), (data,); sigma_u = 0.05)
    return fv_steady_gradient(s, U, θ, J; params = FVLawParameters(length(θ)))
end
for (name, law, θ, inputs, eps) in (("formula", carreau, θcy, (), 0.0), ("network", net, θnn, (field,), 0.02))
    d = randn(MersenneTwister(7), length(θ))
    name == "formula" && (d[4] = 0.0)   # eps = 0 is accepted only while the exponent a stays >= 2
    d ./= norm(d)
    g = dot(Jof(law, θ, inputs, eps).grad, d)
    for ε in (1e-4, 1e-5, 1e-6)
        fd = (Jof(law, θ .+ ε .* d, inputs, eps).J - Jof(law, θ .- ε .* d, inputs, eps).J) / (2ε)
        println("FDCHECK ", name, " eps=", ε, " adjoint=", g, " fd=", fd, " rel=", abs(g - fd) / abs(fd))
    end
end
