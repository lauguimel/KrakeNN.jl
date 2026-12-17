using Test, KrakeNN

@testset "Carreau-Yasuda viscosity derivative at rest ($T)" for T in (Float32, Float64)
    law = CarreauYasuda(T(1), T(0.02), T(5), T(2), T(0.7))
    viscosity(i1) = KrakeNN.gnf_viscosity(law, i1)
    production_viscosity(i1) = KrakeNN.effective_viscosity(law, KrakeNN.gnf_shear_rate(i1))
    ad = KrakeNN.ForwardDiff
    expected = (law.eta_0 - law.eta_inf) * (law.n - 1) * law.lambda^2

    @test viscosity(zero(T)) == law.eta_0
    @test ad.derivative(viscosity, zero(T)) ≈ expected

    # At a = 2 the invariant form is proportional to (1 + 2λ²I1)^exponent.
    # Differentiating twice exercises the value comparison with nested duals.
    exponent = (law.n - 1) / 2
    expected_second = expected * (exponent - 1) * 2 * law.lambda^2
    @test ad.derivative(i1 -> ad.derivative(viscosity, i1), zero(T)) ≈ expected_second

    positive = T(0.01)
    @test viscosity(positive) === production_viscosity(positive)
    @test ad.derivative(viscosity, positive) === ad.derivative(production_viscosity, positive)
end
