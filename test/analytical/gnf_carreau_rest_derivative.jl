using Test, KrakeNN

@testset "Carreau-Yasuda viscosity derivative at rest" begin
    law = CarreauYasuda(1.0, 0.02, 5.0, 2.0, 0.7)
    expected = (law.eta_0 - law.eta_inf) * (law.n - 1) * law.lambda^2
    ad = KrakeNN.ForwardDiff
    actual = ad.derivative(i1 -> KrakeNN.gnf_viscosity(law, i1), 0.0)

    # ForwardDiff 1 compares partials when the values tie. The square-root
    # branch then gives a NaN for this seeded derivative, despite the finite
    # analytical derivative with respect to the invariant at a = 2.
    if pkgversion(ad) >= v"1"
        @test_broken actual ≈ expected
    else
        @test actual ≈ expected
    end
end
