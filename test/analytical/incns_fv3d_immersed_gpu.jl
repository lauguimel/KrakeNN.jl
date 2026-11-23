# Triangle-duct plan, step 2, GPU: CPU/CUDA parity of the extruded immersed
# polygon section in the 3D steady FV residual, Float64, relative bound 1e-12
# (max-norm difference over the max norm of the CPU value).
# Cases: the mixed 2a section (corner triangle, N = 16: linear and quadratic
# links, vertex in a cut cell, one-cell region) with a smooth source, and the
# equilateral triangle duct of 2b at N = 48 (a = 0.5) driven by an axial force;
# each with a Newtonian fluid and with the Giesekus Reiner-Rivlin law (Psi2).
# Per case: residual at an arbitrary state, coloured Jacobian (pattern and
# values), converged Newton solution from rest (cuDSS on the device).
# Self-gated like gnf3d_adjoint_gpu.jl: skipped without CUDA; KRAKEN_REQUIRE_GPU=1
# turns the skip into a failure. Command (cluster, GPU node):
#   KRAKEN_REQUIRE_GPU=1 KRAKEN_ONLY=analytical/incns_fv3d_immersed_gpu.jl (runtests.jl)
# KRAKEN_FV3D_IB_CPU_SMOKE=1 runs the same code with host arrays (script check
# only, not a GPU receipt).
using Test, KrakeNN, LinearAlgebra, Random
# SparseArrays is not in test/Project.toml: load it through KrakeNN (Pkg.test sandbox).
using KrakeNN.SparseArrays

const _G3I_SMOKE = get(ENV, "KRAKEN_FV3D_IB_CPU_SMOKE", "0") in ("1", "true")
const _G3I_REQUIRE_GPU = get(ENV, "KRAKEN_REQUIRE_GPU", "0") in ("1", "true")
# CUDA is loaded here, at top level, never inside a function.
const _G3I_GPU_OK = _G3I_SMOKE || (try
    @eval Main using CUDA, CUDSS
    @eval Main CUDA.functional()
catch
    false
end) === true

_g3i_to() = _G3I_SMOKE ? Array : Main.CUDA.CuArray
_g3i_tag() = _G3I_SMOKE ? CPUBackendTag() : CUDABackendTag()
_g3i_host(J::SparseMatrixCSC) = J
_g3i_host(J) = sparse(transpose(SparseMatrixCSC(size(J)..., Array(J.rowPtr), Array(J.colVal),
                                                Array(J.nzVal))))
_g3i_rel(a, b) = norm(Array(a) - Array(b), Inf) / max(norm(Array(b), Inf), eps(Float64))

const _G3I_BC = (W = :periodic, E = :periodic, S = :wall, N = :wall, B = :wall, T = :wall)

function _g3i_mixed()
    h, a = 1 / 16, 0.5
    C = (11.5h + 0.3h / sqrt(2), 11.5h + 0.3h / sqrt(2))
    c, sn = cos(-pi / 4), sin(-pi / 4)
    pts = ((-a / 2, -a * sqrt(3.0) / 2), (a / 2, -a * sqrt(3.0) / 2), (0.0, 0.0))
    w = FVConvexPolygonWall([C[1] + c * p[1] - sn * p[2] for p in pts],
                            [C[2] + sn * p[1] + c * p[2] for p in pts])
    return fv_immersed_polygon(16, 16, w; h)
end

function _g3i_triangle()
    N, a = 48, 0.5
    A = 6.13 / 24
    w = FVConvexPolygonWall([A, A + a, A + a / 2], [A, A, A + a * sqrt(3.0) / 2])
    return fv_immersed_polygon(N, N, w; h = 1 / N)
end

_g3i_giesekus() = FVReinerRivlinViscosity(
    FVLawViscosity(GiesekusViscosityLaw(), [1.0, 1.0, 0.4, 0.4]; eps = 1e-4),
    FVLawViscosity(GiesekusPsi2Law(), [1.0, 0.4, 0.4]; eps = 1e-4))

function _g3i_problem(s, case, rheology)
    kw = rheology === :giesekus ? (; viscosity = _g3i_giesekus()) : (; nu = 1.0)
    if case === :mixed
        return fv_steady_problem(1, size(s.tag)...; h = s.h, bc = _G3I_BC, conv = true,
                                 immersed = fv_immersed_section_3d(s), kw...,
                                 source = (x, y, z) -> (1 + sin(2pi * y), 0.5cos(2pi * z) + 0.3,
                                                        0.4sin(2pi * y) - 0.2, 0.0))
    end
    return fv_steady_problem(1, size(s.tag)...; h = s.h, bc = _G3I_BC, conv = false,
                             immersed = fv_immersed_section_3d(s), kw...,
                             source = (x, y, z) -> (1.0, 0.0, 0.0, 0.0))
end

@testset "3D immersed polygon section: CPU/GPU parity" begin
    if !_G3I_GPU_OK
        if _G3I_REQUIRE_GPU
            @test _G3I_GPU_OK
        else
            @test_skip "requires CUDA.functional()"
        end
    else
        _G3I_SMOKE || Main.CUDA.allowscalar(false)
        sections = (mixed = _g3i_mixed(), triangle = _g3i_triangle())
        @testset "$case $rheology" for case in (:mixed, :triangle), rheology in (:newtonian, :giesekus)
            p = _g3i_problem(sections[case], case, rheology)
            n = fv_nunknowns(p)
            sc = fv_newton_solver(p)
            sg = fv_newton_solver(p; to = _g3i_to(), linsolve = _g3i_tag())
            # residual and coloured Jacobian at an arbitrary state
            Uc = 0.05 .* randn(MersenneTwister(4801), n)
            Ug = _g3i_to()(Uc)
            Rc = fv_residual(Uc, p)
            Rg = fv_residual(Ug, sg.prob)
            er = _g3i_rel(Rg, Rc)
            fv_jacobian!(sc, Uc)
            fv_jacobian!(sg, Ug)
            Jg = _g3i_host(sg.J)
            @test Jg.colptr == sc.J.colptr && rowvals(Jg) == rowvals(sc.J)
            ej = _g3i_rel(nonzeros(Jg), nonzeros(sc.J))
            # J v on the host from both value sets (same pattern)
            v = randn(MersenneTwister(4802), n)
            ejv = _g3i_rel(Jg * v, sc.J * v)
            # converged solution from rest
            Uc = zeros(n)
            Ug = _g3i_to()(zeros(n))
            stc = fv_newton!(sc, Uc; atol = 0.0, rtol = 1e-13, maxit = 12)
            stg = fv_newton!(sg, Ug; atol = 0.0, rtol = 1e-13, maxit = 12)
            es = _g3i_rel(Ug, Uc)
            println("3d-ib-gpu case=$case rheology=$rheology n=$n residual=$er jacobian=$ej jv=$ejv ",
                    "solution=$es iterations_cpu=$(stc.iterations) iterations_gpu=$(stg.iterations) ",
                    "final_cpu=$(stc.history[end]) final_gpu=$(stg.history[end])")
            @test er <= 1e-12
            @test ej <= 1e-12
            @test ejv <= 1e-12
            @test stc.converged
            @test stg.converged
            @test es <= 1e-12
        end
    end
end
