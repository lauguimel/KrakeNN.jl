# Run on an RTX A6000; see README for the command.
#
# Output: CSV with columns x,y,u,v,speed,solid,in_window,G (one row per cell and force);
# y is measured from the lower wall (padding cells have y < 0 or y > 4 and solid = 1).
#
# Optional environment: FIELD_H (default 1/32), FIELD_FORCES (default "1.25,5,20").

using CUDA, CUDSS          # top-level: an @eval inside a function hits the world-age trap
CUDA.functional() || error("CUDA not functional")
CUDA.allowscalar(false)
using KrakeNN, Printf
include(joinpath(pwd(), "src", "benchmarks", "fv_constriction_cy", "common.jl"))

const OUT = length(ARGS) >= 1 ? ARGS[1] : "out/field_h32.csv"
hs = get(ENV, "FIELD_H", "1/32")
const H = occursin('/', hs) ? (/)(parse.(Float64, split(hs, '/'))...) : parse(Float64, hs)
const FORCES = parse.(Float64, split(get(ENV, "FIELD_FORCES", "1.25,5,20"), ','))
const BACKEND = (; name = "cuda", to = CUDA.CuArray, linsolve = CUDABackendTag(),
                 sync = () -> CUDA.synchronize())

mkpath(dirname(abspath(OUT)))
open(OUT, "w") do io
    println(io, "x,y,u,v,speed,solid,in_window,G")
    for G in FORCES
        case = constriction_problem(; h = H, P = 4, law = CY_THETA_TRUE, G, backend = BACKEND)
        F = cy_fit_setup(case)
        t = @elapsed Ustar = cy_true_state!(F, CY_X_TRUE)
        u, v, _ = fv_fields(case.prob, Array(Ustar))
        @printf("G = %g: Nx = %d, Ny = %d, solved in %.1f s, max|u| = %.4g\n",
                G, case.Nx, case.Ny, t, maximum(hypot.(u, v)))
        for j in 1:case.Ny, i in 1:case.Nx
            x, y = cy_xy(case, i, j)
            y -= case.y0
            s = case.solid[i, j]
            uu, vv = s ? 0.0 : u[i, j], s ? 0.0 : v[i, j]
            win = !s && abs(x - CY_XC) <= CY_R
            @printf(io, "%.6f,%.6f,%.9e,%.9e,%.9e,%d,%d,%g\n", x, y, uu, vv, hypot(uu, vv),
                    s, win, G)
        end
        flush(io)
    end
end
println("wrote ", OUT)
