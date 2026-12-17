# Runs one test file of the archive inside an outer @testset and prints its counts.
# Usage: KRAKEN_REQUIRE_GPU=1 julia --project=<env> gpu_test_driver.jl <test file>
using Test, KrakeNN
const F = abspath(ARGS[1])
println("GPUTEST_START file=", F, " julia=", VERSION, " krakenn=", pkgversion(KrakeNN), " at ", pathof(KrakeNN))
flush(stdout)
ts = nothing
exc = nothing
t0 = time()
try
    global ts = @testset "$(basename(F))" begin
        include(F)
    end
catch e
    global exc = e
end
wall = round(time() - t0; digits = 1)
if exc isa Test.TestSetException
    println("GPUTEST_COUNTS file=", basename(F), " pass=", exc.pass, " fail=", exc.fail, " error=", exc.error,
            " broken=", exc.broken, " status=FAILED wall_s=", wall)
    exit(1)
elseif exc !== nothing
    println("GPUTEST_DRIVER_ERROR file=", basename(F), " ", sprint(showerror, exc), " wall_s=", wall)
    exit(2)
else
    c = Test.get_test_counts(ts)
    println("GPUTEST_COUNTS file=", basename(F), " pass=", c.passes + c.cumulative_passes,
            " fail=", c.fails + c.cumulative_fails, " error=", c.errors + c.cumulative_errors,
            " broken=", c.broken + c.cumulative_broken, " status=PASSED wall_s=", wall)
    exit(0)
end
