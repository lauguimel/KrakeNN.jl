# Called only inside a future Aqua allocation; never changes the source project.
using Pkg, TOML
length(ARGS) == 2 || error("usage: setup.jl <archived-source> <private-env>")
src, env = abspath.(ARGS)
project = TOML.parsefile(joinpath(src, "Project.toml"))
tests = TOML.parsefile(joinpath(src, "test", "Project.toml"))
deps = merge(copy(project["deps"]), tests["deps"])
for name in ("CUDSS", "Optim", "ProtoBuf", "LinearSolve")
    deps[name] = project["weakdeps"][name]
end
mkpath(env)
open(joinpath(env, "Project.toml"), "w") do io
    compat = merge(copy(get(project, "compat", Dict())), get(tests, "compat", Dict()))
    TOML.print(io, Dict("deps" => deps, "compat" => compat); sorted=true)
end
Pkg.activate(env)
Pkg.develop(path=src)
Pkg.instantiate()
Pkg.precompile()
Pkg.status()
