# Syntax-only check: parses source text without including it or loading KrakeNN.
# Run on Aqua: julia --startup-file=no benchmarks/results/p1-v07/parse_all.jl
function check_tree(expr, path)
    expr isa Expr || return
    expr.head in (:error, :incomplete) && error("Syntax error in $path: $expr")
    foreach(arg -> check_tree(arg, path), expr.args)
end
for (directory, _, files) in walkdir(@__DIR__)
    for file in sort(files)
        endswith(file, ".jl") || continue
        path = joinpath(directory, file)
        check_tree(Meta.parseall(read(path, String); filename=path), path)
        println("parsed ", relpath(path, @__DIR__))
    end
end
