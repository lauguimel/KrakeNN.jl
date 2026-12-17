# Child-only test recorder: no production/test files are modified.
include(joinpath(@__DIR__, "..", "common.jl"))
using .EvidenceCampaign
using Test, CUDA, CUDSS

const RECORDS = Any[]
const ACTIVE_FILES = String[]
const VISITED = Set{String}()
const ISOLATED = Set([
    "platform/calibration_test.jl", "platform/calibration_nufield_test.jl",
    "ad/test_ad_sensitivity.jl", "ad/test_ad_ve_sensitivity.jl", "ad/test_ad_ve_fd_check.jl"])
const TESTROOT = joinpath(repo(), "test")
const MODE = ARGS[1]
const OUTPUT = ARGS[2]

struct EvidenceTestSet <: Test.AbstractTestSet
    description::String
    file::String
end
EvidenceTestSet(description; kwargs...) = EvidenceTestSet(description,
    isempty(ACTIVE_FILES) ? "test/runtests.jl" : relpath(last(ACTIVE_FILES), repo()))

function Test.record(ts::EvidenceTestSet, result::Test.Result)
    status = result isa Test.Pass ? "passed" : result isa Test.Broken ?
        (result.test_type === :skipped ? "skipped" : "broken") : "failed"
    expression = hasproperty(result, :orig_expr) ? string(result.orig_expr) : sprint(show, result)
    push!(RECORDS, (MODE, ts.file, ts.description, status, 1, expression))
    return result
end
Test.record(::EvidenceTestSet, child::Test.AbstractTestSet) = child
function Test.finish(ts::EvidenceTestSet)
    Test.get_testset_depth() > 0 && Test.record(Test.get_testset(), ts)
    return ts
end

function instrument(expression, path)
    expression isa Expr || return expression
    # Rebind only literal include calls; preserve all numerical expressions.
    if expression.head === :call && length(expression.args) == 2 &&
            expression.args[1] === :include && expression.args[2] isa String
        target = normpath(joinpath(dirname(path), expression.args[2]))
        return Expr(:call, GlobalRef(Main, :tracked_include), target)
    end
    return Expr(expression.head, (instrument(arg, path) for arg in expression.args)...)
end

function tracked_include(path)
    relative = relpath(path, TESTROOT)
    # These five files run separately with production bounds checking.
    MODE == "suite" && relative in ISOLATED && return nothing
    push!(VISITED, normpath(path)); push!(ACTIVE_FILES, path)
    try
        Base.include(expression -> instrument(expression, path), Main, path)
    finally
        pop!(ACTIVE_FILES)
    end
end

function inventory()
    # Literal references only: absence means unexecuted, never inferred pass/skip.
    found = Set{String}()
    for file in (joinpath(TESTROOT, "runtests.jl"), joinpath(TESTROOT, "experimental_tests.jl"))
        isfile(file) || continue
        for match in eachmatch(r"include\(\"([^\"]+\.jl)\"\)", read(file, String))
            push!(found, normpath(joinpath(dirname(file), match.captures[1])))
        end
    end
    return found
end

CUDA.functional() || error("X11 collector requires CUDA")
target = MODE == "suite" ? joinpath(TESTROOT, "runtests.jl") : joinpath(TESTROOT, MODE)
try
    @testset EvidenceTestSet "release validation" begin
        tracked_include(target)
    end
catch err
    push!(RECORDS, (MODE, relpath(target, repo()), "collector", "failed", 1, sprint(showerror, err)))
end
if MODE == "suite"
    for file in sort!(collect(setdiff(inventory(), VISITED)))
        relative = relpath(file, TESTROOT)
        relative in ISOLATED && continue  # exported by separate children
        push!(RECORDS, (MODE, relpath(file, repo()), "file inventory", "unexecuted", 0,
            "Literal suite reference not entered; gate/dependency reason is not inferred."))
    end
end
write_csv(OUTPUT, ["phase","file","testset","status","count","detail"], RECORDS)
any(row -> row[4] == "failed", RECORDS) && exit(1)
