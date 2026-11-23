# Record the numerical @info payloads without editing or scraping test sources.
# Pattern: paper runs/s6_rerun/run_s6.jl:84-114.
using Logging, Test
struct EvidenceRecord
    source::String
    message::String
    values::Dict{Symbol,Any}
end
struct EvidenceLogger <: AbstractLogger
    inner::AbstractLogger
    source::String
    records::Vector{EvidenceRecord}
end
Logging.min_enabled_level(::EvidenceLogger) = Logging.Info
Logging.shouldlog(::EvidenceLogger, args...) = true
Logging.catch_exceptions(::EvidenceLogger) = false
function Logging.handle_message(l::EvidenceLogger, level, message, mod, group, id,
                                file, line; kwargs...)
    level == Logging.Info && push!(l.records,
        EvidenceRecord(l.source, string(message), Dict{Symbol,Any}(kwargs)))
    Logging.handle_message(l.inner, level, message, mod, group, id, file, line; kwargs...)
end
function capture_tests(paths)
    records = EvidenceRecord[]
    failed = String[]
    for relative in paths
        logger = EvidenceLogger(ConsoleLogger(stdout), relative, records)
        try
            with_logger(logger) do
                @testset "$relative" begin
                    # Test sources that explicitly use Main.CUDA require Main here.
                    Base.include(Main, joinpath(repo(), relative))
                end
            end
        catch err
            push!(failed, relative * ": " * sprint(showerror, err))
        end
    end
    return records, failed
end
val(r, k, default=missing) = get(r.values, k, default)
function assert_capture(records, failed)
    isempty(records) && error("No numerical records exported; source messages may have changed")
    isempty(failed) || error("Evidence contains failed checks: " * join(failed, "; "))
end
