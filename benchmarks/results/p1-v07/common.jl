module EvidenceCampaign

using Dates, TOML, SHA
import CUDA
export repo, start_run, finish_run, write_csv

repo() = normpath(joinpath(@__DIR__, "..", "..", ".."))

function source_commit()
    # A working checkout must name its own repository, not an enclosing one.
    if ispath(joinpath(repo(), ".git"))
        hash = strip(read(`git -C $(repo()) rev-parse HEAD`, String))
        return hash, "git rev-parse HEAD (runtime)"
    end
    file = joinpath(repo(), "COMMIT")
    isfile(file) || error("Archive lacks COMMIT: follow CAMPAIGN.md archive preparation")
    hash = strip(read(file, String))
    occursin(r"^[0-9a-f]{40}$", hash) || error("COMMIT must contain a full source hash")
    return hash, "COMMIT from git rev-parse HEAD, verified with git get-tar-commit-id"
end

function start_run(id; backend="CPU", precision="Float64", stopping)
    occursin(r"^(E([2-9]|1[0-4])|X([1-9]|1[01]))$", id) || error("Unknown row $id")
    outdir = joinpath(get(ENV, "EVIDENCE_OUTPUT_ROOT", @__DIR__), id)
    mkpath(outdir)
    isfile(joinpath(outdir, "data.csv")) && error("Refusing to overwrite $outdir/data.csv; use a fresh output root")
    commit, provenance = source_commit()
    gpu_name = "none"
    gpu_memory = "not applicable"
    if backend == "CUDA"
        CUDA.functional() || error("$id requires a functional CUDA GPU; no CPU fallback")
        gpu_name = CUDA.name(CUDA.device())
        gpu_memory = string(CUDA.totalmem(CUDA.device()))
    end
    manifest = Dict{String,Any}(
        "id" => id, "commit" => commit, "commit_source" => provenance,
        "julia_version" => string(VERSION), "backend" => backend,
        "gpu_name" => gpu_name, "gpu_memory_bytes" => gpu_memory,
        "cuda_visible_devices" => get(ENV, "CUDA_VISIBLE_DEVICES", "unset"),
        "mig_allocation" => get(ENV, "EVIDENCE_MIG_ALLOCATION", "not supplied"),
        "precision" => precision, "date_utc" => string(now(UTC), "Z"),
        "command" => get(ENV, "EVIDENCE_COMMAND", join(vcat(["julia", "--startup-file=no", "--project=$(dirname(something(Base.active_project(), ".")))", abspath(PROGRAM_FILE)], ARGS), " ")),
        "job_id" => get(ENV, "PBS_JOBID", "none"), "hostname" => gethostname(),
        "julia_project" => something(Base.active_project(), "none"),
        "stopping_criteria" => stopping, "status" => "started",
        "script_sha256" => bytes2hex(sha256(read(joinpath(@__DIR__, id, "produce.jl")))),
    )
    env_manifest = joinpath(dirname(something(Base.active_project(), "")), "Manifest.toml")
    manifest["environment_manifest_sha256"] = isfile(env_manifest) ? bytes2hex(sha256(read(env_manifest))) : "absent"
    open(joinpath(outdir, "manifest.toml"), "w") do io
        TOML.print(io, manifest; sorted=true)
    end
    return (; id, outdir, manifest, started=time())
end

function csv_value(x)
    s = x === missing || x === nothing ? "" : string(x)
    needs_quote = any(c -> c in (',', '"', '\r', '\n'), s)
    q = string('"')
    return needs_quote ? q * replace(s, q => q * q) * q : s
end

function write_csv(path, header, rows)
    open(path, "w") do io
        println(io, join(csv_value.(header), ','))
        for row in rows
            length(row) == length(header) || error("CSV row/header length mismatch")
            println(io, join(csv_value.(collect(row)), ','))
        end
    end
end

function finish_run(ctx, header, rows; extra=Dict())
    data = joinpath(ctx.outdir, "data.csv")
    tmp = data * ".partial"
    write_csv(tmp, header, rows)
    mv(tmp, data)
    merge!(ctx.manifest, Dict{String,Any}(string(k) => v for (k,v) in extra))
    ctx.manifest["data_sha256"] = bytes2hex(sha256(read(data)))
    ctx.manifest["finished_utc"] = string(now(UTC), "Z")
    ctx.manifest["wall_seconds"] = time() - ctx.started
    ctx.manifest["status"] = get(extra, "status", "complete")
    open(joinpath(ctx.outdir, "manifest.toml"), "w") do io
        TOML.print(io, ctx.manifest; sorted=true)
    end
    return data
end

end
