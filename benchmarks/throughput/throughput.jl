# Forward throughput of the KrakeNN LBM steps on one CUDA GPU, Float64 and Float32.
# Rows, byte model and CSV columns: README.md in this folder. Commands: COMMANDS.md.
#
# Runs only inside a GPU job (throughput.pbs), never on a login node or a laptop:
#   $JULIA_BIN --startup-file=no --project=env src_perf/benchmarks/throughput/throughput.jl
#
# Environment (all optional):
#   KRAKEN_TP_SMOKE=1         smallest grids and 0.2 s timed runs (script check, MIG slice allowed)
#   KRAKEN_TP_ROWS            row groups, comma separated: copy,newt2d,gnf2d,gnf3d,ref2d (default all)
#   KRAKEN_TP_PRECISIONS      "Float64,Float32" (default)
#   KRAKEN_TP_N2D             2D edge sizes (default "512,1024,2048,4096")
#   KRAKEN_TP_N2D_F32_EXTRA   extra 2D sizes for Float32 only (default "8192"; "none" disables)
#   KRAKEN_TP_N3D             3D edge sizes of the periodic box (default "64,128,192,256,384,512")
#   KRAKEN_TP_COPY_MIB        device-to-device copy sizes, MiB per array (default "256,1024,4096")
#   KRAKEN_TP_MIN_TIME        seconds per timed run (default 1.0)
#   KRAKEN_TP_REPEATS         timed runs per row, at least 3 (default 3)
#   KRAKEN_TP_MEM_FRAC        fraction of the free device memory a row may use (default 0.85)
#   KRAKEN_TP_HOST_MEM_GB     host memory a 3D setup may use (default 80)
#   KRAKEN_TP_BUDGET_S        seconds after launch past which remaining rows are skipped (default 3000)
#   KRAKEN_TP_PEAK_GBPS       nominal DRAM bandwidth override, GB/s (default: table below)
#   KRAKEN_TP_COPY_GBPS       copy bandwidth reference when the copy rows are not run
#   KRAKEN_TP_OUT             output folder (default "results")
#   KRAKEN_TP_TAG             CSV file tag (default: GPU name + PBS job id or time)
#   KRAKEN_COMMIT, KRAKEN_TP_NVDRIVER, KRAKEN_TP_SCRIPT_SHA   provenance copied to the CSV

const T_LAUNCH = time()

using KrakeNN
using CUDA                       # top level only, never inside a function
using Printf, Random

const KA = KrakeNN.KernelAbstractions

# ------------------------------------------------------------------ settings

_tp_env(key, default) = (v = strip(get(ENV, key, "")); isempty(v) ? String(default) : String(v))
_tp_list(s) = [String(strip(x)) for x in split(s, ',') if !isempty(strip(x))]
_tp_ints(s) = Int[parse(Int, x) for x in _tp_list(s) if lowercase(x) != "none"]
_tp_flag(key) = lowercase(_tp_env(key, "0")) in ("1", "true", "yes")

function _tp_precisions(s)
    out = DataType[]
    for p in _tp_list(s)
        if p in ("Float64", "f64")
            push!(out, Float64)
        elseif p in ("Float32", "f32")
            push!(out, Float32)
        else
            error("KRAKEN_TP_PRECISIONS: unknown precision $p")
        end
    end
    return out
end

const SMOKE = _tp_flag("KRAKEN_TP_SMOKE")
const GROUPS = _tp_list(_tp_env("KRAKEN_TP_ROWS", "copy,newt2d,gnf2d,gnf3d,ref2d"))
const PRECISIONS = _tp_precisions(_tp_env("KRAKEN_TP_PRECISIONS", "Float64,Float32"))
const N2D = _tp_ints(_tp_env("KRAKEN_TP_N2D", SMOKE ? "512" : "512,1024,2048,4096"))
const N2D_F32_EXTRA = _tp_ints(_tp_env("KRAKEN_TP_N2D_F32_EXTRA", SMOKE ? "none" : "8192"))
const N3D = _tp_ints(_tp_env("KRAKEN_TP_N3D", SMOKE ? "64" : "64,128,192,256,384,512"))
const COPY_MIB = _tp_ints(_tp_env("KRAKEN_TP_COPY_MIB", SMOKE ? "256" : "256,1024,4096"))
const MIN_TIME = parse(Float64, _tp_env("KRAKEN_TP_MIN_TIME", SMOKE ? "0.2" : "1.0"))
const REPEATS = max(3, parse(Int, _tp_env("KRAKEN_TP_REPEATS", "3")))
const MEM_FRAC = parse(Float64, _tp_env("KRAKEN_TP_MEM_FRAC", "0.85"))
const HOST_MEM_GB = parse(Float64, _tp_env("KRAKEN_TP_HOST_MEM_GB", "80"))
const BUDGET_S = parse(Float64, _tp_env("KRAKEN_TP_BUDGET_S", "3000"))
const OUTDIR = _tp_env("KRAKEN_TP_OUT", "results")

for g in GROUPS
    g in ("copy", "newt2d", "gnf2d", "gnf3d", "ref2d") || error("KRAKEN_TP_ROWS: unknown row group $g")
end

# ------------------------------------------------------------------ hardware and provenance

CUDA.functional() || error("CUDA.functional() is false: refusing to run a GPU benchmark")
const BACKEND = CUDABackend()
const DEV = CUDA.device()
const GPU_NAME = CUDA.name(DEV)
const GPU_MEM_B = Float64(CUDA.totalmem(DEV))
const HOST = gethostname()
const IS_MIG = occursin("MIG", uppercase(GPU_NAME)) ||
               startswith(get(ENV, "CUDA_VISIBLE_DEVICES", ""), "MIG")

function _tp_safe(f)
    try
        return string(f())
    catch
        return "?"
    end
end

_tp_free_device() = isdefined(CUDA, :free_memory) ? Float64(CUDA.free_memory()) :
                                                    Float64(CUDA.available_memory())

# Nominal DRAM bandwidth (GB/s, 1 GB = 1e9 B) from the device name. Vendor data sheets:
# A100 40GB (SXM4 and PCIe) 1555; A100 80GB PCIe 1935; A100 80GB SXM4 2039;
# H100 PCIe (HBM2e) 2000; H100 SXM5 80GB HBM3 3350; H100 NVL 3900.
function _tp_nominal_peak(name)
    v = _tp_env("KRAKEN_TP_PEAK_GBPS", "")
    isempty(v) || return (parse(Float64, v), "KRAKEN_TP_PEAK_GBPS override")
    n = uppercase(name)
    occursin("MIG", n) && return (NaN, "MIG slice: no nominal peak")
    if occursin("H100", n)
        occursin("NVL", n) && return (3900.0, "H100 NVL")
        occursin("PCIE", n) && return (2000.0, "H100 PCIe HBM2e")
        return (3350.0, "H100 SXM5 HBM3")
    elseif occursin("A100", n)
        if occursin("80GB", n)
            return occursin("PCIE", n) ? (1935.0, "A100 80GB PCIe") : (2039.0, "A100 80GB SXM4")
        end
        return (1555.0, "A100 40GB")
    end
    return (NaN, "unknown device: set KRAKEN_TP_PEAK_GBPS")
end
const PEAK_GBPS, PEAK_SOURCE = _tp_nominal_peak(GPU_NAME)

const PROV = Dict{String,Any}(
    "gpu_name" => GPU_NAME,
    "gpu_mem_GB" => round(GPU_MEM_B / 1e9; digits=1),
    "host" => HOST,
    "krakenn_commit" => _tp_env("KRAKEN_COMMIT", "unknown"),
    "julia_version" => string(VERSION),
    "cuda_jl_version" => _tp_safe(() -> pkgversion(CUDA)),
    "cuda_runtime" => _tp_safe(CUDA.runtime_version),
    "cuda_driver_api" => _tp_safe(CUDA.driver_version),
    "nvidia_driver" => _tp_env("KRAKEN_TP_NVDRIVER", "unknown"),
    "script_sha" => _tp_env("KRAKEN_TP_SCRIPT_SHA", "unknown"),
)

# ------------------------------------------------------------------ CSV output

const COLUMNS = [
    "gpu_name", "gpu_mem_GB", "host",
    "krakenn_commit", "julia_version", "cuda_jl_version", "cuda_runtime", "cuda_driver_api",
    "nvidia_driver", "script_sha",
    "kernel_id", "path", "dims", "N", "cells", "cells_useful", "precision", "law",
    "steps", "repeats", "median_s", "min_s", "MLUPS", "MLUPS_best", "MLUPS_useful",
    "bytes_per_update", "bytes_ideal", "GBps", "peak_GBps", "frac_nominal",
    "copy_ref_GBps", "frac_copy", "finite_ok", "status", "note",
]

const RUN_ID = let j = get(ENV, "PBS_JOBID", "")
    isempty(j) ? Libc.strftime("%Y%m%d_%H%M%S", time()) : String(first(split(j, '.')))
end
const TAG = _tp_env("KRAKEN_TP_TAG",
    lowercase(replace(GPU_NAME, r"[^A-Za-z0-9]+" => "-")) * "_" * RUN_ID * (SMOKE ? "_smoke" : ""))
const CSV_PATH = joinpath(OUTDIR, "throughput_" * TAG * ".csv")

function _tp_field(x)
    s = if x isa AbstractFloat
        isnan(x) ? "NaN" : isinf(x) ? string(x) : @sprintf("%.6g", x)
    else
        string(x)
    end
    s = replace(s, '\n' => " | ", '\r' => " ")
    if occursin(',', s) || occursin('"', s)
        s = "\"" * replace(s, "\"" => "\"\"") * "\""
    end
    return s
end

function _tp_write_row(row::Dict{String,Any})
    open(CSV_PATH, "a") do io
        println(io, join((_tp_field(get(row, c, "")) for c in COLUMNS), ","))
    end
    return nothing
end

_tp_log(args...) = (println(args...); flush(stdout))
_tp_err(e) = first(replace(sprint(showerror, e), r"\s+" => " "), 300)

# ------------------------------------------------------------------ byte model and call chains

# Compulsory DRAM bytes per lattice update (README.md, "Byte model"): every array
# element a kernel must read from or write to device memory once per step; a
# neighbour pull or an ifelse fallback read of a value another thread already
# loads counts once; law parameters (theta, a few hundred bytes) are cache
# resident and count 0; Bool is 1 byte. `ideal` is the 2Q convention: populations
# read once and written once, nothing else (D2Q9 18 values, D3Q19 38 values).
function bytes_model(id::String, ::Type{T}, N::Int) where {T}
    s = sizeof(T)
    id == "copy_d2d" && return (2s, 2s)
    id == "newt2d_cavity_step" && return (48s + 1, 18s)
    id == "gnf2d_fused_step" && return (42s + 1, 18s)
    id == "gnf2d_split_step" && return (55s + 3, 18s)
    id == "gnf3d_kernel" && return (66s + 1, 38s)
    id == "gnf3d_step" && return (66s + 1 + 252s / (N + 2), 38s)   # + ghost plane copies
    id == "ref_fused_bgk" && return (21s + 1, 18s)
    id == "ref_aa_bgk" && return (18s + 1, 18s)
    error("no byte model for $id")
end

const PATHS = Dict(
    "copy_d2d" =>
        "Base.copyto!(::CuArray, ::CuArray): CUDA.jl device-to-device memcpy (bandwidth reference)",
    "newt2d_cavity_step" =>
        "src/drivers/basic.jl:112 run_cavity_2d, loop :121-136 > stream_2d! src/kernels/collide_stream_2d.jl:77 (kernel :5) > apply_zou_he_north_2d! src/kernels/boundary_2d.jl:56 (kernel :13) > collide_2d! src/kernels/collide_stream_2d.jl:96 (kernel :35) > compute_macroscopic_2d! src/kernels/macroscopic.jl:32 (kernel :5)",
    "gnf2d_fused_step" =>
        "src/drivers/gnf_periodic_steady.jl:114 run_gnf_periodic_steady(fused=true), call :178 > gnf_step! src/kernels/collide_gnf_cell_2d.jl:222 > stream_periodic_x_wall_y_2d! src/kernels/stream_periodic_2d.jl:71 (kernel :5) > collide_gnf_fused_2d! src/kernels/collide_gnf_cell_2d.jl:194 (kernel :91) > gnf_cell_update src/rheology/gnf_cell.jl:192 > gnf_viscosity(::LBMLawViscosity) src/rheology/gnf_law.jl:67",
    "gnf2d_split_step" =>
        "src/drivers/gnf_periodic_steady.jl:114 run_gnf_periodic_steady(fused=false, the default), call :178 > gnf_step! src/kernels/collide_gnf_cell_2d.jl:222 > stream_periodic_x_wall_y_2d! src/kernels/stream_periodic_2d.jl:71 (kernel :5) > gnf_strain_invariant_2d! :143 (kernel :51) > closure_eval! :170 (kernel :65; gnf_viscosity src/rheology/gnf_law.jl:67) > collide_gnf_cell_2d! :182 (kernel :76; gnf_collide_cell src/rheology/gnf_cell.jl:107)",
    "gnf3d_step" =>
        "src/ad/gnf3d_adjoint.jl:280 run_gnf3d_periodic_steady, setup :284 (_gnf3d_periodic_setup :196), call :292 > _gnf3d_periodic_step! :246 > fused_trt_gnf_libb_guo_field_step_3d! src/kernels/li_bb_3d_v2.jl:414 (spec :383; build_lbm_kernel src/kernels/dsl/lbm_builder.jl:52; CollideTRTGNFGuoField_3D src/kernels/dsl/bricks_gnf_3d.jl:12, law call :75 > effective_viscosity(::LBMLawViscosity) src/rheology/gnf_law_3d.jl:25) + _wrap_gnf_periodic_3d! src/drivers/gnf_3d.jl:46 on f_out, sp, sm",
    "gnf3d_kernel" =>
        "fused_trt_gnf_libb_guo_field_step_3d! src/kernels/li_bb_3d_v2.jl:414 alone, as called at src/ad/gnf3d_adjoint.jl:247 (ghost wrap left out)",
    "ref_fused_bgk" =>
        "fused_bgk_step! src/kernels/fused_bgk_2d.jl:67 (kernel :8); reference only, no paper solver calls it",
    "ref_aa_bgk" =>
        "aa_even_step! src/kernels/aa_bgk_2d.jl:125 (kernel :14) + aa_odd_step! :138 (kernel :57); reference only, no paper solver calls it",
)

# ------------------------------------------------------------------ timing

mutable struct PingPong{A}
    a::A        # current populations (last written)
    b::A        # destination of the next step
end
@inline function _tp_swap!(p::PingPong)
    p.a, p.b = p.b, p.a
    return nothing
end

function _tp_run(step!::F, n::Int) where {F}
    CUDA.synchronize()
    t0 = time_ns()
    for _ in 1:n
        step!()
    end
    CUDA.synchronize()
    return (time_ns() - t0) / 1e9
end

# Warm-up (compilation and first launches), calibration of the number of calls so
# that one timed run lasts at least MIN_TIME, then REPEATS timed runs. `ups` is
# the number of lattice updates per call (2 for an AA even + odd pair).
function tp_measure(step!::F; ups::Int=1) where {F}
    step!(); step!()
    CUDA.synchronize()
    n = 1
    t = _tp_run(step!, n)
    while t < 0.2 * MIN_TIME && n < (1 << 22)
        n *= t < 0.02 * MIN_TIME ? 8 : 2
        t = _tp_run(step!, n)
    end
    calls = max(2, ceil(Int, 1.1 * MIN_TIME * n / t))
    calls += isodd(calls)
    times = [_tp_run(step!, calls) for _ in 1:REPEATS]
    s = sort(times)
    k = length(s)
    med = isodd(k) ? s[(k + 1) ÷ 2] : (s[k ÷ 2] + s[k ÷ 2 + 1]) / 2
    return (; steps=calls * ups, calls, times, median=med, min=s[1])
end

const COPY_REF = Ref(parse(Float64, _tp_env("KRAKEN_TP_COPY_GBPS", "NaN")))
const SUMMARY = Any[]

function tp_record!(; kernel_id, path, dims, N, cells, cells_useful=cells, T=nothing, law="-",
                    m=nothing, bytes=NaN, ideal=NaN, finite_ok="", status="ok", note="")
    row = Dict{String,Any}(PROV)
    row["kernel_id"] = kernel_id
    row["path"] = path
    row["dims"] = dims
    row["N"] = N
    row["cells"] = cells
    row["cells_useful"] = cells_useful
    row["precision"] = T === nothing ? "-" : string(T)
    row["law"] = law
    row["bytes_per_update"] = bytes
    row["bytes_ideal"] = ideal
    row["peak_GBps"] = PEAK_GBPS
    row["copy_ref_GBps"] = COPY_REF[]
    row["finite_ok"] = finite_ok
    row["status"] = status
    row["note"] = note
    g = NaN
    if m !== nothing
        mlups = Float64(cells) * m.steps / m.median / 1e6
        g = mlups * bytes / 1e3
        row["steps"] = m.steps
        row["repeats"] = length(m.times)
        row["median_s"] = m.median
        row["min_s"] = m.min
        row["MLUPS"] = mlups
        row["MLUPS_best"] = Float64(cells) * m.steps / m.min / 1e6
        row["MLUPS_useful"] = Float64(cells_useful) * m.steps / m.median / 1e6
        row["GBps"] = g
        row["frac_nominal"] = g / PEAK_GBPS
        row["frac_copy"] = g / COPY_REF[]
        push!(SUMMARY, (kernel_id, string(T), N, law, mlups, g, g / PEAK_GBPS, g / COPY_REF[], finite_ok))
        _tp_log(@sprintf("  %-20s %-8s N=%-6d %-19s %10.1f MLUPS %8.1f GB/s  nominal %.3f  copy %.3f  finite=%s",
                         kernel_id, string(T), N, law, mlups, g, g / PEAK_GBPS, g / COPY_REF[], finite_ok))
    else
        _tp_log(@sprintf("  %-20s %-8s N=%-6d %-19s %s: %s", kernel_id, string(T), N, law, status, note))
    end
    _tp_write_row(row)
    return g
end

function tp_timed_row!(step!::F, finite_check::G; ups::Int=1, note="", base...) where {F,G}
    try
        m = tp_measure(step!; ups)
        fin = finite_check()
        short = any(<(0.9 * MIN_TIME), m.times) ? "; a timed run was shorter than MIN_TIME" : ""
        return tp_record!(; base..., m, finite_ok=fin, note=note * short)
    catch e
        _tp_log("ERROR ", get(base, :kernel_id, "?"), " ", get(base, :law, ""), ": ",
                sprint(showerror, e, catch_backtrace()))
        return tp_record!(; base..., status="error", note=_tp_err(e))
    end
end

function _tp_cleanup()
    GC.gc(true)
    CUDA.reclaim()
    return nothing
end

# Device need against the free device memory; host need (3D setup) against the
# smaller of KRAKEN_TP_HOST_MEM_GB and the free node memory.
function _tp_fits(need_dev::Real; need_host::Real=0)
    _tp_cleanup()
    free = _tp_free_device()
    if need_dev > MEM_FRAC * free
        return (false, @sprintf("skipped: needs %.2f GB device memory, %.2f GB free (limit %.2f of free)",
                                need_dev / 1e9, free / 1e9, MEM_FRAC))
    end
    if need_host > 0
        cap = min(HOST_MEM_GB * 1e9, 0.9 * Float64(Sys.free_memory()))
        need_host > cap &&
            return (false, @sprintf("skipped: needs %.2f GB host memory for the setup, cap %.2f GB",
                                    need_host / 1e9, cap / 1e9))
    end
    return (true, @sprintf("device estimate %.2f GB of %.2f GB free", need_dev / 1e9, free / 1e9))
end

# Element types seen on the host by the same cell functions the kernels inline.
_tp_bgk_types(::Type{T}) where {T} =
    "feq_2d out " * _tp_safe(() -> typeof(KrakeNN.feq_2d(Val(2), one(T), zero(T), zero(T), zero(T))))

function _tp_law_types_2d(c, ::Type{T}) where {T}
    h = KrakeNN._gnf_host_closure(c)
    nu = _tp_safe(() -> typeof(KrakeNN.gnf_viscosity(h, T(1e-8))))
    co = _tp_safe(() -> eltype(first(KrakeNN.gnf_cell_update(
        KrakeNN.gnf_feq_cell(one(T), zero(T), zero(T)), T(0.8), zero(T), zero(T), h))))
    return "law out $nu, collision out $co"
end

_tp_law_types_3d(model, ::Type{T}) where {T} = "law out " *
    _tp_safe(() -> typeof(KrakeNN.effective_viscosity(KrakeNN._gnf_host_closure(model), T(1e-4))))

# ------------------------------------------------------------------ laws in the slot

# carreau_yasuda: formula law (ClassicalLaw, parameters of test/analytical/lbm_law_test.jl).
# densenet: 1 -> 8 -> 8 -> 1, tanh, exp output, network of test/analytical/nn_law_lbm_gpu.jl,
#   input shift/scale in the run precision.
# densenet_f64consts (Float32 runs only): the same network built as the tests build it
#   (Float64 shift/scale); gnf_convert_closure (src/rheology/gnf_law.jl:70-73) converts
#   theta but not these constants, so the law and the collision promote to Float64.
tp_laws(::Type{Float64}) = ["carreau_yasuda", "densenet"]
tp_laws(::Type{Float32}) = ["carreau_yasuda", "densenet", "densenet_f64consts"]

function tp_closure(::Type{T}, law::String, gamma_scale::Real) where {T}
    if law == "carreau_yasuda"
        lw = ClassicalLaw(CarreauYasuda(0.17, 0.0034, 20.0, 2.0, 0.7))
        c = LBMLawViscosity(lw, CuArray(law_init(lw)); eps=0.0)
    elseif law == "densenet" || law == "densenet_f64consts"
        S = law == "densenet" ? T : Float64
        net = DenseNet(1, (8, 8); activation=:tanh, output=:exp, shift=(zero(S),), scale=(S(5),))
        theta = law_init(net; rng=MersenneTwister(3)) .* 10
        theta[end] = log(0.1)
        c = LBMLawViscosity(net, CuArray(theta); eps=1e-3, nu_scale=1.0,
                            gamma_scale=Float64(gamma_scale))
    else
        error("unknown law $law")
    end
    return KrakeNN.gnf_convert_closure(T, c)
end

# ------------------------------------------------------------------ rows

function bench_copy()
    pending = Any[]
    best = NaN
    for T in PRECISIONS, mib in COPY_MIB
        n = (mib * 2^20) ÷ sizeof(T)
        bytes, ideal = bytes_model("copy_d2d", T, n)
        base = (; kernel_id="copy_d2d", path=PATHS["copy_d2d"], dims=1, N=n, cells=n, T, bytes, ideal)
        ok, why = _tp_fits(2.0 * n * sizeof(T))
        if !ok
            push!(pending, (base, nothing, "", "skipped", why))
            continue
        end
        try
            a = CUDA.fill(one(T), n)
            b = CUDA.zeros(T, n)
            m = tp_measure(() -> copyto!(b, a))
            fin = all(isfinite, b)
            g = Float64(n) * m.steps * 2 * sizeof(T) / m.median / 1e9
            best = isnan(best) ? g : max(best, g)
            push!(pending, (base, m, fin, "ok", "$(mib) MiB per array"))
        catch e
            _tp_log("ERROR copy_d2d: ", sprint(showerror, e, catch_backtrace()))
            push!(pending, (base, nothing, "", "error", _tp_err(e)))
        end
        _tp_cleanup()
    end
    isnan(best) || (COPY_REF[] = best)
    _tp_log(@sprintf("copy reference bandwidth: %.1f GB/s (largest copy rate measured)", COPY_REF[]))
    for (base, m, fin, status, note) in pending
        tp_record!(; base..., m, finite_ok=fin, status, note)
    end
end

function _tp_bgk_state(::Type{T}, N::Int) where {T}
    cfg = LBMConfig(D2Q9(); Nx=N, Ny=N, ν=0.1 * N / 100, u_lid=0.1, max_steps=1)  # Re = 100
    st = initialize_2d(cfg, T; backend=BACKEND)
    return cfg, st, T(KrakeNN.omega(cfg))
end

function bench_newt2d(::Type{T}, N::Int) where {T}
    id = "newt2d_cavity_step"
    bytes, ideal = bytes_model(id, T, N)
    base = (; kernel_id=id, path=PATHS[id], dims=2, N, cells=N^2, T, law="newtonian_bgk", bytes, ideal)
    ok, why = _tp_fits(N^2 * (21 * sizeof(T) + 1); need_host=N^2 * 9 * sizeof(T))
    ok || return tp_record!(; base..., status="skipped", note=why)
    cfg, st, ω = _tp_bgk_state(T, N)
    p = PingPong(st.f_in, st.f_out)
    u_lid = cfg.u_lid
    is_solid, ρ, ux, uy = st.is_solid, st.ρ, st.ux, st.uy
    step! = function ()
        stream_2d!(p.b, p.a, N, N)
        apply_zou_he_north_2d!(p.b, u_lid, N, N)
        collide_2d!(p.b, is_solid, ω)
        compute_macroscopic_2d!(ρ, ux, uy, p.b)
        _tp_swap!(p)
    end
    tp_timed_row!(step!, () -> all(isfinite, p.a) && all(isfinite, ρ);
                  note=why * "; lid cavity Re=100; " * _tp_bgk_types(T), base...)
end

function _tp_gnf2d_law!(::Type{T}, N, law, solid, Fx, Fy, I1, nu, why, mk) where {T}
    cl = tp_closure(T, law, N^2)
    types = _tp_law_types_2d(cl, T)
    tau0 = 3 * KrakeNN.gnf_viscosity(KrakeNN._gnf_host_closure(cl), zero(T)) + T(0.5)
    f_in, tau = gnf_rest_state(BACKEND, T, N, N, tau0)
    f_out = similar(f_in)
    copyto!(f_out, f_in)
    p = PingPong(f_in, f_out)
    check = () -> all(isfinite, p.a) && all(isfinite, tau) && all(isfinite, nu)
    note = why * "; periodic x, walls y, Fx=1/N^3; " * types
    fused! = () -> (gnf_step!(p.b, p.a, tau, I1, nu, solid, cl, Fx, Fy; fused=true); _tp_swap!(p))
    tp_timed_row!(fused!, check; note, mk("gnf2d_fused_step", law)...)
    split! = () -> (gnf_step!(p.b, p.a, tau, I1, nu, solid, cl, Fx, Fy; fused=false); _tp_swap!(p))
    tp_timed_row!(split!, check; note, mk("gnf2d_split_step", law)...)
    return nothing
end

function bench_gnf2d(::Type{T}, N::Int) where {T}
    laws = tp_laws(T)
    function mk(id, law)
        b = bytes_model(id, T, N)
        return (; kernel_id=id, path=PATHS[id], dims=2, N, cells=N^2, T, law, bytes=b[1], ideal=b[2])
    end
    ok, why = _tp_fits(N^2 * (23 * sizeof(T) + 1); need_host=N^2 * 9 * sizeof(T))
    if !ok
        for law in laws, id in ("gnf2d_fused_step", "gnf2d_split_step")
            tp_record!(; mk(id, law)..., status="skipped", note=why)
        end
        return nothing
    end
    solid = KA.zeros(BACKEND, Bool, N, N)
    Fx = KA.allocate(BACKEND, T, N, N)
    fill!(Fx, T(1 / N^3))
    Fy = KA.zeros(BACKEND, T, N, N)
    I1 = KA.zeros(BACKEND, T, N, N)
    nu = KA.zeros(BACKEND, T, N, N)
    for law in laws
        _tp_gnf2d_law!(T, N, law, solid, Fx, Fy, I1, nu, why, mk)
        _tp_cleanup()
    end
    return nothing
end

function _tp_gnf3d_law!(p, s0, ::Type{T}, N, law, why, mk) where {T}
    cl = tp_closure(T, law, N^2)
    s = merge(s0, (; model=KrakeNN._gnf3d_rheology(T, cl)))
    nd = N + 2
    note = why * "; all-fluid periodic box, F=(1/N^3,0,0), padded (N+2)^3 lattice; " *
           _tp_law_types_3d(s.model, T)
    check = () -> all(isfinite, p.a) && all(isfinite, s.sp) && all(isfinite, s.ux)
    full! = () -> (KrakeNN._gnf3d_periodic_step!(s, p.b, p.a); _tp_swap!(p))
    tp_timed_row!(full!, check; note, mk("gnf3d_step", law)...)
    kern! = function ()
        fused_trt_gnf_libb_guo_field_step_3d!(p.b, p.a, s.rho, s.ux, s.uy, s.uz, s.is_solid,
            s.q_wall, s.uw, s.uw, s.uw, s.Fx, s.Fy, s.Fz, s.sp, s.sm, nd, nd, nd, s.model; Λ=s.Λ)
        _tp_swap!(p)
    end
    tp_timed_row!(kern!, check; note, mk("gnf3d_kernel", law)...)
    return nothing
end

function bench_gnf3d(::Type{T}, N::Int) where {T}
    laws = tp_laws(T)
    nd = N + 2
    cells = nd^3
    function mk(id, law)
        b = bytes_model(id, T, N)
        return (; kernel_id=id, path=PATHS[id], dims=3, N, cells, cells_useful=N^3, T, law,
                bytes=b[1], ideal=b[2])
    end
    # Device: f_in, f_out, q_wall, uw (19 values each), rho, ux, uy, uz, Fx, Fy, Fz,
    # sp, sm, is_solid. Host setup (_gnf3d_periodic_setup): f, q_wall, uw and the
    # small fields before upload, plus Float64 force temporaries.
    ok, why = _tp_fits(cells * (85 * sizeof(T) + 1); need_host=cells * (66 * sizeof(T) + 9))
    if !ok
        for law in laws, id in ("gnf3d_step", "gnf3d_kernel")
            tp_record!(; mk(id, law)..., status="skipped", note=why)
        end
        return nothing
    end
    t0 = time()
    s0 = KrakeNN._gnf3d_periodic_setup(fill(false, N, N, N), tp_closure(T, laws[1], N^2),
                                       (1.0 / N^3, 0.0, 0.0), 0.1, 3 / 16, nothing, nothing,
                                       BACKEND, T)
    GC.gc(true)
    _tp_log(@sprintf("  gnf3d setup %s N=%d: %.1f s", string(T), N, time() - t0))
    p = PingPong(s0.f_in, s0.f_out)
    for law in laws
        _tp_gnf3d_law!(p, s0, T, N, law, why, mk)
    end
    return nothing
end

function bench_ref2d(::Type{T}, N::Int) where {T}
    function mk(id)
        b = bytes_model(id, T, N)
        return (; kernel_id=id, path=PATHS[id], dims=2, N, cells=N^2, T, law="newtonian_bgk",
                bytes=b[1], ideal=b[2])
    end
    ok, why = _tp_fits(N^2 * (21 * sizeof(T) + 1); need_host=N^2 * 9 * sizeof(T))
    if !ok
        for id in ("ref_fused_bgk", "ref_aa_bgk")
            tp_record!(; mk(id)..., status="skipped", note=why)
        end
        return nothing
    end
    _, st, ω = _tp_bgk_state(T, N)
    is_solid, ρ, ux, uy = st.is_solid, st.ρ, st.ux, st.uy
    p = PingPong(st.f_in, st.f_out)
    fused! = () -> (fused_bgk_step!(p.b, p.a, ρ, ux, uy, is_solid, N, N, ω); _tp_swap!(p))
    tp_timed_row!(fused!, () -> all(isfinite, p.a) && all(isfinite, ρ);
                  note=why * "; closed box at rest; " * _tp_bgk_types(T), mk("ref_fused_bgk")...)
    f = st.f_out
    aa! = () -> (aa_even_step!(f, is_solid, N, N, ω); aa_odd_step!(f, is_solid, N, N, ω))
    tp_timed_row!(aa!, () -> all(isfinite, f); ups=2,
                  note=why * "; one call = even + odd step (2 updates); even kernel reads neighbours in place (src/kernels/aa_bgk_2d.jl:14), throughput reference only",
                  mk("ref_aa_bgk")...)
    return nothing
end

const BENCH = Dict{String,Function}(
    "newt2d" => bench_newt2d, "gnf2d" => bench_gnf2d, "gnf3d" => bench_gnf3d, "ref2d" => bench_ref2d)

# ------------------------------------------------------------------ main

function main()
    mkpath(OUTDIR)
    open(io -> println(io, join(COLUMNS, ",")), CSV_PATH, "w")
    _tp_log("=" ^ 78)
    _tp_log("KrakeNN forward throughput benchmark")
    _tp_log("  GPU        ", GPU_NAME, " (", round(GPU_MEM_B / 1e9; digits=1), " GB), host ", HOST,
            IS_MIG ? "  [MIG slice: timings are not full-GPU numbers]" : "")
    _tp_log("  peak       ", PEAK_GBPS, " GB/s (", PEAK_SOURCE, ")")
    _tp_log("  software   Julia ", VERSION, ", CUDA.jl ", PROV["cuda_jl_version"], ", runtime ",
            PROV["cuda_runtime"], ", driver API ", PROV["cuda_driver_api"], ", NVIDIA driver ",
            PROV["nvidia_driver"], ", KrakeNN commit ", PROV["krakenn_commit"])
    _tp_log("  rows       ", join(GROUPS, ","), "; precisions ", join(string.(PRECISIONS), ","))
    _tp_log("  2D N       ", N2D, " (+ Float32 ", N2D_F32_EXTRA, "); 3D N ", N3D, "; copy MiB ", COPY_MIB)
    _tp_log("  timing     ", REPEATS, " runs of >= ", MIN_TIME, " s; budget ", BUDGET_S, " s from launch",
            SMOKE ? "  [SMOKE]" : "")
    _tp_log("  csv        ", CSV_PATH)
    _tp_log(@sprintf("  package load took %.1f s", time() - T_LAUNCH))
    _tp_log("=" ^ 78)

    if "copy" in GROUPS
        try
            bench_copy()
        catch e
            _tp_log("ERROR copy group: ", sprint(showerror, e, catch_backtrace()))
        end
        _tp_cleanup()
    end
    for g in ("newt2d", "gnf2d", "gnf3d", "ref2d")
        g in GROUPS || continue
        for T in PRECISIONS
            sizes = g == "gnf3d" ? N3D : (T === Float32 ? vcat(N2D, N2D_F32_EXTRA) : N2D)
            for N in sizes
                dims = g == "gnf3d" ? 3 : 2
                cells = g == "gnf3d" ? (N + 2)^3 : N^2
                if time() - T_LAUNCH > BUDGET_S
                    tp_record!(; kernel_id=g * "_all", path="-", dims, N, cells, T,
                               status="skipped", note="skipped: time budget KRAKEN_TP_BUDGET_S reached")
                    continue
                end
                t0 = time()
                try
                    BENCH[g](T, N)
                catch e
                    _tp_log("ERROR ", g, " ", T, " N=", N, ": ", sprint(showerror, e, catch_backtrace()))
                    tp_record!(; kernel_id=g * "_setup", path="-", dims, N, cells, T,
                               status="error", note=_tp_err(e))
                end
                _tp_cleanup()
                _tp_log(@sprintf("  [%s %s N=%d done in %.1f s, %.0f s since launch]",
                                 g, string(T), N, time() - t0, time() - T_LAUNCH))
            end
        end
    end

    _tp_log("=" ^ 78)
    _tp_log("summary (MLUPS on the processed lattice; fractions of nominal peak and of copy bandwidth)")
    for (id, T, N, law, mlups, g, fn, fc, fin) in SUMMARY
        _tp_log(@sprintf("  %-20s %-8s %6d %-19s %10.1f MLUPS %8.1f GB/s %6.3f %6.3f %s",
                         id, T, N, law, mlups, g, fn, fc, fin))
    end
    nerr = 0
    for line in eachline(CSV_PATH)
        occursin(",error,", line) && (nerr += 1)
    end
    _tp_log(@sprintf("THROUGHPUT DONE: %d timed rows, %d error rows, %.0f s, csv %s",
                     length(SUMMARY), nerr, time() - T_LAUNCH, CSV_PATH))
    return nerr
end

exit(main() == 0 ? 0 : 1)
