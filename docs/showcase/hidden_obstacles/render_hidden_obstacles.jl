# MP4, GIF and last frame of the "hidden obstacles" showcase from the files
# written by hidden_obstacles.jl (static.toml, snapshots/iter_<k>.toml/.bin).
# No KrakeNN dependency: CairoMakie + TOML + FFMPEG_jll, so it can be rerun alone:
#
#   julia --project=<this folder> render_hidden_obstacles.jl [output folder]
#
# One wide panel on the dark docs background (#1b1b1f): speed magnitude of the
# current steady flow (magma, same scale for every frame) with particle streaks
# advected through it (the look of the PIV showcase), the hidden cylinders as
# dotted cyan outlines, the current cylinders as dark discs with a red rim.
# Between two accepted iterations the centres, radii and the velocity field are
# interpolated linearly; the time given to a step is proportional to the
# largest displacement (constant apparent speed), with a short minimum, so the
# long tail of tiny steps passes quickly. The last frame is held.
#
# The MP4 is written by Makie's `record`; the GIF is made from it with ffmpeg
# (FFMPEG_jll) palette generation, trying fewer frames per second and fewer
# colours until it is under HO_GIF_MB (then a narrower width as a last resort).
#
# Environment: HO_FPS (24, MP4), HO_SPEED (0.012 length units per frame: about
# 10 s for the sizes case), HO_TMIN (1 frame per iteration at least),
# HO_HOLD_START (1 s), HO_HOLD_END (1 s, pause before the loop restarts), HO_LAST (last iteration shown, default all),
# HO_SEEDS (2600 streak seeds), HO_GIF_MB (5), HO_TITLE (title line; "" = none).
using CairoMakie, TOML, Printf, Random
import FFMPEG_jll

const HR_BG = parse(CairoMakie.Colorant, "#1b1b1f")
const HR_FG = RGBf(0.92, 0.92, 0.92)
const HR_DIM = RGBf(0.55, 0.55, 0.58)
const HR_ACCENT = parse(CairoMakie.Colorant, "#ff6b6b")
const HR_CYAN = parse(CairoMakie.Colorant, "#22d3ee")
const HR_OBST = parse(CairoMakie.Colorant, "#1e1e1e")
const HR_WALL = RGBf(0.45, 0.45, 0.48)
const HR_CMAP = :magma

hr_bin(path, n) = (b = collect(reinterpret(Float64, read(path))); length(b) == n || error("$path: $(length(b)) values, expected $n"); b)
hr_env(name, d) = parse(Float64, get(ENV, name, string(d)))

function hr_load(out)
    st = TOML.parsefile(joinpath(out, "static.toml"))
    Nx, Ny = st["Nx"], st["Ny"]
    n = Nx * Ny
    dir = joinpath(out, "snapshots")
    ks = sort([parse(Int, m.captures[1]) for f in readdir(dir)
               for m in (match(r"^iter_(\d+)\.toml$", f),) if m !== nothing])
    isempty(ks) && error("no snapshots in $dir")
    klast = parse(Int, get(ENV, "HO_LAST", string(typemax(Int))))
    ks = filter(<=(klast), ks)
    snaps = map(ks) do k
        d = TOML.parsefile(joinpath(dir, @sprintf("iter_%03d.toml", k)))
        b = hr_bin(joinpath(dir, @sprintf("iter_%03d.bin", k)), 3n)
        (; k, θ = Float64.(d["theta"]), J = Float64(d["misfit"]),
         u = reshape(b[1:n], Nx, Ny), v = reshape(b[(n + 1):2n], Nx, Ny))
    end
    return st, snaps
end

# Bilinear interpolation of a cell-centred field: no-slip walls at y = 0 and
# y = Ly (ghost = -F), nearest-cell clamp at the inlet and outlet.
function hr_interp(F, x, y, h)
    Nx, Ny = size(F)
    gx = clamp(x / h + 0.5, 1.0, Float64(Nx)); gy = y / h + 0.5
    i0 = min(floor(Int, gx), Nx - 1); j0 = floor(Int, gy)
    tx = gx - i0; ty = gy - j0
    val(i, j) = j < 1 ? -F[i, 1] : (j > Ny ? -F[i, Ny] : F[i, j])
    a = (1 - tx) * val(i0, j0) + tx * val(i0 + 1, j0)
    b = (1 - tx) * val(i0, j0 + 1) + tx * val(i0 + 1, j0 + 1)
    return (1 - ty) * a + ty * b
end

hr_inside(x, y, θ; pad = 0.0) = any(k -> hypot(x - θ[3k - 2], y - θ[3k - 1]) < θ[3k] + pad, 1:3)

"""Short pathlines over a fixed exposure `tau` (RK2), skipping seeds in the current discs."""
function hr_streaks(U, V, h, Ly, umax, seeds, tau, θ; nst = 10)
    dt = tau / nst
    pts = Point2f[]; cols = RGBAf[]
    for (x0, y0, jit) in seeds
        hr_inside(x0, y0, θ; pad = 0.02) && continue
        u0, v0 = hr_interp(U, x0, y0, h), hr_interp(V, x0, y0, h)
        s = clamp(sqrt(u0^2 + v0^2) / umax, 0, 1)
        b = Float32((0.30 + 0.70 * s^0.8) * jit)
        c = RGBAf(b, b, b, Float32(0.55 * (0.35 + 0.60 * s)))
        x, y = x0, y0
        for _ in 1:nst
            u1, v1 = hr_interp(U, x, y, h), hr_interp(V, x, y, h)
            xm, ym = x + 0.5dt * u1, y + 0.5dt * v1
            xn = x + dt * hr_interp(U, xm, ym, h)
            yn = clamp(y + dt * hr_interp(V, xm, ym, h), 0, Ly)
            hr_inside(xn, yn, θ) && break
            push!(pts, Point2f(x, y), Point2f(xn, yn)); push!(cols, c, c)
            x, y = xn, yn
        end
    end
    return pts, cols
end

hr_circle(cx, cy, r; n = 160) = [Point2f(cx + r * cos(t), cy + r * sin(t)) for t in range(0, 2π; length = n + 1)]

hr_move(a, b) = maximum(hypot(b[3k - 2] - a[3k - 2], b[3k - 1] - a[3k - 1]) + abs(b[3k] - a[3k]) for k in 1:3)

"""Frame list of (snapshot index, interpolation fraction)."""
function hr_schedule(snaps, fps)
    speed = hr_env("HO_SPEED", 0.012); tmin = hr_env("HO_TMIN", 1.0)
    K = length(snaps)
    frames = fill((1, 0.0), round(Int, hr_env("HO_HOLD_START", 1.0) * fps))
    if K > 1
        durs = [max(hr_move(snaps[k].θ, snaps[k + 1].θ) / speed, tmin) for k in 1:(K - 1)]
        T = vcat(0.0, cumsum(durs))
        for f in 0:(ceil(Int, T[end]) - 1)
            k = searchsortedlast(T, f)
            push!(frames, (k, (f - T[k]) / durs[k]))
        end
    end
    append!(frames, fill((K, 0.0), max(1, round(Int, hr_env("HO_HOLD_END", 1.0) * fps))))
    return frames
end

const HR_SUP = Dict('0' => '⁰', '1' => '¹', '2' => '²', '3' => '³', '4' => '⁴', '5' => '⁵', '6' => '⁶',
                    '7' => '⁷', '8' => '⁸', '9' => '⁹', '-' => '⁻')
function hr_sci(x)
    (isfinite(x) && x > 0) || return @sprintf("%.2g", x)
    e = floor(Int, log10(x)); m = x / 10.0^e
    m >= 9.95 && (m /= 10; e += 1)
    e == 0 && return @sprintf("%.1f", m)
    return @sprintf("%.1f", m) * "×10" * map(ch -> HR_SUP[ch], string(e))
end

"""MP4 -> GIF with a generated palette; fewer fps / colours (then a narrower width) until under the size target."""
function hr_gif(mp4, gif; width = 1600)
    target = hr_env("HO_GIF_MB", 5.0)
    tries = [(width, 12, 128), (width, 10, 96), (width, 8, 80), (width, 8, 64), (width, 6, 48),
             (1280, 8, 64), (1024, 6, 48)]
    ff = FFMPEG_jll.ffmpeg()
    for (w, fps, ncol) in tries
        filt = "fps=$fps,scale=$w:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=$ncol:stats_mode=diff[p];" *
               "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
        run(`$ff -y -loglevel error -i $mp4 -vf $filt -loop 0 $gif`)
        mb = filesize(gif) / 1e6
        @printf("   gif width %d, %d fps, %d colours: %.2f MB\n", w, fps, ncol, mb)
        flush(stdout)
        mb <= target && return (; w, fps, ncol, mb)
    end
    println("   gif still above $(target) MB with the smallest setting; kept the last one")
    return nothing
end

function render_hidden_obstacles(out)
    st, snaps = hr_load(out)
    CairoMakie.activate!(px_per_unit = 1)
    set_theme!(merge(Theme(fontsize = 24, backgroundcolor = HR_BG, textcolor = HR_FG), theme_latexfonts()))
    Lx, Ly, h = st["Lx"], st["Ly"], st["h"]
    Nx, Ny = st["Nx"], st["Ny"]
    umax = st["u_max"]
    θt = Float64.(st["theta_true"])
    fps = round(Int, hr_env("HO_FPS", 24))
    xs = ((1:Nx) .- 0.5) .* h; ys = ((1:Ny) .- 0.5) .* h

    rng = MersenneTwister(7)
    seeds = [(rand(rng) * Lx, (0.005 + 0.99 * rand(rng)) * Ly, 0.75 + 0.25 * rand(rng))
             for _ in 1:round(Int, hr_env("HO_SEEDS", 2600))]
    tau = 0.35 / umax                            # the fastest streak is 0.35 long (about a third of a diameter)
    dots = let r = MersenneTwister(11)
        [Point2f(rand(r) * Lx, rand(r) * Ly) for _ in 1:2400]
    end

    W = 1600; pad = 20
    aw = W - 2pad; ah = round(Int, aw * Ly / Lx)
    H = ah + 76 + 2pad; H += isodd(H)             # even height for the H.264 encoder
    fig = Figure(size = (W, H), figure_padding = (pad, pad, pad, pad))
    top = fig[1, 1] = GridLayout()
    title = get(ENV, "HO_TITLE", "Hidden obstacles, found from the flow")
    Label(top[1, 1], title; fontsize = 32, halign = :left, tellwidth = false, color = HR_FG)
    counter = Observable("")
    Label(top[1, 2], counter; fontsize = 25, halign = :right, tellwidth = false, color = HR_CYAN)
    ax = Axis(fig[2, 1]; width = aw, height = ah, backgroundcolor = :black)
    hidedecorations!(ax)
    ax.leftspinevisible = false; ax.rightspinevisible = false
    ax.topspinecolor = HR_WALL; ax.bottomspinecolor = HR_WALL; ax.spinewidth = 3
    limits!(ax, 0, Lx, 0, Ly)
    rowgap!(fig.layout, 10)

    Ub = copy(snaps[1].u); Vb = copy(snaps[1].v)
    spd = Observable(Float32.(sqrt.(Ub .^ 2 .+ Vb .^ 2) ./ umax))
    heatmap!(ax, xs, ys, spd; colormap = HR_CMAP, colorrange = (0, 1), interpolate = true, alpha = 0.85)
    scatter!(ax, dots; markersize = 1.6, color = RGBAf(1, 1, 1, 0.16), strokewidth = 0)
    p0, c0 = hr_streaks(Ub, Vb, h, Ly, umax, seeds, tau, snaps[1].θ)
    sP = Observable(p0); sC = Observable(c0)
    linesegments!(ax, sP; color = sC, linewidth = 1.0)

    discs = [Observable(hr_circle(snaps[1].θ[3k - 2], snaps[1].θ[3k - 1], snaps[1].θ[3k])) for k in 1:3]
    for d in discs
        poly!(ax, d; color = HR_OBST, strokewidth = 0)
        for (w, a) in ((9, 0.10), (5, 0.22))
            lines!(ax, d; color = (HR_ACCENT, a), linewidth = w)
        end
        lines!(ax, d; color = HR_ACCENT, linewidth = 2.2)
    end
    for k in 1:3
        lines!(ax, hr_circle(θt[3k - 2], θt[3k - 1], θt[3k]); color = (HR_CYAN, 0.95), linewidth = 2.6,
               linestyle = :dot)
    end

    function update!(fr)
        k, t = fr
        a = snaps[k]
        if t > 0 && k < length(snaps)
            b = snaps[k + 1]
            θ = (1 - t) .* a.θ .+ t .* b.θ
            @. Ub = (1 - t) * a.u + t * b.u
            @. Vb = (1 - t) * a.v + t * b.v
            J = exp((1 - t) * log(max(a.J, 1e-300)) + t * log(max(b.J, 1e-300)))
            it = t < 0.5 ? a.k : b.k
        else
            θ = a.θ; copyto!(Ub, a.u); copyto!(Vb, a.v); J = a.J; it = a.k
        end
        spd[] = Float32.(sqrt.(Ub .^ 2 .+ Vb .^ 2) ./ umax)
        p, c = hr_streaks(Ub, Vb, h, Ly, umax, seeds, tau, θ)
        sP.val = p; sC[] = c; notify(sP)
        for q in 1:3
            discs[q][] = hr_circle(θ[3q - 2], θ[3q - 1], θ[3q])
        end
        counter[] = "iteration $it   ·   misfit " * hr_sci(J)
        return nothing
    end

    frames = hr_schedule(snaps, fps)
    mp4 = joinpath(out, "hidden_obstacles.mp4")
    CairoMakie.record(update!, fig, mp4, frames; framerate = fps)
    @printf("written %s (%d frames at %d fps, %.1f s, %.2f MB)\n", mp4, length(frames), fps, length(frames) / fps,
            filesize(mp4) / 1e6)
    update!((length(snaps), 0.0))
    png = joinpath(out, "hidden_obstacles_frame.png")
    save(png, fig)
    println("written ", png)
    gif = joinpath(out, "hidden_obstacles.gif")
    hr_gif(mp4, gif; width = W)
    println("written ", gif)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    render_hidden_obstacles(abspath(isempty(ARGS) ? joinpath(@__DIR__, "output") : ARGS[1]))
end
