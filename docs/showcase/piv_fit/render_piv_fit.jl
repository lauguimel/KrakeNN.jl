# Frames and GIF of the PIV-fit showcase from the files written by
# piv_fit_showcase.jl (static.toml, static_*.bin, snapshots/iter_<k>.*).
# No KrakeNN dependency: CairoMakie + TOML only, so it can be rerun alone:
#
#   julia --project=<this folder> render_piv_fit.jl [output folder]
#
# Layout: the PIV image on the left (particle streaks on black, as a camera
# sees them, advected through the true plane field); on the right a 2 × 2 grid:
# 3D view and simulated plane (same streaks over the simulated speed), then the
# viscosity law and the misfit. Dark docs identity (#1b1b1f background).
# The GIF is written by Makie's `record` (FFMPEG_jll artifact, no system ffmpeg).
#
# Environment: SHOWCASE_LAST (last iteration shown, default 15), SHOWCASE_FPS (4),
# SHOWCASE_PX (1: 1600 × 800 px), SHOWCASE_HOLD_START (0), SHOWCASE_HOLD_END (0): no pause at either end of the loop.
using CairoMakie, TOML, Printf, Random

const RD_BG = parse(CairoMakie.Colorant, "#1b1b1f")
const RD_FG = RGBf(0.92, 0.92, 0.92)
const RD_DIM = RGBf(0.55, 0.55, 0.58)
const RD_GRID = RGBAf(1, 1, 1, 0.07)
const RD_ACCENT = parse(CairoMakie.Colorant, "#ff6b6b")
const RD_COOL = parse(CairoMakie.Colorant, "#4ea1d3")
const RD_CYAN = parse(CairoMakie.Colorant, "#22d3ee")
const RD_SOLID = RGBf(0.50, 0.52, 0.58)
const RD_OBST = parse(CairoMakie.Colorant, "#1e1e1e")
const RD_OBST_EDGE = parse(CairoMakie.Colorant, "#8c8c8c")
const RD_CMAP_SPEED = :magma

rd_bin(path, dims...) = reshape(collect(reinterpret(Float64, read(path))), dims...)

function rd_theme()
    t = Theme(fontsize = 24, backgroundcolor = RD_BG, textcolor = RD_FG,
              Axis = (backgroundcolor = RD_BG, xgridcolor = RD_GRID, ygridcolor = RD_GRID,
                      xminorgridvisible = false, yminorgridvisible = false,
                      leftspinecolor = RD_DIM, bottomspinecolor = RD_DIM, topspinevisible = false,
                      rightspinevisible = false, xtickcolor = RD_DIM, ytickcolor = RD_DIM,
                      xticklabelcolor = RD_FG, yticklabelcolor = RD_FG, xlabelcolor = RD_FG,
                      ylabelcolor = RD_FG, titlecolor = RD_FG, titlefont = :regular, titlesize = 25,
                      xticklabelsize = 20, yticklabelsize = 20, xlabelsize = 24, ylabelsize = 24))
    return merge(t, theme_latexfonts())
end

"""All snapshots up to SHOWCASE_LAST: (iter, toml dict, plane arrays)."""
function rd_load(out)
    st = TOML.parsefile(joinpath(out, "static.toml"))
    Nx, Nz = st["Nx"], st["Nz"]
    dir = joinpath(out, "snapshots")
    ks = sort([parse(Int, m.captures[1]) for f in readdir(dir)
               for m in (match(r"^iter_(\d+)\.toml$", f),) if m !== nothing])
    isempty(ks) && error("no snapshots in $dir")
    # the fit is converged well before the optimiser stops: drop the flat tail
    klast = parse(Int, get(ENV, "SHOWCASE_LAST", "15"))
    ks = filter(<=(klast), ks)
    nf = Nx * Nz
    np = length(st["piv_xs"]) * length(st["piv_zs"])
    snaps = map(ks) do k
        d = TOML.parsefile(joinpath(dir, @sprintf("iter_%03d.toml", k)))
        b = rd_bin(joinpath(dir, @sprintf("iter_%03d.bin", k)), 2nf + 2np)
        (; k, d, uf = reshape(b[1:nf], Nx, Nz), wf = reshape(b[(nf + 1):2nf], Nx, Nz))
    end
    tr = rd_bin(joinpath(out, "static_truth_plane.bin"), 2nf)
    truth = (; u = reshape(tr[1:nf], Nx, Nz), w = reshape(tr[(nf + 1):end], Nx, Nz))
    solid = rd_bin(joinpath(out, "static_solid_plane.bin"), Nx, Nz) .> 0.5
    return st, snaps, truth, solid
end

rd_speed(u, w, umax, solid) = map((s, a, b) -> s ? NaN : sqrt(a^2 + b^2) / umax, solid, u, w)

# Bilinear interpolation of a cell-centred plane field: periodic in x, no-slip
# walls at z = 0 and z = Lz (ghost value = -F gives zero on the wall), solid cells
# carry the field as stored (zero velocity).
function rd_interp(F, x, z, h)
    Nx, Nz = size(F)
    gx = x / h + 0.5; gz = z / h + 0.5
    i0 = floor(Int, gx); k0 = floor(Int, gz)
    tx = gx - i0; tz = gz - k0
    ia = mod1(i0, Nx); ib = mod1(i0 + 1, Nx)
    val(i, k) = k < 1 ? -F[i, 1] : (k > Nz ? -F[i, Nz] : F[i, k])
    a = (1 - tx) * val(ia, k0) + tx * val(ib, k0)
    b = (1 - tx) * val(ia, k0 + 1) + tx * val(ib, k0 + 1)
    return (1 - tz) * a + tz * b
end

"""Particle seeds outside the obstacle, with a brightness jitter each (fixed seed)."""
function rd_seeds(n, Lx, Lz, lo, hi; seed = 7)
    rng = MersenneTwister(seed)
    pad = 0.01 * Lz
    pts = Tuple{Float64,Float64,Float64}[]
    while length(pts) < n
        x, z = rand(rng) * Lx, (0.005 + 0.99 * rand(rng)) * Lz
        (lo[1] - pad <= x <= hi[1] + pad && lo[3] - pad <= z <= hi[3] + pad) && continue
        push!(pts, (x, z, 0.75 + 0.25 * rand(rng)))
    end
    return pts
end

"""Short pathlines over a fixed exposure `tau` (RK2), as a camera sees moving
particles: the streak length is the local speed times the exposure. Returns the
segment end points and one colour per point (brighter and more opaque when fast)."""
function rd_streaks(U, W, h, Lz, umax, seeds, tau; nst = 10)
    dt = tau / nst
    pts = Point2f[]; cols = RGBAf[]
    for (x0, z0, jit) in seeds
        u0, w0 = rd_interp(U, x0, z0, h), rd_interp(W, x0, z0, h)
        s = clamp(sqrt(u0^2 + w0^2) / umax, 0, 1)
        b = Float32((0.30 + 0.70 * s^0.8) * jit)
        c = RGBAf(b, b, b, Float32(0.35 + 0.60 * s))
        x, z = x0, z0
        for _ in 1:nst
            u1, w1 = rd_interp(U, x, z, h), rd_interp(W, x, z, h)
            xm, zm = x + 0.5dt * u1, z + 0.5dt * w1
            xn = x + dt * rd_interp(U, xm, zm, h)
            zn = clamp(z + dt * rd_interp(W, xm, zm, h), 0, Lz)
            push!(pts, Point2f(x, z), Point2f(xn, zn)); push!(cols, c, c)
            x, z = xn, zn
        end
    end
    return pts, cols
end

function rd_box_edges(lo, hi)
    c = [Point3f(x, y, z) for x in (lo[1], hi[1]), y in (lo[2], hi[2]), z in (lo[3], hi[3])]
    e = Point3f[]
    for a in 1:2, b in 1:2
        push!(e, c[1, a, b], c[2, a, b], c[a, 1, b], c[a, 2, b], c[a, b, 1], c[a, b, 2])
    end
    return e
end

function rd_plane_axis(cell, title, Lx, Lz)
    ax = Axis(cell; title, aspect = DataAspect(), backgroundcolor = :black)
    hidedecorations!(ax)
    for s in (:left, :right, :top, :bottom)
        setproperty!(ax, Symbol(s, :spinecolor), RGBf(0.33, 0.33, 0.33))
        setproperty!(ax, Symbol(s, :spinevisible), true)
    end
    limits!(ax, 0, Lx, 0, Lz)
    return ax
end

function render_piv_fit(out; frames = nothing, png = nothing)
    st, snaps, truth, solid = rd_load(out)
    CairoMakie.activate!(px_per_unit = parse(Float64, get(ENV, "SHOWCASE_PX", "1")))
    set_theme!(rd_theme())
    Lx, Ly, Lz, h = st["Lx"], st["Ly"], st["Lz"], st["h"]
    umax = st["u_max"]; nu0 = st["nu0"]; lam = st["lambda"]
    fx = Float64.(st["fine_xs"]); fz = Float64.(st["fine_zs"])
    yc = st["plane_y"]
    lo = Float64.(st["obstacle_lo"]); hi = Float64.(st["obstacle_hi"])
    γp = Float64.(st["gamma_grid"]); xγ = lam .* γp
    ηt = Float64.(st["eta_true"]) ./ nu0; ηs = Float64.(st["eta_start"]) ./ nu0
    ks = [s.k for s in snaps]; kmax = maximum(ks)
    mis = [s.d["misfit"] for s in snaps]
    etas = [Float64.(s.d["eta"]) ./ nu0 for s in snaps]

    seeds = rd_seeds(1500, Lx, Lz, lo, hi)
    tau = 0.16 * Lz / umax                      # the fastest streak spans 0.16 of the duct height
    dots = let rng = MersenneTwister(11)
        p = [Point2f(rand(rng) * Lx, rand(rng) * Lz) for _ in 1:1200]
        filter(q -> !(lo[1] <= q[1] <= hi[1] && lo[3] <= q[2] <= hi[3]), p)
    end
    obst = Rect2f(lo[1], lo[3], hi[1] - lo[1], hi[3] - lo[3])

    fig = Figure(size = (1600, 800), figure_padding = (24, 24, 12, 16))
    Label(fig[0, 1:2], "A neural network recovers a Carreau law from PIV"; fontsize = 34, halign = :left,
          tellwidth = false, color = RD_FG)
    itlabel = Observable("")
    Label(fig[0, 2], itlabel; fontsize = 30, halign = :right, tellwidth = false, color = RD_CYAN)
    right = fig[1, 2] = GridLayout()
    colsize!(fig.layout, 1, Relative(0.38))
    colgap!(fig.layout, 34)

    # ---------------------------------------------------------------- PIV image (fixed)
    axP = rd_plane_axis(fig[1, 1], "PIV measurement", Lx, Lz)
    scatter!(axP, dots; markersize = 1.6, color = RGBAf(1, 1, 1, 0.22), strokewidth = 0)
    pP, cP = rd_streaks(truth.u, truth.w, h, Lz, umax, seeds, tau)
    linesegments!(axP, pP; color = cP, linewidth = 1.1)
    poly!(axP, obst; color = RD_OBST, strokecolor = RD_OBST_EDGE, strokewidth = 1)

    # ---------------------------------------------------------------- 3D view
    ax3 = Axis3(right[1, 1]; aspect = :data, azimuth = 1.40π, elevation = 0.13π, perspectiveness = 0.3,
                protrusions = 0, viewmode = :fitzoom, backgroundcolor = RD_BG,
                limits = (0, Lx, 0, Ly, -0.005, Lz),
                xspinesvisible = false, yspinesvisible = false, zspinesvisible = false,
                xgridvisible = false, ygridvisible = false, zgridvisible = false,
                xticksvisible = false, yticksvisible = false, zticksvisible = false,
                xticklabelsvisible = false, yticklabelsvisible = false, zticklabelsvisible = false,
                xlabelvisible = false, ylabelvisible = false, zlabelvisible = false)
    mesh!(ax3, Rect3f(Point3f(0, 0, -0.004), Vec3f(Lx, Ly, 0.004)); color = RGBAf(0.32, 0.33, 0.38, 0.35))
    mesh!(ax3, Rect3f(Point3f(lo[1], yc, lo[3]), Vec3f(hi[1] - lo[1], hi[2] - yc, hi[3] - lo[3])); color = RD_SOLID)
    Xp = [x for x in fx, z in fz]; Zp = [z for x in fx, z in fz]; Yp = fill(yc, size(Xp))
    sp3 = Observable(rd_speed(snaps[1].uf, snaps[1].wf, umax, solid))
    surface!(ax3, Xp, Yp, Zp; color = sp3, colormap = RD_CMAP_SPEED, colorrange = (0, 1), shading = NoShading,
             nan_color = RGBAf(0, 0, 0, 0))
    mesh!(ax3, Rect3f(Point3f(lo[1], lo[2], lo[3]), Vec3f(hi[1] - lo[1], yc - lo[2], hi[3] - lo[3])); color = RD_SOLID)
    linesegments!(ax3, rd_box_edges((0, 0, 0), (Lx, Ly, Lz)); color = RGBAf(0.7, 0.7, 0.75, 0.55), linewidth = 1.5)
    sheet = [Point3f(0, yc, 0), Point3f(Lx, yc, 0), Point3f(Lx, yc, Lz), Point3f(0, yc, Lz), Point3f(0, yc, 0)]
    for (w, a) in ((9, 0.08), (5, 0.16), (2, 0.9))
        lines!(ax3, sheet; color = (RD_CYAN, a), linewidth = w)
    end

    # ---------------------------------------------------------------- simulated plane
    axM = rd_plane_axis(right[1, 2], "KrakeNN simulation", Lx, Lz)
    spM = Observable(rd_speed(snaps[1].uf, snaps[1].wf, umax, solid))
    heatmap!(axM, fx, fz, spM; colormap = RD_CMAP_SPEED, colorrange = (0, 1), interpolate = true,
             nan_color = RGBAf(0, 0, 0, 0), alpha = 0.85)
    p0, c0 = rd_streaks(snaps[1].uf, snaps[1].wf, h, Lz, umax, seeds, tau)
    sP = Observable(p0)
    sC = Observable([RGBAf(c.r, c.g, c.b, 0.55f0 * c.alpha) for c in c0])
    linesegments!(axM, sP; color = sC, linewidth = 1.0)
    poly!(axM, obst; color = RD_OBST, strokecolor = RD_OBST_EDGE, strokewidth = 1)

    # ---------------------------------------------------------------- law panel
    lawg = right[2, 1] = GridLayout()
    axL = Axis(lawg[1, 1]; xscale = log10, yscale = log10, xlabel = L"\lambda\,\dot{\gamma}",
               ylabel = L"\nu/\nu_0", title = "viscosity law",
               xticks = ([1, 10, 100], ["1", "10", "100"]),
               yticks = ([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"]))
    ylo = min(minimum(ηt) * 0.8, minimum(minimum.(etas)) * 0.8)
    yhi = max(maximum(ηt) * 1.25, maximum(ηs) * 1.25, maximum(maximum.(etas)) * 1.25)
    limits!(axL, extrema(xγ)..., ylo, yhi)
    vspan!(axL, lam * st["gamma_lo"], lam * st["gamma_hi"]; color = (RD_COOL, 0.14))
    text!(axL, sqrt(st["gamma_lo"] * st["gamma_hi"]) * lam, ylo * 1.06; text = "shear rates in the flow",
          color = RD_COOL, fontsize = 18, align = (:center, :bottom))
    lines!(axL, xγ, ηs; color = (RD_DIM, 0.7), linewidth = 1.5, linestyle = :dot)
    lines!(axL, xγ, ηt; color = (RD_FG, 0.9), linewidth = 2.5, linestyle = :dash)
    ηo = Observable(etas[1])
    for (w, a) in ((16, 0.05), (10, 0.09), (6, 0.18))
        lines!(axL, xγ, ηo; color = (RD_CYAN, a), linewidth = w)
    end
    lines!(axL, xγ, ηo; color = RGBf(0.75, 0.97, 1.0), linewidth = 2.6)
    Legend(lawg[2, 1], [LineElement(color = (RD_FG, 0.9), linestyle = :dash, linewidth = 2.5),
                        LineElement(color = RD_CYAN, linewidth = 4),
                        LineElement(color = (RD_DIM, 0.9), linestyle = :dot, linewidth = 1.5)],
           ["Carreau law (hidden)", "network", "start"]; orientation = :horizontal,
           framevisible = false, labelsize = 19, labelcolor = RD_FG, backgroundcolor = :transparent,
           colgap = 18, patchsize = (30, 12), padding = (0, 0, 0, 0), tellwidth = false, tellheight = true)
    rowgap!(lawg, 4)

    # ---------------------------------------------------------------- misfit
    jg = right[2, 2] = GridLayout()
    axJ = Axis(jg[1, 1]; yscale = log10, xlabel = "iteration", ylabel = L"2J/N", title = "misfit to the PIV",
               yticks = ([1, 10, 100], ["1", "10", "100"]))
    Label(jg[2, 1], " "; fontsize = 19, tellwidth = false)             # same height as the law legend: aligned axes
    rowgap!(jg, 4)
    jlo = min(minimum(mis), 1.0) * 0.6; jhi = max(maximum(mis), 1.0) * 1.6
    limits!(axJ, -0.5, max(kmax, 1) + 0.5, jlo, jhi)
    hlines!(axJ, [1.0]; color = (RD_DIM, 0.8), linestyle = :dash, linewidth = 1.5)
    text!(axJ, 0.0, 1.0; text = "noise level", color = RD_DIM, fontsize = 17, align = (:left, :bottom))
    lines!(axJ, ks, mis; color = (RD_DIM, 0.35), linewidth = 1.5)
    jpath = Observable(Point2f[Point2f(ks[1], mis[1])])
    lines!(axJ, jpath; color = RD_ACCENT, linewidth = 3)
    jcur = Observable([Point2f(ks[1], mis[1])])
    scatter!(axJ, jcur; color = (RD_ACCENT, 0.25), markersize = 26)
    scatter!(axJ, jcur; color = RD_ACCENT, markersize = 11, strokecolor = :white, strokewidth = 1)
    colsize!(right, 1, Relative(0.5)); colsize!(right, 2, Relative(0.5))
    rowsize!(right, 1, Relative(0.47))
    colgap!(right, 30); rowgap!(right, 18)

    function update!(n)
        s = snaps[n]
        sp = rd_speed(s.uf, s.wf, umax, solid)
        sp3[] = sp; spM[] = sp
        p, c = rd_streaks(s.uf, s.wf, h, Lz, umax, seeds, tau)
        sP.val = p; sC[] = [RGBAf(q.r, q.g, q.b, 0.55f0 * q.alpha) for q in c]; notify(sP)
        ηo[] = etas[n]
        jpath[] = [Point2f(ks[q], mis[q]) for q in 1:n]
        jcur[] = [Point2f(ks[n], mis[n])]
        itlabel[] = @sprintf("iteration %d", s.k)
        return nothing
    end

    if frames !== nothing
        for (q, k) in enumerate(frames)
            n = findfirst(==(k), ks)
            n === nothing && (n = length(snaps))
            update!(n)
            name = png === nothing ? @sprintf("frame_%03d.png", ks[n]) :
                   (length(frames) == 1 ? png : replace(png, ".png" => @sprintf("_%d.png", q)))
            save(joinpath(out, name), fig)
            println("written ", joinpath(out, name))
        end
        return nothing
    end
    hs = parse(Int, get(ENV, "SHOWCASE_HOLD_START", "0")); he = parse(Int, get(ENV, "SHOWCASE_HOLD_END", "0"))
    seq = vcat(fill(1, hs), collect(1:length(snaps)), fill(length(snaps), he))
    gif = joinpath(out, "piv_fit_3d.gif")
    CairoMakie.record(update!, fig, gif, seq; framerate = parse(Int, get(ENV, "SHOWCASE_FPS", "4")))
    println("written ", gif, " (", length(seq), " frames, ", round(filesize(gif) / 2^20; digits = 1), " MiB)")
    update!(length(snaps))
    save(joinpath(out, "piv_fit_3d_frame.png"), fig)
    println("written ", joinpath(out, "piv_fit_3d_frame.png"))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    render_piv_fit(abspath(isempty(ARGS) ? joinpath(@__DIR__, "output") : ARGS[1]))
end
