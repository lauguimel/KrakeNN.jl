# Frames and GIF of the PIV-fit showcase from the files written by
# piv_fit_showcase.jl (static.toml, static_*.bin, snapshots/iter_<k>.*).
# No KrakeNN dependency: CairoMakie + TOML only, so it can be rerun alone:
#
#   julia --project=<this folder> render_piv_fit.jl [output folder]
#
# Dark docs identity (kraken-doc skill, krakendark): page background #1b1b1f,
# light serif text (Makie's bundled New Computer Modern via theme_latexfonts),
# magma for speed, dark-centred cyan/rose diverging map for signed weights.
# The GIF is written by Makie's `record` (FFMPEG_jll artifact, no system ffmpeg).
#
# Environment: SHOWCASE_FPS (10), SHOWCASE_PX (1: 1600 × 900 px; 0.5 gives
# 800 × 450), SHOWCASE_HOLD_START (4), SHOWCASE_HOLD_END (16) repeated frames.
using CairoMakie, TOML, Printf

const RD_BG = parse(CairoMakie.Colorant, "#1b1b1f")
const RD_FG = RGBf(0.92, 0.92, 0.92)
const RD_DIM = RGBf(0.55, 0.55, 0.58)
const RD_GRID = RGBAf(1, 1, 1, 0.07)
const RD_ACCENT = parse(CairoMakie.Colorant, "#ff6b6b")
const RD_COOL = parse(CairoMakie.Colorant, "#4ea1d3")
const RD_CYAN = parse(CairoMakie.Colorant, "#22d3ee")
const RD_SOLID = RGBf(0.50, 0.52, 0.58)
const RD_CMAP_SPEED = :magma
const RD_ROSE = parse(CairoMakie.Colorant, "#fb7185")
const RD_CMAP_W = cgrad([parse(CairoMakie.Colorant, "#fb7185"), parse(CairoMakie.Colorant, "#1b1b1f"),
                         parse(CairoMakie.Colorant, "#22d3ee")])

rd_bin(path, dims...) = reshape(collect(reinterpret(Float64, read(path))), dims...)

function rd_theme()
    t = Theme(fontsize = 24, backgroundcolor = RD_BG, textcolor = RD_FG,
              Axis = (backgroundcolor = RD_BG, xgridcolor = RD_GRID, ygridcolor = RD_GRID,
                      xminorgridvisible = false, yminorgridvisible = false,
                      leftspinecolor = RD_DIM, bottomspinecolor = RD_DIM, topspinevisible = false,
                      rightspinevisible = false, xtickcolor = RD_DIM, ytickcolor = RD_DIM,
                      xticklabelcolor = RD_FG, yticklabelcolor = RD_FG, xlabelcolor = RD_FG,
                      ylabelcolor = RD_FG, titlecolor = RD_FG, titlefont = :regular, titlesize = 25,
                      xticklabelsize = 20, yticklabelsize = 20, xlabelsize = 24, ylabelsize = 24),
              Colorbar = (tickcolor = RD_DIM, ticklabelcolor = RD_FG, labelcolor = RD_FG,
                          ticklabelsize = 19, labelsize = 21, spinewidth = 0))
    return merge(t, theme_latexfonts())
end

"""All snapshots: (iter, toml dict, plane arrays)."""
function rd_load(out)
    st = TOML.parsefile(joinpath(out, "static.toml"))
    Nx, Nz = st["Nx"], st["Nz"]
    nsa, nsb = length(st["piv_xs"]), length(st["piv_zs"])
    dir = joinpath(out, "snapshots")
    ks = sort([parse(Int, m.captures[1]) for f in readdir(dir)
               for m in (match(r"^iter_(\d+)\.toml$", f),) if m !== nothing])
    isempty(ks) && error("no snapshots in $dir")
    # SHOWCASE_LAST: drop the flat tail of a converged fit (default: keep all)
    klast = parse(Int, get(ENV, "SHOWCASE_LAST", string(typemax(Int))))
    ks = filter(<=(klast), ks)
    nf, np = Nx * Nz, nsa * nsb
    snaps = map(ks) do k
        d = TOML.parsefile(joinpath(dir, @sprintf("iter_%03d.toml", k)))
        b = rd_bin(joinpath(dir, @sprintf("iter_%03d.bin", k)), 2nf + 2np)
        (; k, d, uf = reshape(b[1:nf], Nx, Nz), wf = reshape(b[(nf + 1):2nf], Nx, Nz),
         up = reshape(b[(2nf + 1):(2nf + np)], nsa, nsb), wp = reshape(b[(2nf + np + 1):end], nsa, nsb))
    end
    piv = rd_bin(joinpath(out, "static_piv.bin"), 3np)
    solid = rd_bin(joinpath(out, "static_solid_plane.bin"), Nx, Nz) .> 0.5
    data = (; u = reshape(piv[1:np], nsa, nsb), w = reshape(piv[(np + 1):2np], nsa, nsb),
            m = reshape(piv[(2np + 1):end], nsa, nsb))
    return st, snaps, data, solid
end

# TinyMLP flat layout -> list of weight matrices (out × in) and bias vectors per layer
function rd_layers(θ, H, L)
    Ws = Matrix{Float64}[]; bs = Vector{Float64}[]
    o = 0
    push!(Ws, reshape(θ[(o + 1):(o + H)], H, 1)); o += H
    push!(bs, θ[(o + 1):(o + H)]); o += H
    for _ in 2:L
        push!(Ws, reshape(θ[(o + 1):(o + H * H)], H, H)); o += H * H
        push!(bs, θ[(o + 1):(o + H)]); o += H
    end
    push!(Ws, reshape(θ[(o + 1):(o + H)], 1, H)); o += H
    push!(bs, θ[(o + 1):(o + 1)])
    return Ws, bs
end

function rd_net_geometry(H, L)
    sizes = vcat(1, fill(H, L), 1)
    pos = [[Point2f(l - 1, (H == 1 ? 0 : (n - (s + 1) / 2) / ((H - 1) / 2))) for n in 1:s]
           for (l, s) in enumerate(sizes)]
    segs = Point2f[]
    for l in 2:length(sizes), i in 1:sizes[l], j in 1:sizes[l - 1]
        push!(segs, pos[l - 1][j], pos[l][i])
    end
    return pos, segs
end

# Edge colour: a zero weight is a dim grey line (never the background colour),
# growing towards cyan (positive) or rose (negative) with |w| / (max |w| of its layer).
function rd_wcol(w, wl)
    t = Float32(clamp(abs(w) / wl, 0, 1))
    c = w >= 0 ? RD_CYAN : RD_ROSE
    b = RD_DIM
    mix(p, q) = Float32(p) + t * (Float32(q) - Float32(p))
    return RGBAf(mix(b.r, c.r), mix(b.g, c.g), mix(b.b, c.b), 0.30f0 + 0.65f0 * t)
end

"""Per-edge colours and widths (one entry per edge) and node colours. `wl[l]` is the
largest |weight| of layer l over the whole fit, so every layer uses its full range."""
function rd_net_values(θ, H, L, wl)
    Ws, bs = rd_layers(θ, H, L)
    col = RGBAf[]; lw = Float32[]
    for (l, W) in enumerate(Ws), i in axes(W, 1), j in axes(W, 2)   # same order as rd_net_geometry
        w = W[i, j]
        push!(col, rd_wcol(w, wl[l]))
        push!(lw, 0.8f0 + 4.4f0 * Float32(min(abs(w) / wl[l], 1.0)))
    end
    nodec = Float32[0.0; reduce(vcat, bs[1:(end - 1)]); 0.0]
    return col, lw, nodec
end

function rd_arrows(xs, zs, U, W, M, scale; stride = 2)
    segs = Point2f[]; heads = Point2f[]; rots = Float32[]
    for jb in 1:stride:length(zs), ia in 1:stride:length(xs)
        M[ia, jb] > 0 || continue
        u, w = U[ia, jb], W[ia, jb]
        (isfinite(u) && isfinite(w)) || continue
        d = scale .* (u, w)
        p0 = Point2f(xs[ia] - d[1] / 2, zs[jb] - d[2] / 2)
        p1 = Point2f(xs[ia] + d[1] / 2, zs[jb] + d[2] / 2)
        push!(segs, p0, p1); push!(heads, p1); push!(rots, atan(d[2], d[1]) - π / 2)
    end
    isempty(segs) && (push!(segs, Point2f(NaN, NaN), Point2f(NaN, NaN)); push!(heads, Point2f(NaN, NaN));
                      push!(rots, 0f0))
    return segs, heads, rots
end

rd_speed(u, w, umax, solid) = map((s, a, b) -> s ? NaN : sqrt(a^2 + b^2) / umax, solid, u, w)

function rd_box_edges(lo, hi)
    c = [Point3f(x, y, z) for x in (lo[1], hi[1]), y in (lo[2], hi[2]), z in (lo[3], hi[3])]
    e = Point3f[]
    for a in 1:2, b in 1:2
        push!(e, c[1, a, b], c[2, a, b], c[a, 1, b], c[a, 2, b], c[a, b, 1], c[a, b, 2])
    end
    return e
end

function render_piv_fit(out; frames = nothing, png = nothing)
    st, snaps, data, solid = rd_load(out)
    CairoMakie.activate!(px_per_unit = parse(Float64, get(ENV, "SHOWCASE_PX", "1")))
    set_theme!(rd_theme())
    Lx, Ly, Lz, h = st["Lx"], st["Ly"], st["Lz"], st["h"]
    umax = st["u_max"]; nu0 = st["nu0"]; lam = st["lambda"]
    H, L = st["H"], st["L"]; nobs = st["n_obs"]
    fx = Float64.(st["fine_xs"]); fz = Float64.(st["fine_zs"])
    px = Float64.(st["piv_xs"]); pz = Float64.(st["piv_zs"])
    yc = st["plane_y"]
    lo = Float64.(st["obstacle_lo"]); hi = Float64.(st["obstacle_hi"])
    γp = Float64.(st["gamma_grid"]); xγ = lam .* γp
    ηt = Float64.(st["eta_true"]) ./ nu0; ηs = Float64.(st["eta_start"]) ./ nu0
    ks = [s.k for s in snaps]; kmax = maximum(ks)
    mis = [s.d["misfit"] for s in snaps]
    θs = [Float64.(s.d["theta"]) for s in snaps]
    allw = reduce(vcat, [reduce(vcat, vec.(rd_layers(θ, H, L)[1])) for θ in θs])
    wmax = max(maximum(abs, allw), 1e-6)
    # per-layer maxima: the output layer starts at (near) zero for a Newtonian start,
    # so a global maximum would leave its edges invisible
    wl = [max(maximum(maximum(abs, rd_layers(θ, H, L)[1][l]) for θ in θs), 1e-6) for l in 1:(L + 1)]
    arrow_scale = 0.9 * 2 * (length(px) > 1 ? px[2] - px[1] : 2h)

    fig = Figure(size = (1600, 900), figure_padding = (22, 22, 10, 8))
    Label(fig[0, 1], "A neural network learns a viscosity law from PIV"; fontsize = 34, halign = :left,
          tellwidth = false, color = RD_FG)
    itlabel = Observable("")
    Label(fig[0, 2], itlabel; fontsize = 30, halign = :right, tellwidth = false, color = RD_CYAN)
    left = fig[1, 1] = GridLayout()
    right = fig[1, 2] = GridLayout()
    colsize!(fig.layout, 1, Relative(0.6))
    optname = get(st, "optimizer", "Adam")
    stepword = optname == "Adam" ? "one Adam step" : "one $(optname) iteration"
    Label(fig[2, 1:2], "Synthetic PIV made by the same solver (Carreau–Yasuda truth, 2 % noise). " *
          "Each frame is $(stepword): steady 3D FV Newton solve + discrete-adjoint gradient, KrakeNN.jl.";
          fontsize = 19, color = RD_DIM, halign = :left, tellwidth = false)

    # ---------------------------------------------------------------- 3D view
    # :fitzoom scales the projected box to touch the cell edges; fixed limits so that
    # the text anchors do not enlarge the box (all anchors lie inside the limits)
    ax3 = Axis3(left[1, 1:2]; aspect = :data, azimuth = 1.40π, elevation = 0.13π, perspectiveness = 0.3,
                protrusions = 0, viewmode = :fitzoom, backgroundcolor = RD_BG,
                limits = (0, Lx, 0, Ly, -0.005, Lz),
                xspinesvisible = false, yspinesvisible = false, zspinesvisible = false,
                xgridvisible = false, ygridvisible = false, zgridvisible = false,
                xticksvisible = false, yticksvisible = false, zticksvisible = false,
                xticklabelsvisible = false, yticklabelsvisible = false, zticklabelsvisible = false,
                xlabelvisible = false, ylabelvisible = false, zlabelvisible = false)
    mesh!(ax3, Rect3f(Point3f(0, 0, -0.004), Vec3f(Lx, Ly, 0.004)); color = RGBAf(0.32, 0.33, 0.38, 0.35))
    fgrid = Point3f[]
    for y in 0:0.125:Ly
        push!(fgrid, Point3f(0, y, 0), Point3f(Lx, y, 0))
    end
    for x in 0:0.125:Lx
        push!(fgrid, Point3f(x, 0, 0), Point3f(x, Ly, 0))
    end
    linesegments!(ax3, fgrid; color = RGBAf(1, 1, 1, 0.06), linewidth = 1)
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
    zm = st["other_planes"]["z_mid"]; xw = st["other_planes"]["x_wake"]
    lines!(ax3, [Point3f(0, 0, zm), Point3f(Lx, 0, zm), Point3f(Lx, Ly, zm), Point3f(0, Ly, zm), Point3f(0, 0, zm)];
           color = (RD_CYAN, 0.45), linewidth = 1.5, linestyle = :dash)
    lines!(ax3, [Point3f(xw, 0, 0), Point3f(xw, Ly, 0), Point3f(xw, Ly, Lz), Point3f(xw, 0, Lz), Point3f(xw, 0, 0)];
           color = (RD_CYAN, 0.45), linewidth = 1.5, linestyle = :dash)
    text!(ax3, Point3f(0.002Lx, 0.01Ly, 0.5Lz); text = "flow →  ", color = RD_ACCENT, fontsize = 22, align = (:right, :center))
    # plane legend as a caption row under the 3D view, never over the box edges
    Label(left[2, 1:2], rich(rich("solid frame", color = RD_CYAN), ": measured PIV plane   ·   ",
                             rich("dashed", color = RD_CYAN), ": two more planes, also fitted");
          fontsize = 19, color = RD_DIM, tellwidth = false, padding = (0, 0, 0, 0))

    # ---------------------------------------------------------------- PIV vs model planes
    axP = Axis(left[3, 1]; title = "synthetic PIV (noisy, coarse windows)", aspect = DataAspect())
    axM = Axis(left[3, 2]; title = "KrakeNN simulation", aspect = DataAspect())
    for ax in (axP, axM)
        hidedecorations!(ax); hidespines!(ax)
        limits!(ax, 0, Lx, 0, Lz)
    end
    spP = map((m, u, w) -> m > 0 ? sqrt(u^2 + w^2) / umax : NaN, data.m, data.u, data.w)
    heatmap!(axP, px, pz, spP; colormap = RD_CMAP_SPEED, colorrange = (0, 1), interpolate = false,
             nan_color = RGBf(0.15, 0.15, 0.18))
    spM = Observable(rd_speed(snaps[1].uf, snaps[1].wf, umax, solid))
    heatmap!(axM, fx, fz, spM; colormap = RD_CMAP_SPEED, colorrange = (0, 1), interpolate = true,
             nan_color = RD_SOLID)
    rect = Rect2f(lo[1], lo[3], hi[1] - lo[1], hi[3] - lo[3])
    for ax in (axP, axM)
        poly!(ax, rect; color = RD_SOLID)
    end
    aP = rd_arrows(px, pz, data.u ./ umax, data.w ./ umax, data.m, arrow_scale)
    linesegments!(axP, aP[1]; color = RGBAf(1, 1, 1, 0.75), linewidth = 1.6)
    scatter!(axP, aP[2]; marker = :utriangle, rotation = aP[3], markersize = 8, color = RGBAf(1, 1, 1, 0.75))
    aMs = Observable(aP[1]); aMh = Observable(aP[2]); aMr = Observable(aP[3])
    linesegments!(axM, aMs; color = RGBAf(1, 1, 1, 0.75), linewidth = 1.6)
    scatter!(axM, aMh; marker = :utriangle, rotation = aMr, markersize = 8, color = RGBAf(1, 1, 1, 0.75))
    Colorbar(left[4, 1:2]; colormap = RD_CMAP_SPEED, limits = (0, 1), vertical = false, flipaxis = false,
             label = "in-plane speed / max speed", height = 12, width = Relative(0.45))
    rowsize!(left, 1, Relative(0.54))
    rowgap!(left, 6); rowgap!(left, 1, 0)

    # ---------------------------------------------------------------- law panel
    axL = Axis(right[1, 1]; xscale = log10, yscale = log10, xlabel = L"\lambda\,\dot{\gamma}",
               ylabel = L"\nu/\nu_0", title = "viscosity law", subtitle = " ", subtitlesize = 19,
               subtitlecolor = RD_FG, subtitlegap = 2)
    etas = [Float64.(s.d["eta"]) ./ nu0 for s in snaps]
    ylo = max(minimum(ηt) / 3, minimum(minimum.(etas)) * 0.8); yhi = min(maximum(ηt) * 3, maximum(maximum.(etas)) * 1.25)
    ylo = min(ylo, minimum(ηt) * 0.8); yhi = max(yhi, maximum(ηt) * 1.25, maximum(ηs) * 1.25)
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
    # legend outside the plotting area (the network curve can go anywhere during the fit)
    Legend(right[2, 1], [LineElement(color = (RD_FG, 0.9), linestyle = :dash, linewidth = 2.5),
                         LineElement(color = RD_CYAN, linewidth = 4),
                         LineElement(color = (RD_DIM, 0.9), linestyle = :dot, linewidth = 1.5)],
           ["true law (hidden)", "network", "start (Newtonian)"]; orientation = :horizontal,
           framevisible = false, labelsize = 19, labelcolor = RD_FG, backgroundcolor = :transparent,
           colgap = 22, patchsize = (30, 12), padding = (0, 0, 0, 0), tellwidth = false, tellheight = true)

    # ---------------------------------------------------------------- network diagram
    axN = Axis(right[3, 1]; title = @sprintf("network: %d → %s → 1, %d weights", 1, join(fill(H, L), " → "),
                                             st["n_params"]))
    hidedecorations!(axN); hidespines!(axN)
    pos, segs = rd_net_geometry(H, L)
    c0, l0, n0 = rd_net_values(θs[1], H, L, wl)
    # one plot per edge (scalar colour and width): avoids relying on per-vertex
    # linewidth vectors of linesegments, whose support differs between backends
    ecols = [Observable(c0[e]) for e in 1:(length(segs) ÷ 2)]
    elws = [Observable(l0[e]) for e in 1:(length(segs) ÷ 2)]
    for e in eachindex(ecols)
        lines!(axN, segs[(2e - 1):(2e)]; color = ecols[e], linewidth = elws[e])
    end
    ncol = Observable(n0)
    nodes = reduce(vcat, pos)
    scatter!(axN, nodes; color = ncol, colormap = RD_CMAP_W, colorrange = (-wmax, wmax), markersize = 20,
             strokecolor = RGBAf(1, 1, 1, 0.6), strokewidth = 1.2)
    text!(axN, pos[1][1] .- Point2f(0.12, 0); text = L"\ln\dot{\gamma}", align = (:right, :center), fontsize = 22)
    text!(axN, pos[end][1] .+ Point2f(0.12, 0); text = L"\ln\nu", align = (:left, :center), fontsize = 22)
    limits!(axN, -0.75, L + 1.6, -1.25, 1.25)

    # ---------------------------------------------------------------- misfit
    axJ = Axis(right[4, 1]; yscale = log10, xlabel = "iteration", ylabel = L"2J/N", title = "misfit to the PIV")
    jlo = min(minimum(mis), 1.0) * 0.6; jhi = max(maximum(mis), 1.0) * 1.6
    limits!(axJ, -0.5, max(kmax, 1) + 0.5, jlo, jhi)
    hlines!(axJ, [1.0]; color = (RD_DIM, 0.8), linestyle = :dash, linewidth = 1.5)
    text!(axJ, max(kmax, 1), 1.0; text = "noise level", color = RD_DIM, fontsize = 17, align = (:right, :bottom))
    lines!(axJ, ks, mis; color = (RD_DIM, 0.35), linewidth = 1.5)
    jpath = Observable(Point2f[Point2f(ks[1], mis[1])])
    lines!(axJ, jpath; color = RD_ACCENT, linewidth = 3)
    jcur = Observable([Point2f(ks[1], mis[1])])
    scatter!(axJ, jcur; color = (RD_ACCENT, 0.25), markersize = 26)
    scatter!(axJ, jcur; color = RD_ACCENT, markersize = 11, strokecolor = :white, strokewidth = 1)
    rowsize!(right, 1, Relative(0.42)); rowsize!(right, 3, Relative(0.25))
    rowgap!(right, 8); rowgap!(right, 1, 4)

    function update!(n)
        s = snaps[n]
        sp = rd_speed(s.uf, s.wf, umax, solid)
        sp3[] = sp; spM[] = sp
        a = rd_arrows(px, pz, s.up ./ umax, s.wp ./ umax, data.m, arrow_scale)
        aMs.val = a[1]; aMh.val = a[2]; aMr[] = a[3]; notify(aMs); notify(aMh)
        ηo[] = etas[n]
        c, l, nc = rd_net_values(θs[n], H, L, wl)
        for e in eachindex(ecols)
            ecols[e][] = c[e]; elws[e][] = l[e]
        end
        ncol[] = nc
        jpath[] = [Point2f(ks[q], mis[q]) for q in 1:n]
        jcur[] = [Point2f(ks[n], mis[n])]
        itlabel[] = @sprintf("iteration %d / %d", s.k, kmax)
        axL.subtitle = @sprintf("law error in shaded range: %.0f %%", 100 * s.d["law_err_max"])
        axM.title = @sprintf("KrakeNN simulation, iteration %d", s.k)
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
    hs = parse(Int, get(ENV, "SHOWCASE_HOLD_START", "4")); he = parse(Int, get(ENV, "SHOWCASE_HOLD_END", "16"))
    seq = vcat(fill(1, hs), collect(1:length(snaps)), fill(length(snaps), he))
    gif = joinpath(out, "piv_fit_3d.gif")
    CairoMakie.record(update!, fig, gif, seq; framerate = parse(Int, get(ENV, "SHOWCASE_FPS", "10")))
    println("written ", gif, " (", length(seq), " frames, ", round(filesize(gif) / 2^20; digits = 1), " MiB)")
    update!(length(snaps))
    save(joinpath(out, "piv_fit_3d_frame.png"), fig)
    println("written ", joinpath(out, "piv_fit_3d_frame.png"))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    render_piv_fit(abspath(isempty(ARGS) ? joinpath(@__DIR__, "output") : ARGS[1]))
end
