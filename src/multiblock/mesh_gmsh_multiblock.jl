# =====================================================================
# Multi-block mesh loader from gmsh (v0.3 Phase B.1).
#
# Reads ALL 2D physical surfaces of a `.geo` (which is then meshed with
# `gmsh.model.mesh.generate(2)`) or a pre-meshed `.msh` and produces a
# `MultiBlockMesh2D`: one `Block` per surface, with inter-block
# `Interface`s auto-detected from shared curves or from explicit
# `interface_names` physical-line tags.
#
# Edge tags
# ---------
# Each block has 4 edges (:west, :east, :south, :north) identified by
# their logical indices on the structured layout (ξ = 1, ξ = Nξ, η = 1,
# η = Nη). Each bounding gmsh curve is matched to one of those 4 edges
# by comparing its geometric endpoints to the 4 corner points of the
# loaded layout. The curve's physical group name (if any) becomes the
# edge tag.
#
# - If a curve carries a physical name listed in `interface_names`
#   (default: "interface"), the edge is tagged `:interface`.
# - If the curve is shared between two surfaces (gmsh's natural case
#   for a conforming multi-block mesh) and has no physical name, the
#   edge is tagged `:interface` too.
# - Otherwise the tag is `Symbol(physical_name)`; with no physical
#   name the tag defaults to `:wall`.
#
# Interface detection
# -------------------
# Every edge tagged `:interface` is paired with exactly one mate across
# a different block by spatial colocation of the edge coordinates.
# Both the shared-node (zero offset) and one-cell non-overlap
# topologies are accepted; the sanity check issues a `:warning` on
# shared-node (current `exchange_ghost_2d!` expects non-overlap — see
# `src/multiblock/exchange.jl`).
#
# Block ids
# ---------
# `Symbol(physical_surface_name)` if the surface is in exactly one
# physical surface group with a non-empty name; otherwise
# `Symbol("block_<gmsh_tag>")`.
# =====================================================================

"""
    load_gmsh_multiblock_2d(path; FT=Float64, layout=:auto,
                             interface_names=("interface",), tol=1e-9)
        -> (mbm::MultiBlockMesh2D, groups::GmshPhysicalGroups)

Requires adding Gmsh to the active environment (`] add Gmsh`) and `using Gmsh`.

Load every 2D surface from a gmsh file into a `MultiBlockMesh2D`. Each
physical surface becomes a `Block`; inter-block `Interface`s are
auto-detected from shared curves or from curves tagged with a name in
`interface_names`.

Arguments:
- `path`: `.geo` (re-meshed on the fly) or `.msh` file path.
- `FT`: element type for the mesh coordinates (default Float64).
- `layout`: per-surface layout strategy. `:axis_aligned`, `:topological`,
  or `:auto` (try axis-aligned, fall back to topological).
- `interface_names`: tuple of physical-line names that mark an edge as
  a multi-block interface. Default: `("interface",)`.
- `tol`: absolute tolerance used by the corner-matching step.

Returns `(mbm, groups)` where `mbm` carries the blocks + interfaces and
`groups` is the `GmshPhysicalGroups` map of the whole model (same form
as `load_gmsh_mesh_2d`).

The returned `mbm` has NOT been passed through `sanity_check_multiblock`;
run it before launching a simulation.
"""
load_gmsh_multiblock_2d(args...; kwargs...) = error(_GMSH_LOAD_ERROR)

# Match a curve to one of the 4 logical edges of a structured block.
# Endpoint-only matching is ambiguous when multiple curves share a
# corner; we break the tie by checking the curve midpoint against the
# edge midpoint. Returns `:unknown` if no candidate edge has both
# endpoint AND midpoint agreement.
function _match_curve_to_edge(p1, p2, curve_mid,
                                corner_WS, corner_ES, corner_WN, corner_EN,
                                mid_west, mid_east, mid_south, mid_north, tol)
    near(a, b, t=tol) = hypot(a[1] - b[1], a[2] - b[2]) < t
    # For the endpoint test use `tol`; for the midpoint test use a
    # larger tol scaled by the edge length (we only need "on this edge
    # rather than the neighbour", not geometric equality).
    candidates = (
        (:west,  corner_WS, corner_WN, mid_west),
        (:east,  corner_ES, corner_EN, mid_east),
        (:south, corner_WS, corner_ES, mid_south),
        (:north, corner_WN, corner_EN, mid_north),
    )
    best_edge = :unknown
    best_mid_err = Inf
    for (edge_sym, c_a, c_b, mid_e) in candidates
        ok = (near(p1, c_a) && near(p2, c_b)) || (near(p1, c_b) && near(p2, c_a))
        ok || continue
        mid_err = hypot(curve_mid[1] - mid_e[1], curve_mid[2] - mid_e[2])
        if mid_err < best_mid_err
            best_mid_err = mid_err
            best_edge = edge_sym
        end
    end
    return best_edge
end

# Pair every edge tagged :interface with its mate across a different
# block. Matching criterion: geometric colocation (shared-node) or
# one-cell offset (non-overlap). Pair type (east↔west vs same-side
# etc.) depends on the per-block logical ξ/η orientation produced by
# the layout helper, which is fixed by Transfinite Surface corner
# ordering for axis-aligned blocks but arbitrary for topologically-
# walked O-grid blocks. The sanity check further constrains aligned
# orientations for the current `exchange_ghost_2d!` kernel.
function _autodetect_interfaces_2d(blocks, tol)
    edge_list = Tuple{Symbol, Symbol, Vector, Vector}[]
    for b in blocks
        for e in EDGE_SYMBOLS_2D
            getproperty(b.boundary_tags, e) === INTERFACE_TAG || continue
            xs, ys = edge_coords(b, e)
            push!(edge_list, (b.id, e, xs, ys))
        end
    end
    interfaces = Interface[]
    used = Set{Int}()
    for i in 1:length(edge_list)
        (i in used) && continue
        bid_i, edge_i, xs_i, ys_i = edge_list[i]
        best_j = 0
        best_err = Inf
        edge_len = hypot(xs_i[end] - xs_i[1], ys_i[end] - ys_i[1])
        n_cells_i = length(xs_i) - 1
        dx_est = n_cells_i > 0 ? edge_len / n_cells_i : edge_len
        for j in (i+1):length(edge_list)
            (j in used) && continue
            bid_j, edge_j, xs_j, ys_j = edge_list[j]
            bid_j === bid_i && continue
            length(xs_j) == length(xs_i) || continue
            err_aligned = maximum(hypot.(xs_i .- xs_j, ys_i .- ys_j))
            err_flip    = maximum(hypot.(xs_i .- reverse(xs_j),
                                           ys_i .- reverse(ys_j)))
            err = min(err_aligned, err_flip)
            if err < best_err
                best_err = err
                best_j = j
            end
        end
        # Accept shared-node (≈ 0) or up to one-cell offset (non-overlap).
        if best_j != 0 && best_err <= 2 * dx_est + tol
            bid_j, edge_j, _, _ = edge_list[best_j]
            push!(interfaces, Interface(; from=(bid_i, edge_i),
                                          to=(bid_j, edge_j)))
            push!(used, i); push!(used, best_j)
        end
    end
    return interfaces
end
