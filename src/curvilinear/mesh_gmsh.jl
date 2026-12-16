# ===========================================================================
# Load a 2D/3D structured mesh produced by gmsh (Transfinite block) into a
# CurvilinearMesh. Companion to mesh_from_arrays.jl: this file is the reader,
# the spline + metric pipeline lives there.
#
# Two layout-detection strategies are exposed:
#   :axis_aligned (default, Phase A)
#       Sort node coordinates lex (Y then X in 2D) and reshape into (Nξ, Nη).
#       Robust for any Transfinite block whose physical layout is axis-
#       aligned (Cartesian, stretched_box, channel with rectangular blocks).
#       Fails on O-grid / annulus where physical X is not monotone in ξ.
#
#   :topological (Phase B, TODO)
#       Edge-walk the quad/hex connectivity to recover (Nξ, Nη[, Nζ]) for
#       any Transfinite block, including O-grids. Heavier, ~150 lines.
#
# Physical groups are read so the caller can map BCSpec faces to gmsh tags
# without hand-coding indices. See `gmsh_physical_groups`.
# ===========================================================================

"""
    GmshPhysicalGroups

Per-tag mapping returned alongside a mesh: `name => tag` for each Physical
group, and `tag => geo_entities` (the ξ/η/ζ entity ids the user can match
to a face of the structured block).
"""
struct GmshPhysicalGroups
    by_name::Dict{String, Int}              # name → physical tag
    by_tag::Dict{Int, Vector{Int}}          # physical tag → geo entities
    dim::Dict{Int, Int}                     # physical tag → topological dim
end

"""
    load_gmsh_mesh_2d(path; surface_tag=nothing, layout=:axis_aligned, FT=Float64)
        -> (mesh::CurvilinearMesh, groups::GmshPhysicalGroups)

Requires adding Gmsh to the active environment (`] add Gmsh`) and `using Gmsh`.

Open a gmsh `.msh` (or `.geo` followed by `gmsh.model.mesh.generate`) and
build a `CurvilinearMesh` from the nodes of the surface tagged
`surface_tag` (auto if exactly one surface is present). The mesh must
have been generated as a Transfinite quadrangular block.

`layout=:axis_aligned`: sort nodes lex (Y, X) and reshape; works for
any Transfinite block whose physical layout is axis-aligned.

`layout=:topological`: TODO — edge-walk the connectivity (needed for
O-grids, where physical X is not monotone in ξ).

Returns the `CurvilinearMesh` and a `GmshPhysicalGroups` struct mapping
physical names/tags to the geo entities the user can assign to BCSpec
faces.
"""
load_gmsh_mesh_2d(args...; kwargs...) = error(_GMSH_LOAD_ERROR)

"""
    load_gmsh_mesh_3d(path; volume_tag=nothing, layout=:axis_aligned, FT=Float64)
        -> (mesh::CurvilinearMesh3D, groups::GmshPhysicalGroups)

Requires adding Gmsh to the active environment (`] add Gmsh`) and `using Gmsh`.

3D counterpart. Same Phase A axis-aligned layout: lex sort on (z, y, x)
then reshape to `(Nξ, Nη, Nζ)`.
"""
load_gmsh_mesh_3d(args...; kwargs...) = error(_GMSH_LOAD_ERROR)

const _GMSH_LOAD_ERROR =
    "Gmsh mesh import requires Gmsh: add Gmsh to the active environment (`] add Gmsh`) and load it with `using Gmsh`."
