# Tuple transport uses the existing energy operator with a compile-time slot.
# A one-tuple lowers to the historical data type, preserving its entire path.
struct _FVScalarsData{N,E<:Tuple}
    scalars::E
end
_FVScalarsData(es::NTuple{N,Any}) where {N} = _FVScalarsData{N,typeof(es)}(es)
const _FVScalarsProblem = FVSteadyProblem2D{<:FVGrid2D,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:_FVScalarsData}

_fv_energy_layout(::Nothing) = FVFieldLayout{0}()
_fv_energy_layout(::FVEnergy) = FVFieldLayout{1}()
function _fv_energy_layout(es::Tuple)
    !isempty(es) && all(e -> e isa FVEnergy, es) ||
        throw(ArgumentError("energy must be FVEnergy or a nonempty tuple of FVEnergy models"))
    return FVFieldLayout{length(es)}()
end
_fv_energy_layout(e) = throw(ArgumentError("energy must be FVEnergy or a nonempty tuple of FVEnergy models"))
_fv_energy_count(::_FVEnergyData) = 1
_fv_energy_count(::_FVScalarsData{N}) where {N} = N
function _fv_lower_energy(es::Tuple, g, tag, immersed, ::Type{T}) where {T}
    _fv_energy_layout(es)  # Validate direct internal callers as well.
    data = map(e -> _fv_lower_energy(e, g, tag, immersed, T), es)
    return length(data) == 1 ? first(data) : _FVScalarsData(data)
end

_fv_energy_args(e::_FVScalarsData) =
    (map(s -> first(_fv_energy_args(s)), e.scalars), map(s -> s.source, e.scalars))
_fv_energy_eltype(e::_FVScalarsData) = promote_type(map(_fv_energy_eltype, e.scalars)...)
_fv_adapt_energy(to, e::_FVScalarsData) = _FVScalarsData(map(s -> _fv_adapt_energy(to, s), e.scalars))
function KernelAbstractions.Adapt.adapt_structure(to, e::_FVEnergyData)
    source = KernelAbstractions.Adapt.adapt(to, e.source)
    return _FVEnergyData(e.alpha, e.sigma, e.sigma_nom, e.boundary, e.dirichlet, e.scheme,
                         source, e.Tref, e.solid, e.solid_dirichlet)
end
KernelAbstractions.Adapt.adapt_structure(to, e::_FVScalarsData) =
    _FVScalarsData(KernelAbstractions.Adapt.adapt(to, e.scalars))

# The hook is resolved when a problem is built, after fv_scalar_law is loaded.
function FVSteadyProblem2D(grid::FVGrid2D, tag, nu, bvel, src, visc, immersed,
                           energy::_FVScalarsData, flowrate, slip = nothing)
    v = _fv_shift_viscosity(visc, energy)
    return FVSteadyProblem2D{typeof(grid),typeof(tag),typeof(nu),typeof(bvel),typeof(src),
                             typeof(v),typeof(immersed),typeof(energy),typeof(flowrate),typeof(slip)}(
        grid, tag, nu, bvel, src, v, immersed, energy, flowrate, slip)
end

# Each recursion step specializes first/tail and Val(K). Sources can have
# different concrete wrapper types; no runtime tuple indexing reaches a kernel.
@inline function _fv_scalar_rows!(R, U, tag, nu, bvel, g, visc,
                                  energy::Tuple, source::Tuple, i, j,
                                  qcut, wvel, closure, face_pair, b)
    _fv_scalar_rows_tuple!(R, U, tag, nu, bvel, g, visc, energy, source, i, j,
                           qcut, wvel, closure, face_pair, b, Val(1))
end
@inline _fv_scalar_rows_tuple!(R, U, tag, nu, bvel, g, visc, ::Tuple{}, ::Tuple{}, i, j,
                               qcut, wvel, closure, face_pair, b, ::Val) = nothing
@inline function _fv_scalar_rows_tuple!(R, U, tag, nu, bvel, g, visc, es::Tuple, ss::Tuple, i, j,
                                       qcut, wvel, closure, face_pair, b, ::Val{K}) where {K}
    r = _fv_scalar_residual(first(es), first(ss), U, tag, nu, bvel, g, i, j, visc, K,
                            qcut, wvel, closure, face_pair)
    @inbounds R[b + _fv_scalar_slot(g.layout, K)] = r
    _fv_scalar_rows_tuple!(R, U, tag, nu, bvel, g, visc, Base.tail(es), Base.tail(ss), i, j,
                           qcut, wvel, closure, face_pair, b, Val(K + 1))
    return nothing
end

@inline function _fv_energy_floor_cell!(Fl, U, tag, nu, bvel, g, i, j, visc,
                                        es::Tuple, ss::Tuple, C, qcut, wvel, closure, face_pair)
    _fv_scalars_floor_tuple!(Fl, U, tag, nu, bvel, g, i, j, visc, es, ss, C,
                             qcut, wvel, closure, face_pair, Val(1))
end
@inline _fv_scalars_floor_tuple!(Fl, U, tag, nu, bvel, g, i, j, visc, ::Tuple{}, ::Tuple{}, C,
                                 qcut, wvel, closure, face_pair, ::Val) = nothing
@inline function _fv_scalars_floor_tuple!(Fl, U, tag, nu, bvel, g, i, j, visc, es::Tuple, ss::Tuple, C,
                                         qcut, wvel, closure, face_pair, ::Val{K}) where {K}
    slot = _fv_scalar_slot(g.layout, K)
    s = _fv_energy_cell(U, tag, nu, bvel, g, i, j, visc, first(es), first(ss), Val(true),
                        qcut, wvel, closure, face_pair, slot)
    @inbounds Fl[fv_index(g, i, j, slot)] = C * eps(typeof(s)) * s
    _fv_scalars_floor_tuple!(Fl, U, tag, nu, bvel, g, i, j, visc, Base.tail(es), Base.tail(ss), C,
                             qcut, wvel, closure, face_pair, Val(K + 1))
    return nothing
end

function _fv_state_scalar_tuple(prob, u, v, p, fields::Tuple)
    length(fields) == 1 || throw(DimensionMismatch("one field per transported scalar is required"))
    return fv_state(prob, u, v, p, first(fields))
end
function fv_state(prob::_FVScalarsProblem, u, v, p, fields)
    fields isa Tuple && length(fields) == _fv_energy_count(prob.energy) ||
        throw(DimensionMismatch("one field per transported scalar is required as a tuple"))
    U = fv_state(prob, u, v, p)
    g = prob.grid
    for (k, (field, e)) in enumerate(zip(fields, prob.energy.scalars))
        field isa AbstractMatrix && size(field) != (g.Nx, g.Ny) &&
            throw(DimensionMismatch("scalar $k must match the grid"))
        for j in 1:g.Ny, i in 1:g.Nx
            value = field isa Number ? field : field isa AbstractMatrix ? field[i, j] :
                field((i - 0.5) * g.h, (j - 0.5) * g.h)
            prob.tag[i, j] == FV_CELL_SOLID || (value -= e.Tref)
            U[fv_index(g, i, j, _fv_scalar_slot(g.layout, k))] = value
        end
    end
    return U
end
function fv_fields(prob::_FVScalarsProblem, U::AbstractVector)
    g = prob.grid
    length(U) == fv_nunknowns(prob) || throw(DimensionMismatch("state length does not match problem"))
    A = reshape(Array(U)[1:fv_nunknowns(g)], _fv_nfields(g), g.Nx, g.Ny)
    tag = Array(prob.tag)
    fields = ntuple(Val(_fv_energy_count(prob.energy))) do k
        e = prob.energy.scalars[k]
        theta = A[_fv_scalar_slot(g.layout, k), :, :]
        iszero(e.Tref) ? theta : [tag[c] == FV_CELL_SOLID ? theta[c] : theta[c] + e.Tref
                                 for c in CartesianIndices(theta)]
    end
    return A[1, :, :], A[2, :, :], A[3, :, :], fields...
end

# State inputs of viscosity laws, expressed as scalar indices (not storage slots).
# Scalar-law selectors extend this seam without changing face traversal.
_fv_state_scalar_slots(visc) = _fv_has_state_temperature(visc) ? (1,) : ()
function _fv_scalar_dependencies(prob, equation, s)
    uv = (s.star..., s.cross_u..., s.cross_v...)
    scalar = (equation, (s.star..., s.axis2...))
    extra = Tuple((_fv_scalar_slot(prob.grid.layout, k), s.star)
                  for k in _fv_state_scalar_slots(prob.visc)
                  if _fv_scalar_slot(prob.grid.layout, k) != equation)
    return ((1, uv), (2, uv), (3, (s.star..., s.axis2...)), scalar, extra...)
end
# M3 corrects the same wall mass flux in every scalar row. The existing mass
# module adds scalar 1; extend only the missing rows here, keeping it untouched.
function _fv_scalars_mass_pattern!(I, J, prob)
    prob.energy isa _FVScalarsData || return nothing
    m = _fv_mass(prob.immersed)
    m === nothing && return nothing
    g = prob.grid; n = fv_nunknowns(g)
    for k in eachindex(m.Q), l in m.faceptr[k]:m.faceptr[k+1]-1
        _, i, j = m.faces[:, l]
        for scalar in 2:_fv_nscalars(g.layout)
            push!(I, fv_index(g, i, j, _fv_scalar_slot(g.layout, scalar)))
            push!(J, n + k)
        end
    end
    return nothing
end

function _fv_energy_scales(prob, ::_FVScalarsData)
    p = prob.nu isa Array ? prob : fv_adapt(Array, prob)
    es = p.energy.scalars
    base = _fv_energy_scales(p, first(es))
    g = p.grid; H = g.Ny * g.h
    deltaT = map(es) do e
        temperatures = _fv_energy_prescribed_temperatures(e)
        spread = maximum(temperatures) - minimum(temperatures)
        max(e.sigma_nom * base.nu_ref * base.Uc^2 / e.alpha, spread, 1.0)
    end
    energy = map((e, d) -> e.alpha * d * g.h^2 / H^2, es, deltaT)
    equations = (base.equations[1], base.equations[2], base.equations[3], energy...)
    p.flowrate === nothing || (equations = (equations..., base.Uc))
    return (; Uc=base.Uc, nu_ref=base.nu_ref, deltaT, equations)
end

@inline _fv_scalar_increment(dU, layout::FVFieldLayout{1}, cell) =
    @inbounds abs(dU[_fv_cell_index(layout, cell, _fv_scalar_slot(layout, 1))])
@inline function _fv_scalar_increment(dU, layout, cell)
    value = 0.0
    @inbounds for scalar in 1:_fv_nscalars(layout)
        value = max(value, abs(dU[_fv_cell_index(layout, cell, _fv_scalar_slot(layout, scalar))]))
    end
    return value
end
@kernel function _fv_scalars_increment_kernel!(Pt, @Const(dU), layout, ncell, per, deltaT)
    t = @index(Global)
    value = 0.0
    @inbounds for cell in ((t-1)*per+1):min(t*per,ncell), scalar in 1:_fv_nscalars(layout)
        k = _fv_cell_index(layout, cell, _fv_scalar_slot(layout, scalar))
        value = max(value, abs(dU[k]) / deltaT[scalar])
    end
    @inbounds Pt[1, t] = value
end
# Bare energy keeps its historical increment in kelvin. Tuple transport reports
# the largest increment divided by its own scalar scale, with gate 1e-10.
function _fv_temperature_increment(nb, dU, scales)
    scales.deltaT isa Tuple || return _fv_temperature_increment(nb, dU)
    backend = KernelAbstractions.get_backend(dU)
    _fv_scalars_increment_kernel!(backend, 64)(nb.dev, dU, nb.layout, nb.ncell, nb.per, scales.deltaT;
                                               ndrange=size(nb.dev, 2))
    KernelAbstractions.synchronize(backend)
    H = nb.dev isa Array ? nb.dev : copyto!(nb.host, nb.dev)
    return maximum(view(H, 1, :))
end
_fv_scalar_increment_ok(increment, deltaT::Real) = increment <= 1e-10 * deltaT
_fv_scalar_increment_ok(increment, deltaT::Tuple) = increment <= 1e-10
_fv_is_scalar_equation(layout, equation) =
    any(k -> equation == _fv_scalar_slot(layout, k), 1:_fv_nscalars(layout))

function _fv_initial_temperatures!(initial, problem)
    _fv_initial_temperatures!(initial, problem, problem.energy)
end
function _fv_initial_temperatures!(initial, problem, e::_FVEnergyData, k=1)
    Tw = minimum(_fv_energy_prescribed_temperatures(e))
    for cell in eachindex(problem.tag)
        initial[_fv_cell_index(problem.grid, cell, _fv_scalar_slot(problem.grid.layout, k))] =
            problem.tag[cell] == FV_CELL_SOLID ? 0.0 : Tw - e.Tref
    end
    return initial
end
function _fv_initial_temperatures!(initial, problem, es::_FVScalarsData)
    for (k, e) in enumerate(es.scalars)
        _fv_initial_temperatures!(initial, problem, e, k)
    end
    return initial
end
_fv_scalar_result_fields(fields::Tuple{Any,Any,Any,Any}) = (; T=fields[4])
_fv_scalar_result_fields(fields::Tuple) = (; T=fields[4], scalars=fields[4:end])

# These APIs have single-temperature contracts;
# accepting a tuple here would drop equations or use the wrong reference.
_fv_single_scalar_only(feature) = throw(ArgumentError("$feature supports one transported scalar only"))
fv_energy_solver(prob::_FVScalarsProblem, U::AbstractVector; kwargs...) =
    _fv_single_scalar_only("frozen-flow energy solve")
fv_thermal_continuation(prob::_FVScalarsProblem; kwargs...) =
    _fv_single_scalar_only("heating continuation")
fv_mean_temperature(prob::_FVScalarsProblem; kwargs...) =
    _fv_single_scalar_only("temperature objectives")
fv_temperature_l2(prob::_FVScalarsProblem, target; kwargs...) =
    _fv_single_scalar_only("temperature objectives")
fv_immersed_wall_heat(U, prob::_FVScalarsProblem) =
    _fv_single_scalar_only("immersed wall heat diagnostic")
