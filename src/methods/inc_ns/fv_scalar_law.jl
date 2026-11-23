"""
    FVStateScalar(k)

Scalar-law input selecting transported scalar `k` of a steady 2D FV problem.
The index follows the order of `energy=(e1, e2, ...)` and is checked when the
problem is built. Laws see absolute values, `theta_k + T_ref_k`. Interior and
periodic faces use the mean of the two fluid cells; wall and heating inputs
use the fluid-cell value. `FVStateScalar(1)` also accepts bare `energy=e1`.
The index is a type parameter so device kernels read a compile-time slot.
"""
struct FVStateScalar{K} end
FVStateScalar(k::Integer) = FVStateScalar{Int(k)}()

struct _FVShiftedStateScalar{K,T}
    Tref::T
end
const _FVAnyStateScalar = Union{FVStateScalar,_FVShiftedStateScalar}
_fv_state_scalar_index(::FVStateScalar{K}) where {K} = K
_fv_state_scalar_index(::_FVShiftedStateScalar{K}) where {K} = K
_fv_law_input_supported(::_FVAnyStateScalar) = true
_fv_law_input_backend(::_FVAnyStateScalar, theta) = true
_fv_law_input_shape(::_FVAnyStateScalar, shape) = length(shape) == 2
_fv_adapt_law_input(to, f::_FVAnyStateScalar) = f
_fv_law_input_eltype(::Type{<:FVStateScalar}) = Bool
_fv_law_input_eltype(::Type{<:_FVShiftedStateScalar}) = Bool
function _fv_validate_state_law_input(f::_FVAnyStateScalar, g)
    k = _fv_state_scalar_index(f)
    n = _fv_nscalars(g.layout)
    g isa FVGrid2D || throw(ArgumentError("FVStateScalar requires a 2D FV problem"))
    1 <= k <= n || throw(ArgumentError("FVStateScalar($k) requires 1 <= k <= $n transported scalars"))
    return nothing
end

# Nothing means no shift: even adding zero is avoided, as for the original
# FVStateTemperature view. Both the slot and the shift branch specialize.
struct _FVScalarView{K,T,U,G,R} <: AbstractMatrix{T}
    state::U
    grid::G
    Tref::R
end
_FVScalarView(U, g, ::Val{K}, Tref) where {K} =
    _FVScalarView{K,eltype(U),typeof(U),typeof(g),typeof(Tref)}(U, g, Tref)
Base.size(v::_FVScalarView) = (v.grid.Nx, v.grid.Ny)
@inline _fv_scalar_absolute(value, ::Nothing) = value
@inline _fv_scalar_absolute(value, Tref) = value + Tref
@inline Base.getindex(v::_FVScalarView{K}, i::Int, j::Int) where {K} =
    _fv_scalar_absolute(_fv_val(v.state, v.grid, i, j, _fv_scalar_slot(v.grid.layout, K)), v.Tref)
@inline _fv_bind_law_input(::FVStateScalar{K}, U, g::FVGrid2D) where {K} =
    _FVScalarView(U, g, Val(K), nothing)
@inline _fv_bind_law_input(f::_FVShiftedStateScalar{K}, U, g::FVGrid2D) where {K} =
    _FVScalarView(U, g, Val(K), f.Tref)

_fv_shift_law_input(::FVStateScalar{K}, Tref) where {K} =
    iszero(Tref) ? FVStateScalar{K}() : _FVShiftedStateScalar{K,typeof(Tref)}(Tref)
_fv_shift_law_input(::_FVShiftedStateScalar{K}, Tref) where {K} =
    _fv_shift_law_input(FVStateScalar{K}(), Tref)
_fv_shift_scalar_law_input(f, es) = _fv_shift_law_input(f, first(es).Tref)
function _fv_shift_scalar_law_input(f::_FVAnyStateScalar, es)
    k = _fv_state_scalar_index(f)
    1 <= k <= length(es) || throw(ArgumentError(
        "FVStateScalar($k) requires 1 <= k <= $(length(es)) transported scalars"))
    return _fv_shift_law_input(f, es[k].Tref)
end
_fv_shift_viscosity(v, es::_FVScalarsData) = _fv_shift_viscosity(v, first(es.scalars).Tref)
_fv_shift_viscosity(v::FVLawViscosity, es::_FVScalarsData) =
    FVLawViscosity(v.law, v.theta, map(f -> _fv_shift_scalar_law_input(f, es.scalars), v.fields), v.eps)
_fv_shift_viscosity(v::_FVThermalGNFViscosity, es::_FVScalarsData) =
    _fv_shift_viscosity(v, first(es.scalars).Tref)

@inline _fv_reference_law_input(::_FVAnyStateScalar, temperature) = _FVUniformTemperature(temperature)
@inline _fv_reference_law_input(::_FVAnyStateTemperature, temperatures::Tuple) =
    _FVUniformTemperature(first(temperatures))
@inline _fv_reference_law_input(f::_FVAnyStateScalar, temperatures::Tuple) =
    _FVUniformTemperature(temperatures[_fv_state_scalar_index(f)])
_fv_scalar_reference(e) = minimum(_fv_energy_prescribed_temperatures(e))
_fv_scalars_reference_viscosity(v, es::_FVScalarsData) =
    _fv_reference_viscosity(v, _fv_scalar_reference(first(es.scalars)))
_fv_scalars_reference_viscosity(v::FVLawViscosity, es::_FVScalarsData) =
    _fv_reference_viscosity(v, map(_fv_scalar_reference, es.scalars))

# Used only while building the host Jacobian pattern, never inside a kernel.
function _fv_state_scalar_slots(v::FVLawViscosity)
    indices = [_fv_state_scalar_index(f) for f in v.fields if _fv_state_scalar_index(f) > 0]
    return Tuple(sort!(unique!(indices)))
end

# Every scalar reuses the same four oriented face inputs and the same cell
# heating input: neither gradient reconstruction nor law fields depend on the
# transported equation. Rewriting inputs is identical; sensitivities must sum.
_fv_law_slots(::_FVScalarsData) = Val(5)
@inline function _fv_law_scalar_capture!(sensitivity, lambda, c, b, U, tag, nu, bvel, g, i, j, v,
                                        es::Tuple, ss::Tuple, qcut, wvel, closure, face_pair, slots::Val)
    _fv_law_scalars_capture_tuple!(sensitivity, lambda, c, b, U, tag, nu, bvel, g, i, j, v,
                                   es, ss, qcut, wvel, closure, face_pair, slots, Val(1))
    return nothing
end
@inline _fv_law_scalars_capture_tuple!(sensitivity, lambda, c, b, U, tag, nu, bvel, g, i, j, v,
                                       ::Tuple{}, ::Tuple{}, qcut, wvel, closure, face_pair,
                                       ::Val, ::Val) = nothing
@inline function _fv_law_scalars_capture_tuple!(sensitivity, lambda, c, b, U, tag, nu, bvel, g, i, j, v,
                                               es::Tuple, ss::Tuple, qcut, wvel, closure, face_pair,
                                               slots::Val{N}, ::Val{K}) where {N,K}
    slot = _fv_scalar_slot(g.layout, K)
    r = _fv_energy_cell(U, tag, nu, bvel, g, i, j, v, first(es), first(ss), Val(false),
                        qcut, wvel, closure, face_pair, slot)
    partials = ForwardDiff.partials(r)
    @inbounds for d in 1:N
        sensitivity[c, d] -= lambda[b + slot] * partials[d]
    end
    _fv_law_scalars_capture_tuple!(sensitivity, lambda, c, b, U, tag, nu, bvel, g, i, j, v,
                                   Base.tail(es), Base.tail(ss), qcut, wvel, closure, face_pair,
                                   slots, Val(K + 1))
    return nothing
end
