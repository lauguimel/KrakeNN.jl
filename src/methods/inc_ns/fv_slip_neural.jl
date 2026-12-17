"""
    FVNeuralSlip(theta; stress_scale=1, velocity_scale=1)

Smooth, odd, monotone wall slip law with `H >= 1` tanh units. `theta` is a
host vector or tuple of `2H+1` finite real parameters, ordered as
`(raw_linear, raw_amplitudes[1:H]..., raw_slopes[1:H]...)`. Parameters are
stored in an immutable tuple suitable for device kernels. Both fixed scales
must be finite and positive. With `x = tau/stress_scale`, the velocity is

`velocity_scale * (softplus(raw_linear)*x + sum(softplus(a[k])*tanh(softplus(w[k])*x)))`.

Positive coefficients make the law increasing and concave for positive stress
(convex for negative stress). It cannot represent positive-stress convexity or
an inflection on that half-axis. Softplus is evaluated without exponential
overflow; extremely negative raw parameters can underflow to zero, giving
non-strict monotonicity in floating-point arithmetic.

Use [`fv_slip_parameters`](@ref) and [`fv_slip_law`](@ref) for parameter
extraction and rebuilding, including ForwardDiff dual parameters. This law
uses the existing [`FVSlipWalls`](@ref) Newton and first-derivative path.
"""
struct FVNeuralSlip{N,T,S,V} <: FVSlipLaw
    theta::NTuple{N,T}
    stress_scale::S
    velocity_scale::V
end
function FVNeuralSlip(theta::Tuple{Vararg{Real}}; stress_scale::Real=1,
                      velocity_scale::Real=1)
    length(theta) >= 3 && isodd(length(theta)) ||
        throw(ArgumentError("neural slip requires 2H+1 parameters with H >= 1"))
    all(t -> isfinite(_fv_ib_primal(t)), theta) ||
        throw(ArgumentError("neural slip parameters must be finite"))
    all(s -> isfinite(_fv_ib_primal(s)) && _fv_ib_primal(s) > 0,
        (stress_scale, velocity_scale)) ||
        throw(ArgumentError("neural slip scales must be finite and positive"))
    return FVNeuralSlip(promote(map(float, theta)...), float(stress_scale), float(velocity_scale))
end
FVNeuralSlip(theta::AbstractVector; kwargs...) = FVNeuralSlip(Tuple(theta); kwargs...)

@inline function fv_slip_velocity(l::FVNeuralSlip{N}, tau) where {N}
    x = tau / l.stress_scale
    y = _law_softplus(l.theta[1]) * x
    H = (N - 1) ÷ 2
    @inbounds for k in 1:H
        y += _law_softplus(l.theta[1+k]) * tanh(_law_softplus(l.theta[1+H+k]) * x)
    end
    return l.velocity_scale * y
end
fv_slip_parameters(l::FVNeuralSlip) = collect(l.theta)
function fv_slip_law(l::FVNeuralSlip{N}, theta) where {N}
    length(theta) == N || throw(DimensionMismatch("neural slip requires $N parameters"))
    return FVNeuralSlip(ntuple(k -> theta[k], Val(N));
                        stress_scale=l.stress_scale, velocity_scale=l.velocity_scale)
end
@inline _fv_slip_law_eltype(::Type{<:FVNeuralSlip{N,T,S,V}}) where {N,T,S,V} =
    promote_type(T, S, V)
@inline _fv_slip_primal_law(l::FVNeuralSlip) =
    FVNeuralSlip(map(_fv_ib_primal, l.theta), _fv_ib_primal(l.stress_scale),
                 _fv_ib_primal(l.velocity_scale))

# Read-only primal view, constructed inside the kernel after array adaptation.
# The element type follows recursive value stripping, so a local slip dual
# never meets an outer parameter/state dual while computing dg/ds.
@inline _fv_slip_primal_type(::Type{T}) where {T} = T
@inline _fv_slip_primal_type(::Type{ForwardDiff.Dual{Tag,T,N}}) where {Tag,T,N} =
    _fv_slip_primal_type(T)
struct _FVSlipPrimalArray{T,N,A} <: AbstractArray{T,N}
    values::A
end
@inline _FVSlipPrimalArray(a::AbstractArray{T,N}) where {T,N} =
    _FVSlipPrimalArray{_fv_slip_primal_type(T),N,typeof(a)}(a)
Base.size(a::_FVSlipPrimalArray) = size(a.values)
Base.IndexStyle(::Type{<:_FVSlipPrimalArray{T,N,A}}) where {T,N,A} = Base.IndexStyle(A)
@inline Base.getindex(a::_FVSlipPrimalArray, I::Vararg{Int,N}) where {N} =
    _fv_ib_primal(@inbounds a.values[I...])
@inline _fv_slip_primal_field(a::AbstractArray) = _FVSlipPrimalArray(a)
@inline _fv_slip_primal_field(a) = a
@inline _fv_slip_primal_viscosity(v::FVLawViscosity) =
    FVLawViscosity(v.law, _FVSlipPrimalArray(v.theta),
                   map(_fv_slip_primal_field, v.fields), _fv_ib_primal(v.eps))

# GNF laws store fitted scalars directly rather than in a parameter array.
# Their thermal metadata is unused by the isothermal viscosity hook.
@generated function _fv_slip_primal_gnf(l::L) where {L<:GeneralizedNewtonian}
    args = [fieldname(L, k) === :thermal ? :(getfield(l, $k)) :
            :(_fv_ib_primal(getfield(l, $k))) for k in 1:fieldcount(L)]
    return :($(Base.typename(L).wrapper)($(args...)))
end
# Avoid the public constructor's host-side checks inside a device kernel.
struct _FVSlipPrimalGNF{L,T}
    law::L
    eps::T
end
@inline _fv_slip_primal_viscosity(v::FVGNFViscosity) =
    _FVSlipPrimalGNF(_fv_slip_primal_gnf(v.law), _fv_ib_primal(v.eps))
@inline function _fv_wall_nu(v::_FVSlipPrimalGNF, nuP, ux, uy, vx, vy, i, j)
    sxy = (uy + vx) / 2
    I1 = ux * ux + vy * vy + 2 * sxy * sxy
    return gnf_viscosity(v.law, I1 + v.eps * v.eps / 2)
end
@inline _fv_slip_primal_viscosity(v::_FVThermalGNFViscosity) =
    _FVThermalGNFViscosity(_fv_slip_primal_viscosity(v.base),
                          _fv_slip_primal_field(v.temperature))
