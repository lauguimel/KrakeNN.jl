"""
    LBMSolution{R} <: AbstractSolution

Thin, behaviour-preserving wrapper around the `NamedTuple` that `run_simulation`
returns (`ρ`, `ux`, `uy`, `setup`, …). Gives the result a nominal type in the
[`AbstractSolution`](@ref) hierarchy so the platform can dispatch `sample`/`observe`
on it without coupling to the internal representation. It stores the result
verbatim — see the parity test in `test/platform/contract_parity_test.jl`.
"""
struct LBMSolution{R} <: AbstractSolution
    result::R
end

"""
    LBM <: AbstractMethod

The lattice-Boltzmann method as a contract-level [`AbstractMethod`](@ref).
A marker type whose `solve` forwards to the existing `run_simulation`; it declares its
[`capabilities`](@ref) for introspection.
"""
struct LBM <: AbstractMethod end

capabilities(::LBM) = Set((ForwardSolve, GPUExecution, SteadyAdjoint, SteadyResidual))

"""
    solve(problem, method::AbstractMethod; kwargs...) -> AbstractSolution

Run `problem` with `method` and return an [`AbstractSolution`](@ref). The caller names
the method explicitly (no automatic selection). `LBM` forwards verbatim to
`run_simulation` and parameters pass through as `kwargs`.

`solve` is KrakeNN's own generic function, independent of `CommonSolve.solve`.
"""
solve(problem, ::LBM; kwargs...) = LBMSolution(run_simulation(problem; kwargs...))
