# A reader's first gradient. A small periodic channel can run on a CPU.
# See first-gradient.md for the locked environment and expected output.
# Compare the adjoint with two separate flow solves at perturbed network weights.
using KrakeNN, Random, TOML

function solve_channel(law, weights, nx, ny)
    problem = fv_steady_problem(nx, ny; h=1/ny,
        bc=(W=:periodic, E=:periodic, S=:wall, N=:wall),
        source=(x, y) -> (1.0, 0.0, 0.0),
        viscosity=FVLawViscosity(law, weights; eps=1e-3))
    solver = fv_newton_solver(problem)
    state = zeros(fv_nunknowns(problem))
    result = fv_newton!(solver, state; atol=1e-13, rtol=0.0, maxit=30)
    result.converged || error("The channel did not reach a steady state")
    return (; problem, solver, state)
end

function first_gradient(; nx=4, ny=16, seed=3, step=1e-5)
    law = DenseNet(1, (8, 8); activation=:tanh, output=:exp, scale=(5.0,))
    weights = law_init(law; rng=MersenneTwister(seed))
    channel = solve_channel(law, weights, nx, ny)

    indices = [fv_index(channel.problem.grid, i, j, 1) for i in 1:nx for j in 1:ny]
    mean_velocity(state) = sum(state[i] for i in indices) / length(indices)
    observable = FVLinearFunctional(indices, fill(1 / length(indices), length(indices)))
    parameters = FVLawParameters(length(weights))
    workspace = fv_adjoint_workspace(channel.solver, parameters)
    result = fv_steady_gradient(channel.solver, channel.state, weights, observable;
                                params=parameters, ws=workspace)
    @assert length(result.grad) == length(weights) == 97 && all(isfinite, result.grad)

    # Compare the last weight with a centered difference at the same inputs.
    k = lastindex(weights)
    plus, minus = copy(weights), copy(weights)
    plus[k] += step
    minus[k] -= step
    speed_plus = mean_velocity(solve_channel(law, plus, nx, ny).state)
    speed_minus = mean_velocity(solve_channel(law, minus, nx, ny).state)
    difference = (speed_plus - speed_minus) / (2 * step)
    sensitivity = result.grad[k]
    @assert abs(difference) > 1e-8
    @assert isapprox(sensitivity, difference; atol=0.0, rtol=1e-6)

    speed = mean_velocity(channel.state)
    @assert isapprox(speed, 0.08398784132; atol=1e-8, rtol=0.0)
    relative_error = abs(sensitivity - difference) / abs(difference)

    println("Mean axial velocity: ", speed)
    println("Number of finite derivatives: ", length(result.grad))
    println("Derivative for the last weight: ", sensitivity)
    println("Centered difference for the last weight: ", difference)
    println("Relative difference: ", relative_error)
    println("First gradient check passed.")
end

if isempty(ARGS)
    first_gradient()
elseif length(ARGS) == 1
    input = TOML.parsefile(only(ARGS))
    first_gradient(nx=input["nx"], ny=input["ny"], seed=input["seed"],
                   step=input["weight_perturbation"])
else
    error("Usage: first-gradient.jl [channel-input.toml]")
end
