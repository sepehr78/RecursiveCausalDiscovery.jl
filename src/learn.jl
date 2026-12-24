"""
    learn_skeleton(test::CITest, algorithm = RSLD();
                   knowledge = BackgroundKnowledge(), boundaries = nothing)

Learn which variables are adjacent in the causal graph, and return a [`Skeleton`](@ref).

# Arguments
- `test`: the CI test with the data, for example [`FisherZ(data)`](@ref FisherZ).
- `algorithm`: [`RSLD()`](@ref RSLD), [`RSLW(clique_number)`](@ref RSLW), [`MARVEL()`](@ref
  MARVEL), [`LMARVEL()`](@ref LMARVEL) or [`ROLHC()`](@ref ROLHC).
- `knowledge`: what you already know about the causal graph, see
  [`BackgroundKnowledge`](@ref).
- `boundaries`: the Markov boundary of every variable, as in the result of
  [`markov_boundaries`](@ref). By default they come from `test`. If you pass them, they are
  updated with single CI tests after each removal, as in the paper. `ROLHC` does not take
  them.

See also [`learn_cpdag`](@ref) and [`learn_pag`](@ref).
"""
function learn_skeleton(test::CITest, algorithm::Algorithm = RSLD();
        knowledge = BackgroundKnowledge(), boundaries = nothing)
    constraints = Constraints(knowledge, names(test))
    check_knowledge(algorithm, constraints)
    findings = find_edges(algorithm, test, constraints; boundaries)
    return Skeleton(correct_edges!(findings.skeleton, constraints), collect(names(test)))
end

"""
    learn_cpdag(test::CITest, algorithm = RSLD(); use_score = true,
                knowledge = BackgroundKnowledge(), boundaries = nothing)

Learn the causal graph as far as the data can determine it without latent variables, and
return a [`CPDAG`](@ref).

The skeleton is that of [`learn_skeleton`](@ref), which explains the other arguments. The
directions need some additional CI tests, all given at most one variable. If `use_score` is
true and the test has a score, which [`FisherZ`](@ref), [`ChiSquare`](@ref) and
[`GTest`](@ref) have, edges are then reversed if that improves the score by more than noise
can explain.

# Examples
```jldoctest
julia> using RecursiveCausalDiscovery, Random

julia> rng = Xoshiro(0);

julia> age, calories = randn(rng, 1000), randn(rng, 1000);

julia> exercise = randn(rng, 1000) - age;

julia> weight = randn(rng, 1000) + calories - exercise;

julia> learn_cpdag(FisherZ((; age, exercise, calories, weight)))
CPDAG with 4 variables and 3 edges:
  age --- exercise
  exercise --> weight
  calories --> weight
```
"""
function learn_cpdag(
        test::CITest, algorithm::Algorithm = RSLD(); use_score = true,
        knowledge = BackgroundKnowledge(), boundaries = nothing)
    constraints = Constraints(knowledge, names(test))
    findings = find_edges(algorithm, test, constraints; boundaries)
    correct_edges!(findings.skeleton, constraints)
    find_set(x, y) = separating_set(findings, x, y)
    cpdag = orient_skeleton(findings.skeleton, find_set, test, constraints; use_score)
    return CPDAG{eltype(names(test))}(cpdag, collect(names(test)))
end

function learn_cpdag(::CITest, ::LMARVEL; kwargs...)
    throw(ArgumentError("A CPDAG cannot represent latent variables. \
        Use learn_pag, or another algorithm than LMARVEL."))
end

"""
    learn_pag(test::CITest, algorithm = LMARVEL();
              knowledge = BackgroundKnowledge(), boundaries = nothing)

Learn the causal graph as far as the data can determine it if there may be latent variables,
and return a [`PAG`](@ref).

This only works with [`LMARVEL`](@ref). It does the same CI tests as
[`learn_skeleton`](@ref), which explains the other arguments. `knowledge` can only have a
`time_order`.
"""
function learn_pag(test::CITest, algorithm::LMARVEL = LMARVEL();
        knowledge = BackgroundKnowledge(), boundaries = nothing)
    constraints = Constraints(knowledge, names(test))
    check_knowledge(algorithm, constraints)
    findings = find_edges(algorithm, test, constraints; boundaries)
    find_set(x, y) = separating_set(findings, x, y)
    return orient_with_latents(
        findings.skeleton, find_set, constraints, collect(names(test)))
end

function learn_pag(::CITest, algorithm::Algorithm; kwargs...)
    throw(ArgumentError("$(nameof(typeof(algorithm))) assumes that there are no latent \
        variables. Use learn_pag with LMARVEL()."))
end

check_knowledge(::Algorithm, constraints) = nothing

function check_knowledge(::LMARVEL, constraints)
    isempty(constraints.required) && isempty(constraints.forbidden) && return nothing
    throw(ArgumentError("With latent variables, only time_order can be used, \
        and no required or forbidden edges."))
end
