# Better edge directions with a score.
#
# `orient_skeleton` finds the edge directions from a few CI tests for each edge, so one
# wrong answer can cause several wrong directions. A score instead measures how well the
# whole graph fits the data. Here we reverse edges if that improves the score by more than
# noise can explain. The edges themselves stay the same.

"""
The score is twice the log-likelihood, minus the number of parameters. A parameter without
any effect increases twice the log-likelihood by 1 on average, and by up to about this much
more if there are few samples for it.
"""
const MAX_BIAS = 0.1

"""
What a change of the graph adds to twice the log-likelihood, or `NaN` if there are not
enough data to tell, and to the number of parameters.
"""
struct Gain
    log_likelihood::Float64
    num_parameters::Float64
end

Base.zero(::Type{Gain}) = Gain(0.0, 0.0)
function Base.:+(a::Gain, b::Gain)
    Gain(a.log_likelihood + b.log_likelihood, a.num_parameters + b.num_parameters)
end
function Base.:-(a::Gain, b::Gain)
    Gain(a.log_likelihood - b.log_likelihood, a.num_parameters - b.num_parameters)
end
Base.isnan(gain::Gain) = isnan(gain.log_likelihood)

"The improvement of the score, which is never chosen if we cannot tell."
improvement(gain::Gain) = isnan(gain) ? -Inf : gain.log_likelihood - gain.num_parameters

"""
    parent_gains(test, x, parents, candidates)

Return the [`Gain`](@ref) of each candidate as another parent of `x`, which already has
these `parents`.

For several parents, the sum of the gains must not depend on the order in which they are
added, or else the search may never end.
"""
function parent_gains end

"""
The score treats each variable as if it had independent noise with this variance on top.
This keeps the score finite when variables are linearly dependent.
"""
const NOISE_VARIANCE = 1e-8

"""
With fewer samples for each parent of a variable, the score of [`FisherZ`](@ref) is not
reliable.
"""
const MIN_SAMPLES_PER_PARENT = 5

function parent_gains(test::FisherZ, x, parents, candidates)
    (; correlations, num_samples) = test
    k = length(parents)
    if MIN_SAMPLES_PER_PARENT * (k + 1) > num_samples
        return fill(Gain(NaN, NaN), length(candidates))
    end

    between_parents = Symmetric(correlations[parents, parents] + NOISE_VARIANCE * I)
    explained = cholesky!(between_parents).L \ correlations[parents, [x; candidates]]
    residual_x = view(explained, :, 1)
    variance_x = 1 + NOISE_VARIANCE - sum(abs2, residual_x)
    # With few samples, a parent without any effect increases twice the log-likelihood by
    # more than 1 on average. So we count it as more than one parameter.
    num_parameters = num_samples / (num_samples - k - 2)
    return map(enumerate(candidates)) do (i, y)
        residual_y = view(explained, :, i + 1)
        variance_y = 1 + NOISE_VARIANCE - sum(abs2, residual_y)
        covariance = correlations[x, y] - dot(residual_x, residual_y)
        explained_share = covariance^2 / (variance_x * variance_y)
        return Gain(-num_samples * log1p(-explained_share), num_parameters)
    end
end

"""
The score of categorical data only uses contingency tables with at least this many samples
per cell on average.
"""
const MIN_SAMPLES_PER_CELL = 5

# Each combination of values of the parents has its own parameters, also if it does not
# occur in the data.
function parent_gains(test::ContingencyTest, x, parents, candidates)
    (; data) = test.tests
    (; num_values) = data
    # these numbers can be too large for integers
    num_strata = prod(Float64, num_values[parents]; init = 1.0)
    function has_enough_samples(y)
        num_cells = num_strata * num_values[x] * num_values[y]
        return MIN_SAMPLES_PER_CELL * num_cells <= length(data.weights)
    end
    strata = any(has_enough_samples, candidates) ? Strata(data, parents) : nothing
    return map(candidates) do y
        num_parameters = num_strata * (num_values[x] - 1) * (num_values[y] - 1)
        has_enough_samples(y) || return Gain(NaN, num_parameters)
        return Gain(score(LikelihoodRatio(), data, x, y, strata).statistic, num_parameters)
    end
end

"""
    improve_directions(test, dag, order)

Reverse edges of a DAG to improve its score, and return the new DAG. Tests without a score
return `dag`.

We take one variable at a time, and search for the best way to divide its neighbors into
parents and children. All its edges can change at once. This finds better directions than
reversing one edge at a time, which gets stuck when several edges have to be reversed
together. After a change, we look at the variables around it again.

If `order` has an edge `a → b`, then `b` cannot be a cause of `a`. It can also have vertices
that are not in the DAG.
"""
improve_directions(::CITest, dag, order) = dag

function improve_directions(test::Union{FisherZ, ContingencyTest}, dag, order)
    search = DirectionSearch(test, copy(dag), order)
    to_do = collect(vertices(dag))
    is_waiting = trues(nv(dag))
    while !isempty(to_do)
        x = popfirst!(to_do)
        is_waiting[x] = false
        parents = find_better_parents(search, x)
        parents === nothing && continue
        changed = symdiff(parents, inneighbors(search.dag, x))
        for u in changed
            reverse_edge!(search.dag, u, x)
        end
        for v in [x; sort!(changed)], u in [v; neighbors_in(search.dag, v)]

            is_waiting[u] || push!(to_do, u)
            is_waiting[u] = true
        end
    end
    return search.dag
end

struct DirectionSearch{T <: CITest}
    test::T
    dag::SimpleDiGraph{Int}
    "See [`improve_directions`](@ref)."
    order::SimpleDiGraph{Int}
end

neighbors_in(dag, x) = sort!([inneighbors(dag, x); outneighbors(dag, x)])

function reverse_edge!(dag, a, b)
    from, to = has_edge(dag, a, b) ? (a, b) : (b, a)
    rem_edge!(dag, from, to)
    add_edge!(dag, to, from)
    return dag
end

"""
    find_better_parents(search, x)

Return the best parents of `x` among its neighbors, or `nothing` if the current ones are
good enough.

We start with all neighbors as children, except for parents that have to stay. Then we turn
one after another into a parent. In each step, we take the neighbor that improves the score
most, among those that are not a descendant of a remaining child, which would cause a cycle.
The best parents are those after the best step. A single new parent often makes no
difference or looks worse than before, so we look for the best two at first.
"""
function find_better_parents(search::DirectionSearch, x)
    (; test, dag, order) = search
    neighbors_of_x = neighbors_in(dag, x)
    current = copy(inneighbors(dag, x))
    descendants = Dict(u => find_descendants(search, u, x) for u in neighbors_of_x)
    # what is lost if a neighbor is no longer a child
    losses = Dict(map(neighbors_of_x) do u
        other_parents = without(inneighbors(dag, u), x)
        return u => only(parent_gains(test, u, other_parents, [x]))
    end)
    # a parent cannot be a descendant of these
    later = outneighbors(order, x)
    is_later(u) = u in later || any(v -> u in find_descendants(search, v, x), later)
    possible = filter(!is_later, neighbors_of_x)

    function gains(parents, candidates)
        return parent_gains(test, x, parents, candidates) .- [losses[u] for u in candidates]
    end
    function find_candidates(parents)
        children = setdiff(neighbors_of_x, parents)
        return filter(intersect(possible, children)) do u
            !any(child -> u in descendants[child], children)
        end
    end
    function best_improvement_after(parents)
        return maximum(improvement, gains(parents, find_candidates(parents)); init = 0.0)
    end

    # these have to stay parents, or we do not know what is lost, and then their ancestors
    # have to stay parents, too
    earlier = inneighbors(order, x)
    staying = filter(current) do u
        u in earlier || !isdisjoint(descendants[u], earlier) || isnan(losses[u])
    end
    parents = filter(u -> u in staying || !isdisjoint(descendants[u], staying), current)
    num_staying = length(parents)
    # what is gained by all changes so far, compared with the current parents
    others = setdiff(current, parents)
    total = zero(Gain)
    for (i, u) in enumerate(others)
        total -= only(gains([parents; others[1:(i - 1)]], [u]))
    end
    isnan(total) && return nothing

    best_parents, largest_improvement = nothing, 0.0
    while true
        value = improvement_beyond_noise(search, total, x, symdiff(parents, current))
        if value > largest_improvement
            best_parents, largest_improvement = copy(parents), value
        end
        candidates = find_candidates(parents)
        isempty(candidates) && return best_parents
        new_gains = gains(parents, candidates)
        values = improvement.(new_gains)
        if length(parents) == num_staying && length(candidates) > 1
            values .+= [best_improvement_after([parents; u]) for u in candidates]
        end
        best = argmax(values)
        values[best] == -Inf && return best_parents
        total += new_gains[best]
        push!(parents, candidates[best])
    end
end

"""
    find_descendants(search, start, x)

Return the neighbors of `x` that are descendants of its neighbor `start` by paths without
`x`.

The edges of `order` count as edges here, and its other vertices as neighbors.
"""
function find_descendants((; dag, order)::DirectionSearch, start, x)
    others = without(outneighbors(dag, x), start)
    # a parent cannot be a descendant of a child, so there is often nothing to look for
    if !has_edge(dag, x, start) && !has_edge(order, x, start)
        union!(others, without([inneighbors(dag, x); inneighbors(order, x)], start))
    end
    isempty(others) && return others

    found = falses(nv(order))
    found[x] = true
    to_do = [start]
    while !isempty(to_do)
        v = pop!(to_do)
        for graph in (dag, order),
            child in (v in vertices(graph) ? outneighbors(graph, v) : ())

            found[child] || push!(to_do, child)
            found[child] = true
        end
    end
    return filter!(v -> found[v], others)
end

"""
    improvement_beyond_noise(search, gain, x, changed)

Return how much the score improves, beyond what noise can explain, if the edges between `x`
and `changed` are reversed.

Noise can make a graph with a wrong direction fit better than the true one, and more so if
the graph has more parameters. The search also takes the best of all ways to change so many
edges at one variable. That can be `x` or a changed neighbor, so we count the ways for the
one with the most edges. We subtract a bound on the noise (Laurent and Massart, 2000, Lemma
1). A wrong change exceeds it with a probability of about `exp(-t)` at most, which is `1 /
sqrt(num_samples)` for all of them together.

There is an exception: reversing an edge between two variables that both have other parents
can remove about as many parameters as it adds, and then the bound is too small. This
matters for categorical data if the edge is not in the true graph. A bound for the sum of
both numbers gave worse directions on average, so we do not use it.
"""
function improvement_beyond_noise((; test, dag)::DirectionSearch, gain, x, changed)
    num_neighbors = maximum(v -> degree(dag, v), [x; changed])
    num_ways = first(logabsbinomial(num_neighbors, length(changed)))
    t = log(count_samples(test)) / 2 + num_ways
    noise = 2t + 2 * sqrt(abs(gain.num_parameters) * t) +
            MAX_BIAS * max(gain.num_parameters, 0.0)
    return improvement(gain) - noise
end

count_samples(test::FisherZ) = test.num_samples
count_samples(test::ContingencyTest) = length(test.tests.data.weights)
