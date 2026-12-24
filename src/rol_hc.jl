"""
    ROLHC(; max_iters = typemax(Int), max_swaps = 5, initial_order = nothing)

Hill climbing over the order in which variables are removed (ROL-HC, Algorithms 3 and 10 of
the paper).

Removing the variables in some order, and connecting each one to its neighbors at that
point, gives a graph. It has the fewest edges if every variable is removable when it is
removed (Theorem 41). ROL-HC starts with some order, and swaps variables as long as that
lowers the number of edges.

It makes the same assumptions as [`RSLD`](@ref): no latent variables and no diamonds. It is
a heuristic without a guarantee. In our simulations it was as accurate as RSL-D or slightly
better with 50 or more samples per variable, and usually less accurate with fewer.

# Arguments
- `max_iters`: the largest number of swaps. By default, it only stops when no swap helps.
- `max_swaps`: the largest distance in the order between two variables that are swapped.
- `initial_order`: the order to start with, as a permutation of the column numbers. By
  default, it is the one of RSL-D.
"""
struct ROLHC <: Algorithm
    max_iters::Int
    max_swaps::Int
    initial_order::Union{Nothing, Vector{Int}}
end

function ROLHC(; max_iters = typemax(Int), max_swaps = 5, initial_order = nothing)
    return ROLHC(max_iters, max_swaps, initial_order)
end

function find_edges(algorithm::ROLHC, test::CITest, constraints; boundaries = nothing)
    if boundaries !== nothing
        throw(ArgumentError("ROLHC needs the Markov boundaries for many sets of variables, \
            so it does not take boundaries."))
    end
    order = @something(algorithm.initial_order, find_removal_order(RSLD(), test))
    if !(isperm(order) && length(order) == num_variables(test))
        throw(ArgumentError("initial_order must contain every column number exactly once."))
    end
    max_swaps = min(algorithm.max_swaps, length(order))
    order = improve_order(test, order, algorithm.max_iters, max_swaps)
    position = invperm(order)

    # Algorithm 3
    boundaries = boundaries_along(test, order)
    skeleton = SimpleGraph(length(order))
    separating_sets = map(eachindex(boundaries)) do x
        coparents = find_coparents(test, x, boundaries[x], 1)
        foreach(y -> haskey(coparents, y) || add_edge!(skeleton, x, y), boundaries[x])
        return coparents
    end
    return Findings(skeleton, position, boundaries, separating_sets)
end

function find_removal_order(algorithm::RecursiveAlgorithm, test)
    no_constraints = Constraints(BackgroundKnowledge(), names(test))
    return invperm(find_edges(algorithm, test, no_constraints).position)
end

"""
    boundaries_along(test, order)

Return the Markov boundary that each variable has when it is removed in this order.

We compute them from scratch. Updating them after each removal, as the other algorithms do,
is only valid if the removed variables are removable, and here the order is arbitrary.
"""
function boundaries_along(test::CITest, order)
    boundaries = similar(order, Vector{Int})
    for (i, x) in enumerate(order)
        boundaries[x] = markov_boundary(test, x, sort(order[(i + 1):end]))
    end
    return boundaries
end

"""
    improve_order(test, order, max_iters, max_swaps)

Swap variables as long as that lowers the number of edges (Algorithm 10), and return the new
order.
"""
function improve_order(test::CITest, order, max_iters, max_swaps)
    # the search looks at the same situations many times
    known_costs = Dict{Tuple{Int, Vector{Int}}, Int}()
    # the number of neighbors that a variable has when it is removed
    function cost(order, i)
        x, others = order[i], sort(order[(i + 1):end])
        return get!(known_costs, (x, others)) do
            boundary = markov_boundary(test, x, others)
            length(boundary) - length(find_coparents(test, x, boundary, 1))
        end
    end

    order = copy(order)
    costs = [cost(order, i) for i in eachindex(order)]
    function make_better_swap!(start)
        for a in start:length(order), b in (a + 1):min(a + max_swaps, length(order))
            # this only changes the costs from a to b
            order[a], order[b] = order[b], order[a]
            new_costs = [cost(order, i) for i in a:b]
            if sum(new_costs) < sum(view(costs, a:b))
                costs[a:b] = new_costs
                return a
            end
            order[a], order[b] = order[b], order[a]
        end
        return nothing
    end

    start = 1
    num_iters = 0
    while num_iters < max_iters
        a = make_better_swap!(start)
        a === nothing && break
        # swaps that end before `a` have not changed, and they were not better
        start = max(a - max_swaps, 1)
        num_iters += 1
    end
    return order
end
