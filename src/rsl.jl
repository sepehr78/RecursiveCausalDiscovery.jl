"""
    RSLD()

Recursive structure learning for graphs without diamonds (RSL-D, Algorithm 9 of the paper).
If you do not know which algorithm to use, start with this one.

It assumes that there are no latent variables and that the graph has no diamonds. A diamond
consists of two non-adjacent parents of the same variable, and a third parent that is
adjacent to both. If the graph does have diamonds, RSL-D still finds all edges, but possibly
also some extra ones, and then also wrong directions.
"""
struct RSLD <: RecursiveAlgorithm end

# Theorem 39: every two variables in the Markov boundary are dependent given `x` and the
# rest of it.
isremovable(::RSLD, r::Recursion, x) = !any_independent(r.test, r.boundaries[x], [x])

# Proposition 40: `y` is a co-parent of a removable variable if leaving out some `z` from
# the Markov boundary makes them independent. Then `z` is their only common child.
find_neighbors!(::RSLD, r::Recursion, x) = remove_coparents!(r, x, 1)

function affected_by_removal(::RSLD, r::Recursion, x, neighbors)
    # A removable variable with a co-parent has a child that is also a child of all its
    # parents (Theorem 18). The parents then stay in each other's Markov boundary, so there
    # is nothing to update.
    return length(r.boundaries[x]) > length(neighbors) ? Int[] : neighbors
end

function remove_coparents!(r::Recursion, x, num_left_out)
    boundary = r.boundaries[x]
    r.separating_sets[x] = find_coparents(r.test, x, boundary, num_left_out)
    return filter(y -> !haskey(r.separating_sets[x], y), boundary)
end

"""
    RSLW(clique_number)

Recursive structure learning for graphs with a bounded clique number (RSL-ω, Algorithm 7 of
the paper).

It assumes that there are no latent variables, and that at most `clique_number` variables
are all adjacent to each other. If the number is too small, the result can be wrong. If it
is larger than needed, more CI tests are done.
"""
struct RSLW <: RecursiveAlgorithm
    clique_number::Int

    function RSLW(clique_number)
        clique_number >= 1 ||
            throw(ArgumentError("clique_number must be at least 1, got $clique_number."))
        return new(clique_number)
    end
end

# Theorem 36, for every set S of at most `clique_number - 2` variables. Its condition 1 is
# about pairs in the Markov boundary, and condition 2 about `x` and one of them. In both
# cases the two variables must be dependent given all others that are not in S.
function isremovable(algorithm::RSLW, r::Recursion, x)
    boundary = r.boundaries[x]
    for size in 0:min(max(algorithm.clique_number - 2, 0), length(boundary)),
        s in combinations(boundary, size)

        any_independent(r.test, [setdiff(boundary, s); x], Int[]) && return false
    end
    return true
end

# Proposition 37: `y` is a co-parent if leaving out some set of `clique_number - 1`
# variables makes them independent. That set has their common children.
function find_neighbors!(algorithm::RSLW, r::Recursion, x)
    remove_coparents!(r, x, algorithm.clique_number - 1)
end
