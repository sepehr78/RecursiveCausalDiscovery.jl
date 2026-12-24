"""
    MARVEL()

Markov boundary-based recursive variable elimination (Algorithms 4 and 5 of the paper).

It assumes that there are no latent variables. It works for any causal graph, but the number
of CI tests grows exponentially with the size of the Markov boundaries.
"""
struct MARVEL <: RecursiveAlgorithm end

"""
What [`MARVEL`](@ref) remembers.
"""
struct MarvelMemory
    "The Markov boundary that each variable had when its neighbors were learned."
    first_boundaries::Vector{Vector{Int}}
    """
    For a variable `x` whose v-structures are known: the common children of `x` and each of
    its co-parents.
    """
    common_children::Dict{Int, Dict{Int, Vector{Int}}}
    """
    Triples `(x, y, z)` that passed a condition once and never need to be tested again
    (SkipCheck_cond1 and SkipCheck_cond2 in the paper).
    """
    passed_condition_1::Set{NTuple{3, Int}}
    passed_condition_2::Set{NTuple{3, Int}}
end

function initial_memory(::MARVEL, n)
    return MarvelMemory([Int[] for _ in 1:n], Dict(), Set(), Set())
end

function find_neighbors!(algorithm::MARVEL, r::Recursion, x)
    if !r.knows_neighbors[x]
        r.memory.first_boundaries[x] = copy(r.boundaries[x])
    end
    return @invoke find_neighbors!(algorithm::RecursiveAlgorithm, r::Recursion, x)
end

# Theorem 18
function isremovable(algorithm::MARVEL, r::Recursion, x)
    neighbors_of_x = find_neighbors!(algorithm, r, x)
    passes_condition_1(r, x, neighbors_of_x) || return false
    coparents = setdiff(r.boundaries[x], neighbors_of_x)
    common_children = get!(r.memory.common_children, x) do
        find_common_children!(r, x, neighbors_of_x, coparents)
    end
    return passes_condition_2(r, x, neighbors_of_x, coparents, common_children)
end

"""
Check Lemma 29: no two neighbors of `x` can be separated by a set that contains `x`.
"""
function passes_condition_1(r::Recursion, x, neighbors_of_x)
    passed = r.memory.passed_condition_1
    return all(combinations(neighbors_of_x, 2)) do (y, z)
        (x, y, z) in passed && return true
        separating_set = find_separating_set(
            r.test, y, z, without(r.boundaries[x], y, z), [x])
        separating_set === nothing && push!(passed, (x, y, z))
        return separating_set === nothing
    end
end

"""
Find the common children of `x` and each of its co-parents with Lemma 28: a neighbor `z` is
a common child of `x` and `y` if it is not in their separating set and it is a neighbor of
`y`.
"""
function find_common_children!(r::Recursion, x, neighbors_of_x, coparents)
    boundary = r.boundaries[x]
    function are_neighbors(y, z)
        has_edge(r.skeleton, y, z) && return true
        candidates = [without(boundary, y, z); x]
        return find_separating_set(r.test, y, z, candidates) === nothing &&
               add_edge!(r.skeleton, y, z)
    end

    common_children = Dict{Int, Vector{Int}}()
    for y in coparents
        separating_set = find_small_separating_set(r, x, y)
        common_children[y] = [z
                              for z in neighbors_of_x
                              if !(z in separating_set) && are_neighbors(y, z)]
    end
    return common_children
end

# Lemma 28 only holds for a separating set inside the current Markov boundary, and works
# better with a small one. The known set is from when the neighbors of `x` were learned, and
# some of its variables may have left the Markov boundary since.
function find_small_separating_set(r::Recursion, x, y)
    boundary, known = r.boundaries[x], r.separating_sets[x][y]
    is_smallest = always_finds_smallest(r.test)
    is_smallest && issubset(known, boundary) && return known

    separating_set = find_separating_set(
        r.test, x, y, without(boundary, y); smallest = true)
    if separating_set === nothing && !is_smallest
        first_boundary = r.memory.first_boundaries[x]
        separating_set = find_separating_set(
            r.test, x, y, without(first_boundary, y); smallest = true)
    end
    return something(separating_set, known)
end

"""
Check Lemma 30: no co-parent `y` and neighbor `z` can be separated by a set that contains
`x` and a third variable that is a common child of `x` and `y`.
"""
function passes_condition_2(r::Recursion, x, neighbors_of_x, coparents, common_children)
    passed = r.memory.passed_condition_2
    for y in coparents, z in neighbors_of_x

        (x, y, z) in passed && continue
        candidates = without(r.boundaries[x], y, z)
        for child in intersect(candidates, common_children[y])
            # leaving out the children that were already tried avoids testing the same set
            # twice
            candidates = without(candidates, child)
            find_separating_set(r.test, y, z, candidates, [x, child]) === nothing ||
                return false
        end
        push!(passed, (x, y, z))
    end
    return true
end
