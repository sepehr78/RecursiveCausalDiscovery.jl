# The recursion shared by RSL-D, RSL-W, MARVEL and L-MARVEL, which is Algorithm 1 of the
# paper "Recursive Causal Discovery" (JMLR 2025): find a removable variable, learn its
# neighbors, remove it, and repeat on the remaining variables. All theorem, lemma and
# proposition numbers in the code refer to that paper.
#
# The algorithms differ in how they decide if a variable is removable, which is the method
# of `isremovable`. RSL-D and RSL-W also have a faster way to find neighbors.

"""
    Algorithm

A causal discovery algorithm: [`RSLD`](@ref), [`RSLW`](@ref), [`MARVEL`](@ref),
[`LMARVEL`](@ref) or [`ROLHC`](@ref).
"""
abstract type Algorithm end

"""
An algorithm that removes one removable variable at a time.

A subtype needs a method for `isremovable(algorithm, recursion, x)`. It can also add methods
for `find_neighbors!`, `affected_by_removal` and `initial_memory`.
"""
abstract type RecursiveAlgorithm <: Algorithm end

"""
What an algorithm has found: the skeleton, and why the other variables are not adjacent.
"""
struct Findings
    skeleton::SimpleGraph{Int}
    "When each variable was removed. The last one counts as removed, too."
    position::Vector{Int}
    "The Markov boundary that each variable had when it was removed."
    boundaries::Vector{Vector{Int}}
    """
    `separating_sets[x][y]` separates `x` from `y`, which was in the Markov boundary of `x`
    but is not a neighbor.
    """
    separating_sets::Vector{Dict{Int, Vector{Int}}}
end

"""
    separating_set(findings, x, y)

Return a set that separates two variables that are not neighbors. This needs no CI tests.

When a variable is removed, its Markov boundary separates it from all variables that are not
in there. For those that are in there but are not neighbors, a separating set was found
together with the neighbors.
"""
function separating_set(findings::Findings, x, y)
    if findings.position[x] > findings.position[y]
        x, y = y, x
    end
    return get(findings.separating_sets[x], y, findings.boundaries[x])
end

"Variables ordered by the size of their Markov boundary, and then by their number."
const BoundaryQueue = PriorityQueue{Int, Tuple{Int, Int}, Base.Order.ForwardOrdering}

"""
The state of a [`RecursiveAlgorithm`](@ref) while it runs. All vectors of variables are
sorted.
"""
struct Recursion{T <: CITest, U, M}
    test::T
    skeleton::SimpleGraph{Int}
    """
    The Markov boundary of each variable among the remaining ones, or the last one if the
    variable was removed.
    """
    boundaries::Vector{Vector{Int}}
    """
    `separating_sets[x][y]` separates `x` from `y`, which was in the Markov boundary of `x`
    but is not a neighbor.
    """
    separating_sets::Vector{Dict{Int, Vector{Int}}}
    "Whether the neighbors of a variable, and its separating sets, are known."
    knows_neighbors::BitVector
    isremaining::BitVector
    "The variables that can be removed now, those with a small Markov boundary first."
    by_size::BoundaryQueue
    """
    Those of them whose removability is not known. A variable that is not removable only
    comes back when its Markov boundary changes (SkipCheck_vec in the paper).
    """
    to_check::BoundaryQueue
    """
    How to update the Markov boundaries after a removal: [`TestAgain`](@ref) or
    [`SearchAgain`](@ref).
    """
    updater::U
    "What the algorithm wants to remember, see `initial_memory`."
    memory::M
end

function Recursion(algorithm::RecursiveAlgorithm, test::CITest, boundaries, updater)
    n = num_variables(test)
    empty_queue() = BoundaryQueue(Base.Order.Forward)
    return Recursion(
        test, SimpleGraph(n), boundaries,
        [Dict{Int, Vector{Int}}() for _ in 1:n], falses(n), trues(n),
        empty_queue(), empty_queue(), updater, initial_memory(algorithm, n)
    )
end

initial_memory(::RecursiveAlgorithm, n) = nothing

"""
    find_edges(algorithm, test, constraints; boundaries = nothing)

Run `algorithm` and return its [`Findings`](@ref).
"""
function find_edges(
        algorithm::RecursiveAlgorithm, test::CITest, constraints; boundaries = nothing)
    n = num_variables(test)
    if boundaries === nothing
        start = markov_boundaries(test)
        updater = updates_by_search(test) ? SearchAgain(deepcopy(start)) : TestAgain()
    else
        start = check_boundaries(boundaries, n)
        updater = TestAgain()
    end
    r = Recursion(algorithm, test, start, updater)
    position = zeros(Int, n)

    # One variable of the last tier is always removable: the one that comes last in the
    # causal order has no effects.
    tiers = has_complete_time_order(constraints) ? reverse(constraints.tiers) :
            [collect(1:n)]
    for i in 1:n
        while isempty(r.by_size)
            foreach(x -> enqueue!(r, x), popfirst!(tiers))
        end
        x = i < n ? find_removable!(algorithm, r) : only(keys(r.by_size))
        position[x] = i
        i < n && remove!(algorithm, r, x)
    end
    return Findings(r.skeleton, position, r.boundaries, r.separating_sets)
end

"""
    check_boundaries(boundaries, n)

Return a copy of the Markov boundaries that a user has passed, in the form that we need.
"""
function check_boundaries(boundaries, n)
    length(boundaries) == n ||
        throw(ArgumentError(
            "There must be a Markov boundary for each of the $n variables."))
    sorted = [sort!(unique(collect(Int, without(boundary, x))))
              for (x, boundary) in enumerate(boundaries)]
    if !all(x -> all(y -> y in 1:n && insorted(x, sorted[y]), sorted[x]), 1:n)
        throw(ArgumentError("The Markov boundaries must be symmetric: \
            if x is in the one of y, then y is in the one of x."))
    end
    return sorted
end

function enqueue!(r::Recursion, x)
    r.by_size[x] = r.to_check[x] = (length(r.boundaries[x]), x)
    return r
end

"""
    find_removable!(algorithm, recursion)

Return the first removable variable, trying small Markov boundaries first (Algorithm 2).

With a perfect CI test, and a graph that satisfies the assumptions of the algorithm, there
is always a removable variable. On real data the tests make mistakes, and sometimes no
variable passes. We then remove the variable with the smallest Markov boundary and carry on,
while RSL-W in the paper stops (Section 5.3.1).
"""
function find_removable!(algorithm, r::Recursion)
    while !isempty(r.to_check)
        x = first(popfirst!(r.to_check))
        isremovable(algorithm, r, x) && return x
    end
    return first(first(r.by_size))
end

"""
    remove!(algorithm, recursion, x)

Connect `x` to its neighbors, remove it, and update the Markov boundaries of the remaining
variables.
"""
function remove!(algorithm, r::Recursion, x)
    neighbors_of_x = find_neighbors!(algorithm, r, x)
    foreach(y -> add_edge!(r.skeleton, x, y), neighbors_of_x)
    affected = affected_by_removal(algorithm, r, x, neighbors_of_x)

    r.isremaining[x] = false
    delete!(r.by_size, x)
    foreach(y -> remove_sorted!(r.boundaries[y], x), r.boundaries[x])
    changed = update_boundaries!(r.updater, r, x, affected)
    for y in union(r.boundaries[x], changed)
        haskey(r.by_size, y) && enqueue!(r, y)
    end
    return r
end

"""
    find_neighbors!(algorithm, recursion, x)

Return the remaining neighbors of `x`, which are learned with Lemma 27 the first time.

A variable `y` is a neighbor if no subset of the rest of the Markov boundary separates it
from `x`. The lemma leaves out the full set, because `y` would otherwise not be in the
Markov boundary. We test it as well: with perfect CI tests that changes nothing, and on real
data it removes some false edges.

This works for any graph, also with latent variables. RSL-D and RSL-W have faster methods.
"""
function find_neighbors!(::RecursiveAlgorithm, r::Recursion, x)
    if !r.knows_neighbors[x]
        r.knows_neighbors[x] = true
        boundary = r.boundaries[x]
        for y in boundary
            has_edge(r.skeleton, x, y) && continue
            separating_set = find_separating_set(r.test, x, y, without(boundary, y))
            if separating_set === nothing
                add_edge!(r.skeleton, x, y)
            else
                r.separating_sets[x][y] = separating_set
            end
        end
    end
    return [y for y in neighbors(r.skeleton, x) if r.isremaining[y]]
end

"""
    affected_by_removal(algorithm, recursion, x, neighbors)

Return the variables that might leave each other's Markov boundary once `x` is removed.

In a DAG these are pairs of parents of `x`, so it is enough to look at its neighbors.
"""
affected_by_removal(::RecursiveAlgorithm, ::Recursion, x, neighbors) = neighbors

"""
Update the Markov boundaries with `isindependent` (Algorithm 11).
"""
struct TestAgain end

"""
Update the Markov boundaries by searching for them again with `markov_boundary`. This can
also correct earlier mistakes.
"""
struct SearchAgain
    """
    The Markov boundaries as far as we know. The algorithms use those in
    [`Recursion`](@ref), which never gain variables.
    """
    latest::Vector{Vector{Int}}
    "The candidates and the result of the latest search for a variable."
    searches::Dict{Int, NTuple{2, Vector{Int}}}
end

SearchAgain(boundaries) = SearchAgain(boundaries, Dict{Int, NTuple{2, Vector{Int}}}())

"""
    update_boundaries!(updater, recursion, removed, affected)

Update the Markov boundaries of the remaining variables, and return the variables that have
lost others from theirs.
"""
function update_boundaries!(::TestAgain, r::Recursion, removed, affected)
    changed = Int[]
    for (y, z) in combinations(affected, 2)
        insorted(z, r.boundaries[y]) || continue

        # given its Markov boundary, a variable is independent of all others, so test with
        # the smaller boundary
        smaller = argmin(v -> length(r.boundaries[v]), (z, y))
        if isindependent(r.test, y, z, without(r.boundaries[smaller], y, z))
            separate!(r.boundaries, y, z)
            push!(changed, y, z)
        end
    end
    return changed
end

# Whether two variables are dependent given all others can only change if both are in the
# Markov boundary of the removed variable. So we search again for these variables. Two
# variables stay in each other's Markov boundary if at least one of their searches finds the
# other, as in the first step.
#
# If the removed variable was not really removable, some variables can now depend on each
# other that did not before. The searches have to know them, to see which others became
# independent. But they are not neighbors, so they only enter the `latest` Markov
# boundaries.
function update_boundaries!(updater::SearchAgain, r::Recursion, removed, affected)
    (; latest, searches) = updater
    near = latest[removed]
    foreach(v -> remove_sorted!(latest[v], removed), near)
    length(near) < 2 && return Int[]

    found = Dict{Int, Vector{Int}}()
    function search(v)
        candidates = insorted(v, near) ? sort!(union(latest[v], without(near, v))) :
                     latest[v]
        if !haskey(searches, v) || first(searches[v]) != candidates
            searches[v] = copy(candidates), markov_boundary(r.test, v, candidates)
        end
        return last(searches[v])
    end
    finds(v, other) = other in get!(() -> search(v), found, v)
    # a search takes longer for a variable with a larger Markov boundary, and is often not
    # needed
    effort(v) = (!haskey(found, v), length(latest[v]))
    function are_dependent(y, z)
        first, second = effort(z) < effort(y) ? (z, y) : (y, z)
        return finds(first, second) || finds(second, first)
    end

    pairs = [(y, z) for y in near
             for z in union(latest[y], near) if y < z || !insorted(z, near)]
    dependent = [are_dependent(y, z) for (y, z) in pairs]

    changed = Int[]
    for ((y, z), isdependent) in zip(pairs, dependent)
        if isdependent
            insert_sorted!(latest[y], z)
            insert_sorted!(latest[z], y)
        else
            separate!(latest, y, z)
            if insorted(z, r.boundaries[y])
                separate!(r.boundaries, y, z)
                push!(changed, y, z)
            end
        end
    end
    return changed
end

"Return the vector `v` without the elements `x`."
without(v, x...) = filter(∉(x), v)

function separate!(boundaries, y, z)
    remove_sorted!(boundaries[y], z)
    remove_sorted!(boundaries[z], y)
    return boundaries
end

function remove_sorted!(v, x)
    return deleteat!(v, searchsorted(v, x))
end

function insert_sorted!(v, x)
    insorted(x, v) || insert!(v, searchsortedfirst(v, x), x)
    return v
end
