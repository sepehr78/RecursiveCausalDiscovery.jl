# Edge directions: from a skeleton to a CPDAG.
#
# CI tests only determine a causal graph up to its Markov equivalence class: all graphs with
# the same independencies. These have the same skeleton and the same v-structures x → z ← y,
# where x and y are not adjacent.
#
# Background knowledge excludes some graphs of the class, so more edges can be directed. The
# graph that represents the remaining ones is called an MPDAG (maximally oriented partially
# directed acyclic graph). It looks like a CPDAG.
#
# All graphs here are `SimpleDiGraph`s, in which an undirected edge is two edges, one in
# each direction.

"""
    CPDAG(dag::AbstractGraph)

Return the true CPDAG of a causal graph, for example to compare it with a learned one.
"""
function CPDAG(dag::AbstractGraph)
    is_directed(dag) && !is_cyclic(dag) ||
        throw(ArgumentError("The graph must be directed and acyclic."))
    names = collect(vertices(dag))
    return CPDAG(dag_to_cpdag(dag, Constraints(BackgroundKnowledge(), names)), names)
end

"""
    dag_to_cpdag(dag, constraints)

Return the CPDAG of a DAG, or the MPDAG if there is background knowledge, which has to agree
with `dag`.
"""
function dag_to_cpdag(dag, constraints)
    skeleton = SimpleGraph(dag)
    v_structures = [(x, z, y)
                    for (x, z, y) in unshielded_triples(skeleton)
                    if has_edge(dag, x, z) && has_edge(dag, y, z)]
    return orient(skeleton, v_structures, constraints)
end

"""
    orient_skeleton(skeleton, separating_set, test, constraints; use_score = true)

Turn a skeleton into a CPDAG.

With a perfect CI test, this is the CPDAG of the causal graph. On real data the tests make
mistakes, and there may be no causal graph that agrees with all of them. The result is then
still the CPDAG of some graph with the given skeleton. When two v-structures contradict each
other, the one that contradicts the fewest others is kept. When no graph without cycles has
the remaining v-structures and no others, we change some edge directions or accept some
other v-structures.

`separating_set(x, y)` returns a set that separates two variables that are not adjacent. We
only use `test` for such variables, given nothing or one of their common neighbors.
"""
function orient_skeleton(skeleton, separating_set, test, constraints; use_score = true)
    # Conditioning on z makes x and y dependent if z is their common child, and is needed to
    # separate them otherwise. If the effects of x and y on z are weak, a test given z and
    # many other variables can miss the dependence, and z ends up in the separating set. So
    # we also accept z if x and y are independent without conditioning, and dependent given
    # z alone.
    v_structures = filter(unshielded_triples(skeleton)) do (x, z, y)
        is_collider = z ∉ separating_set(x, y) ||
                      (isindependent(test, x, y, Int[]) && !isindependent(test, x, y, [z]))
        return is_collider && !forbids(constraints, x, z) && !forbids(constraints, y, z)
    end

    # the v-structures that contradict the fewest others go first
    votes = Dict{Tuple{Int, Int}, Int}()
    for (x, z, y) in v_structures, edge in ((x, z), (y, z))

        votes[edge] = get(votes, edge, 0) + 1
    end
    sort!(v_structures; by = ((x, z, y),) -> get(votes, (z, x), 0) + get(votes, (z, y), 0))

    dag = find_dag(orient(skeleton, v_structures, constraints), constraints)
    if use_score
        dag = improve_directions(test, dag, known_order(constraints, dag))
    end
    return dag_to_cpdag(dag, constraints)
end

"""
    unshielded_triples(skeleton)

Return all `(x, z, y)` where `z` is adjacent to `x` and `y`, which are not adjacent to each
other.
"""
function unshielded_triples(skeleton)
    return [(x, z, y) for z in vertices(skeleton)
            for (x, y) in combinations(neighbors(skeleton, z), 2)
            if !has_edge(skeleton, x, y)]
end

isadjacent(graph, a, b) = has_edge(graph, a, b) || has_edge(graph, b, a)
isundirected(graph, a, b) = has_edge(graph, a, b) && has_edge(graph, b, a)
isparent(graph, a, b) = has_edge(graph, a, b) && !has_edge(graph, b, a)

"""
    orient(skeleton, v_structures, constraints)

Orient the v-structures and what we know, and then all edges whose direction follows from
them.

These are the rules of Meek (1995), "Causal inference and causal explanation with background
knowledge". They find all such edges (Theorem 4). The fourth rule is only needed with
background knowledge.
"""
function orient(skeleton, v_structures, constraints)
    graph = SimpleDiGraph(skeleton)
    for (x, z, y) in v_structures
        # otherwise it contradicts an earlier v-structure
        if has_edge(graph, x, z) && has_edge(graph, y, z)
            rem_edge!(graph, z, x)
            rem_edge!(graph, z, y)
        end
    end
    known = [edge for edge in edges(graph) if forbids(constraints, src(edge), dst(edge))]
    foreach(edge -> rem_edge!(graph, edge), known)
    uses_knowledge = !isempty(known)

    changed = true
    while changed
        changed = false
        for edge in collect(edges(graph))
            a, b = src(edge), dst(edge)
            if isundirected(graph, a, b) && must_be_directed(graph, a, b, uses_knowledge)
                rem_edge!(graph, b, a)
                changed = true
            end
        end
    end
    return graph
end

"""
    must_be_directed(graph, a, b, uses_knowledge)

Return whether the undirected edge between `a` and `b` must be `a → b`, because `b → a` is
impossible.
"""
function must_be_directed(graph, a, b, uses_knowledge)
    # rule 1: c → a ← b would be a new v-structure
    any(c -> isparent(graph, c, a) && !isadjacent(graph, c, b), inneighbors(graph, a)) &&
        return true
    # rule 2: a → c → b → a would be a cycle
    any(c -> isparent(graph, c, b) && isparent(graph, a, c), inneighbors(graph, b)) &&
        return true
    # rule 3: with b → a, both c → a and d → a are needed to avoid a cycle, which is a new
    # v-structure
    into_b = [c
              for c in inneighbors(graph, b)
              if isparent(graph, c, b) && has_edge(graph, a, c)]
    any(((c, d),) -> !isadjacent(graph, c, d), combinations(into_b, 2)) && return true
    # rule 4: with b → a and c → d → b, c → a is needed to avoid a cycle, which is a new
    # v-structure
    return uses_knowledge && any(into_b) do d
        any(
            c -> isparent(graph, c, d) && has_edge(graph, a, c) && !isadjacent(graph, c, b),
            inneighbors(graph, d))
    end
end

"""
    find_dag(graph, constraints)

Direct the undirected edges without new v-structures or cycles (Dor and Tarsi, 1992).

We repeatedly take a variable that can come last in the causal order, direct its edges
towards it, and leave it out. If no variable can come last, there is no such DAG. We then
take the one that needs the fewest changes, among those that background knowledge allows to
come last.
"""
function find_dag(graph, constraints)
    dag = SimpleDiGraph(nv(graph))
    rest = copy(graph)
    # how many edges would be reversed and v-structures added if a variable came last
    changes = PriorityQueue{Int, Tuple{Int, Int}}()
    enqueue!(v) = changes[v] = (count_changes(rest, v), v)

    # Variables without a tier can always come last, and those of a tier as soon as the
    # later tiers are empty.
    foreach(v -> constraints.tier_of[v] == 0 && enqueue!(v), vertices(graph))
    tiers = copy(constraints.tiers)
    num_left_in_tier = 0
    postponed = Int[]
    for _ in vertices(graph)
        while num_left_in_tier == 0 && !isempty(tiers)
            tier = pop!(tiers)
            foreach(enqueue!, tier)
            num_left_in_tier = length(tier)
        end
        last = 0
        while true
            isempty(changes) &&
                throw(ArgumentError(
                    "The background knowledge directs edges in a cycle or back in time."))
            last = first(popfirst!(changes))
            # if a neighbor cannot be a cause, this variable has to wait until that is
            # removed
            any(u -> forbids(constraints, u, last), all_neighbors(rest, last)) || break
            push!(postponed, last)
        end
        num_left_in_tier -= constraints.tier_of[last] != 0
        neighbors_of_last = collect(all_neighbors(rest, last))
        for u in neighbors_of_last
            add_edge!(dag, u, last)
            rem_edge!(rest, u, last)
            rem_edge!(rest, last, u)
        end
        foreach(u -> haskey(changes, u) && enqueue!(u), neighbors_of_last)
        foreach(enqueue!, postponed)
        empty!(postponed)
    end
    return dag
end

function count_changes(rest, v)
    num_reversed = count(u -> !has_edge(rest, u, v), outneighbors(rest, v))
    # if v has edges from u and w only, then they are a v-structure already
    num_v_structures = count(combinations(all_neighbors(rest, v), 2)) do (u, w)
        (has_edge(rest, v, u) || has_edge(rest, v, w)) && !isadjacent(rest, u, w)
    end
    return num_reversed + num_v_structures
end
