# Edge directions when there may be latent variables: from a skeleton to a PAG.
#
# CI tests only determine a MAG up to its Markov equivalence class: all MAGs with the same
# independencies. The PAG has an arrowhead or a tail where all MAGs of the class have one,
# and a circle where they differ.
#
# `edge_mark(graph, a, b)` is the mark at the end of `b`. We assume that there is no
# selection bias, so the other end of a tail is always an arrowhead.

const Marks = Dict{Tuple{Int, Int}, Symbol}

isarrow(graph, a, b) = edge_mark(graph, a, b) === :arrow
iscircle(graph, a, b) = edge_mark(graph, a, b) === :circle
"Return whether the edge is `a --> b`."
iscause(graph, a, b) = edge_mark(graph, b, a) === :tail
"Return whether the edge is `a <-> b`."
isbidirected(graph, a, b) = isarrow(graph, a, b) && isarrow(graph, b, a)

"""
    MAG(dag::AbstractGraph, observed)

Return the MAG of a causal graph in which only the variables in `observed` are observed.
Their numbers in `dag` become the names.
"""
function MAG(dag::AbstractGraph, observed)
    is_directed(dag) && !is_cyclic(dag) ||
        throw(ArgumentError("The graph must be directed and acyclic."))
    observed = collect(Int, observed)
    test = DSeparation(dag, observed)
    ancestors = find_ancestors(dag)
    skeleton, marks = SimpleGraph(length(observed)), Marks()
    for (i, j) in combinations(eachindex(observed), 2)
        # if any set of observed variables separates two variables, then their observed
        # ancestors do, too
        causes = union(ancestors[observed[i]], ancestors[observed[j]])
        given = [k for (k, v) in enumerate(observed) if v in causes && k != i && k != j]
        isindependent(test, i, j, given) && continue
        add_edge!(skeleton, i, j)
        marks[i, j] = observed[j] in ancestors[observed[i]] ? :tail : :arrow
        marks[j, i] = observed[i] in ancestors[observed[j]] ? :tail : :arrow
    end
    return MAG(skeleton, marks, observed)
end

"""
    PAG(mag::MAG)

Return the true PAG of a MAG, for example to compare it with a learned one.

# Examples
```jldoctest
julia> using RecursiveCausalDiscovery, Graphs

julia> dag = SimpleDiGraph([0 1 0 0 0; 0 0 0 0 0; 0 0 0 0 0; 0 0 1 0 0; 0 1 1 0 0]);

julia> PAG(MAG(dag, 1:4))  # variable 5 is latent, a cause of 2 and 3
PAG with 4 variables and 3 edges:
  1 o-> 2
  2 <-> 3
  4 o-> 3
```
"""
PAG(mag::MAG) = PAG(mag, Constraints(BackgroundKnowledge(), names(mag)))

function PAG(mag::MAG, constraints)
    # in a MAG, two variables that are not adjacent are separated by their ancestors
    ancestors = find_ancestors(mag)
    separating_set(x, y) = union(ancestors[x], ancestors[y])
    return apply_rules(mag.graph, separating_set, constraints, names(mag))
end

"""
    find_ancestors(graph)

Return the direct and indirect causes of every variable, including the variable itself.
"""
function find_ancestors(dag::AbstractGraph)
    ancestors = [BitSet(v) for v in vertices(dag)]
    for v in topological_sort(dag), u in inneighbors(dag, v)

        union!(ancestors[v], ancestors[u])
    end
    return ancestors
end

find_ancestors(mag::MAG) = find_ancestors(directed_part(mag))

"Return the graph of all `-->` edges."
function directed_part(graph::Union{MAG, PAG})
    result = SimpleDiGraph(nv(graph))
    for ((a, b), mark) in graph.marks
        mark === :tail && add_edge!(result, b, a)
    end
    return result
end

"""
    orient_with_latents(skeleton, separating_set, constraints, names)

Turn a skeleton into a PAG.

With a perfect CI test, this is the PAG of the causal graph. On real data the tests make
mistakes, and there may be no causal graph that agrees with all of them. The result is then
still a valid PAG with the given skeleton: we look for a MAG that is close to what the tests
say, and return its PAG.

`separating_set(x, y)` returns a set that separates two variables that are not adjacent.
"""
function orient_with_latents(skeleton, separating_set, constraints, names)
    learn_mag(constraints) = find_mag(
        apply_rules(skeleton, separating_set, constraints, names), constraints)
    pag = PAG(learn_mag(Constraints(BackgroundKnowledge(), names)), constraints)
    is_cyclic(add_order(directed_part(pag), constraints)) || return pag

    # what the tests say contradicts the tiers
    return PAG(learn_mag(constraints), constraints)
end

"Return `constraints.order` with the edges of `graph` added."
function add_order(graph, constraints)
    result = copy(constraints.order)
    foreach(edge -> add_edge!(result, src(edge), dst(edge)), edges(graph))
    return result
end

"""
    apply_rules(skeleton, separating_set, constraints, names)

Apply the orientation rules of the FCI algorithm until nothing changes, and return the PAG.

These are the rules R0 to R4 and R8 to R10 of Zhang (2008), "On the completeness of
orientation rules for causal discovery in the presence of latent confounders and selection
bias". They find all arrowheads and tails that the MAGs of the class have in common. R5 to
R7 are only needed with selection bias.

Then we add what follows from the tiers. If only some variables are in tiers, the rules can
miss something.
"""
function apply_rules(skeleton, separating_set, constraints, names)
    ends = [(a, b) for a in vertices(skeleton) for b in neighbors(skeleton, a)]
    marks = Marks(ends .=> :circle)
    pag = PAG(copy(skeleton), marks, names)

    # R0: if b is a collider, conditioning on it makes a and c dependent. If not, they are
    # dependent without it.
    for (a, b, c) in unshielded_triples(skeleton)
        b in separating_set(a, c) || (marks[a, b] = marks[c, b] = :arrow)
    end

    changed = true
    while changed
        changed = false
        for (a, b) in ends
            iscircle(pag, a, b) || continue
            new_mark = find_mark(pag, a, b, separating_set)
            new_mark === :circle && continue
            marks[a, b] = new_mark
            new_mark === :tail && (marks[b, a] = :arrow)
            changed = true
        end
        changed && continue
        # the tiers come last, so that they do not hide a tail that contradicts them
        for (a, b) in ends
            if iscircle(pag, b, a) && forbids(constraints, a, b)
                marks[b, a] = :arrow
                changed = true
            end
        end
    end
    return pag
end

"""
    find_mark(pag, a, b, separating_set)

Return what the circle in `a *-o b` must be, where `*` stands for any mark, or `:circle` if
it can still be both.
"""
function find_mark(pag, a, b, separating_set)
    common = common_neighbors(pag, a, b)

    # R2: with a tail at b, one of these arrowheads would point at a cause
    for c in common
        isarrow(pag, a, c) && isarrow(pag, c, b) || continue
        (iscause(pag, a, c) || iscause(pag, c, b)) && return :arrow
    end

    # R3: with a tail at b, R2 would make a an unshielded collider that R0 did not find
    into_b = filter(c -> isarrow(pag, c, b) && iscircle(pag, c, a), common)
    any(((c, d),) -> !has_edge(pag, c, d), combinations(into_b, 2)) && return :arrow

    # R1: with an arrowhead at b, there would be an unshielded collider that R0 did not find
    any(c -> c != a && !has_edge(pag, a, c) && isarrow(pag, c, b), neighbors(pag, b)) &&
        return :tail

    # R4: the separating set tells if b is a collider on a discriminating path
    x = find_discriminating_path(pag, b, a)
    x === nothing || return b in separating_set(x, a) ? :tail : :arrow

    return iscircle(pag, a, b) && isarrow(pag, b, a) && must_be_cause(pag, b, a) ? :tail :
           :circle
end

"""
    find_discriminating_path(pag, b, c)

Return the start `x` of a discriminating path `x, ..., a, b, c` for `b`, or `nothing` if
there is none.

This means that `x` and `c` are not adjacent, and that every variable between `x` and `b` is
a collider on the path and a parent of `c`. As in an unshielded triple, `b` is a collider on
the path if and only if it is not in the separating set of `x` and `c`.
"""
function find_discriminating_path(pag, b, c)
    colliders = filter(common_neighbors(pag, b, c)) do a
        isarrow(pag, b, a) && iscause(pag, a, c)
    end
    for a in colliders  # this vector grows
        for x in neighbors(pag, a)
            x != c && isarrow(pag, x, a) || continue
            has_edge(pag, x, c) || return x
            isbidirected(pag, x, a) && iscause(pag, x, c) && !(x in colliders) &&
                push!(colliders, x)
        end
    end
    return nothing
end

"""
    must_be_cause(pag, a, b)

Return whether `a o-> b` must be `a --> b`, because `a <-> b` is impossible.
"""
function must_be_cause(pag, a, b)
    # R8: a is a cause of b
    any(c -> iscause(pag, a, c) && iscause(pag, c, b), common_neighbors(pag, a, b)) &&
        return true

    starts = [c for c in neighbors(pag, a) if c != b && !isarrow(pag, c, a)]
    path_ends = [find_path_ends(pag, a, c) for c in starts]

    # R9: a is not a collider between c and b, so a <-> b needs a --> c, and then a is a
    # cause of b
    any(i -> !has_edge(pag, starts[i], b) && b in path_ends[i], eachindex(starts)) &&
        return true

    # R10: a is not a collider between c and d, so a is a cause of one of them, and both
    # lead to a cause of b
    causes = filter(c -> iscause(pag, c, b), neighbors(pag, b))
    leading = [c for (c, ends) in zip(starts, path_ends) if !isdisjoint(ends, causes)]
    return any(((c, d),) -> !has_edge(pag, c, d), combinations(leading, 2))
end

"""
    find_path_ends(pag, a, b)

Return where the uncovered potentially directed paths that start with `a, b` can lead.

On such a path, no edge has an arrowhead at its first variable, and two variables with one
other variable in between are not adjacent. If `a --> b`, all of its edges point away from
`a`, since otherwise there would be an unshielded collider that R0 did not find.
"""
function find_path_ends(pag, a, b)
    steps = [(a, b)]
    seen = Set(steps)
    for (u, v) in steps  # this vector grows
        for w in neighbors(pag, v)
            (w == u || has_edge(pag, u, w) || isarrow(pag, w, v) || (v, w) in seen) &&
                continue
            push!(steps, (v, w))
            push!(seen, (v, w))
        end
    end
    return BitSet(last.(steps))
end

"""
    find_mag(pag, constraints)

Return a MAG of the class, or a MAG that is close to `pag` if that is not a valid PAG.

For a valid PAG, it is enough to turn `o->` into `-->` and to direct the `o-o` edges without
cycles or new unshielded colliders (Zhang, 2008). If `pag` is not valid, this can put a
second arrowhead on some edges, which makes them `<->`. We then direct `<->` edges along the
causal order until the graph is a MAG. All `-->` edges follow this order, and the order
follows the tiers. So no variable is a cause of one in an earlier tier.
"""
function find_mag(pag::PAG, constraints)
    not_bidirected = SimpleDiGraph(nv(pag))
    for (a, b) in keys(pag.marks)
        isarrow(pag, b, a) || add_edge!(not_bidirected, a, b)
    end
    dag = find_dag(not_bidirected, constraints)

    marks = copy(pag.marks)
    for (a, b) in keys(marks)
        isarrow(pag, a, b) || (marks[a, b] = has_edge(dag, a, b) ? :arrow : :tail)
    end
    mag = MAG(pag.graph, marks, names(pag))
    ancestors = find_ancestors(mag)
    position = invperm(topological_sort(add_order(dag, constraints)))
    while (edge = find_invalid_edge(mag, ancestors)) !== nothing
        cause, effect = position[edge[1]] < position[edge[2]] ? edge : reverse(edge)
        marks[effect, cause] = :tail
        for causes in ancestors
            effect in causes && union!(causes, ancestors[cause])
        end
    end
    return mag
end

"""
    find_invalid_edge(mag, ancestors)

Return a `<->` edge to direct if the graph, which has no directed cycles, is not ancestral
or not maximal.
"""
function find_invalid_edge(mag, ancestors)
    latent = SimpleGraph(nv(mag))  # the <-> edges
    for (a, b) in keys(mag.marks)
        a < b && isbidirected(mag, a, b) && add_edge!(latent, a, b)
    end

    # ancestral: a and b cannot have a <-> edge if one is a cause of the other
    for edge in edges(latent)
        a, b = src(edge), dst(edge)
        (a in ancestors[b] || b in ancestors[a]) && return a, b
    end

    # maximal: variables that are not adjacent can be separated. This fails if there is an
    # inducing path between them, on which all other variables are colliders and causes of x
    # or y.
    for x in vertices(mag), y in (x + 1):nv(mag)

        has_edge(mag, x, y) && continue
        is_collider(v) = v != x && v != y && (v in ancestors[x] || v in ancestors[y])
        starts = filter(v -> isarrow(mag, x, v) && is_collider(v), neighbors(mag, x))
        ends = filter(v -> isarrow(mag, y, v) && is_collider(v), neighbors(mag, y))
        (isempty(starts) || isempty(ends)) && continue
        colliders, vertex_of = induced_subgraph(latent, filter(is_collider, vertices(mag)))
        for start in starts, stop in ends

            path = a_star(colliders, indexin((start, stop), vertex_of)...)
            isempty(path) || return vertex_of[src(first(path))], vertex_of[dst(first(path))]
        end
    end
    return nothing
end
