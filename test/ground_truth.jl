# Random causal graphs, and the correct answers to compare the algorithms with. None of this
# uses the code that we test.

"""
Return whether two non-adjacent parents of a variable have a third parent that is adjacent
to both.
"""
function has_diamond(dag)
    skeleton = SimpleGraph(dag)
    return any(vertices(dag)) do z
        any(combinations(inneighbors(dag, z), 2)) do (x, y)
            !has_edge(skeleton, x, y) &&
                any(w -> has_edge(skeleton, w, x) && has_edge(skeleton, w, y), inneighbors(dag, z))
        end
    end
end

clique_number(dag) = maximum(length, maximal_cliques(SimpleGraph(dag)))

"All DAGs with `n` vertices whose edges go from smaller to larger numbers."
function ordered_dags(n)
    pairs = [Edge(a, b) for b in 1:n for a in 1:(b - 1)]
    return map(powerset(pairs)) do chosen
        dag = SimpleDiGraph(n)
        foreach(edge -> add_edge!(dag, edge), chosen)
        return dag
    end
end

"""
Return the CPDAG of `dag` by going through all equivalent DAGs, or through those for which
`agrees` is true.

Two DAGs are equivalent if and only if reversing covered edges, one at a time, turns one
into the other (Chickering, 1995). An edge a → b is covered if b has the same parents as a,
plus a itself.
"""
function cpdag_by_enumeration(dag; agrees = Returns(true))
    equivalent = Set([dag])
    to_visit = [dag]
    while !isempty(to_visit)
        current = pop!(to_visit)
        for edge in edges(current)
            a, b = src(edge), dst(edge)
            issetequal(inneighbors(current, b), [inneighbors(current, a); a]) || continue
            other = copy(current)
            rem_edge!(other, a, b)
            add_edge!(other, b, a)
            other in equivalent || push!(to_visit, other)
            push!(equivalent, other)
        end
    end
    return reduce(union, filter(agrees, collect(equivalent)))
end

"""
Return data whose correlations are exactly the true ones for a random linear model with this
graph.
"""
function exact_data(rng, dag)
    n = nv(dag)
    weights = Matrix(adjacency_matrix(dag)) .* rand(rng, (-1, 1), n, n) .*
              (0.5 .+ rand(rng, n, n) ./ 2)
    noise = Matrix(qr([ones(4n) randn(rng, 4n, n)]).Q)[:, 2:end]  # all means and correlations are zero
    return noise / (I - weights)
end

"""
Return a test whose answers are those of a perfect CI test, but come from the fast methods
for `FisherZ`.
"""
function exact_fisher_z(rng, dag, observed = vertices(dag))
    correlations = cor(exact_data(rng, dag)[:, observed])
    k = length(observed)
    # with so many samples, the searches for Markov boundaries find any dependence
    num_samples = 10^10
    search = RCD.BoundarySearch(correlations, num_samples)
    return FisherZ(collect(1:k), correlations, num_samples, fill(1e-6, k), search)
end

const MARKS = Dict('<' => :arrow, '>' => :arrow, '-' => :tail, 'o' => :circle)

"Build a MAG or PAG from text like `\"1 o-> 2, 2 --> 3\"`."
function parse_graph(T, n, text)
    graph, marks = SimpleGraph(n), Dict{Tuple{Int, Int}, Symbol}()
    for edge in split(text, ", ")
        a, symbol, b = split(edge)
        a, b = parse(Int, a), parse(Int, b)
        add_edge!(graph, a, b)
        marks[b, a], marks[a, b] = MARKS[first(symbol)], MARKS[last(symbol)]
    end
    return T(graph, marks, collect(1:n))
end

"""
Return all sets that separate each pair of variables that are not adjacent, or `nothing` if
this is not a MAG.
"""
function independencies(mag)
    n = nv(mag)
    dag = SimpleDiGraph(n)
    for ((a, b), mark) in mag.marks
        if mark === :tail
            add_edge!(dag, b, a)
        elseif a < b && mag.marks[b, a] === :arrow
            add_vertex!(dag)
            add_edge!(dag, nv(dag), a)
            add_edge!(dag, nv(dag), b)
        end
    end
    is_cyclic(dag) && return nothing
    any(((a, b),) -> mag.marks[a, b] === :arrow && has_path(dag, b, a), keys(mag.marks)) &&
        return nothing  # not ancestral
    result = Dict{Tuple{Int, Int}, Vector{Vector{Int}}}()
    for (x, y) in combinations(1:n, 2)
        has_edge(mag, x, y) && continue
        result[x, y] = filter(z -> d_separated(dag, x, y, z), collect(powerset(setdiff(1:n, x, y))))
        isempty(result[x, y]) && return nothing  # not maximal
    end
    return result
end

"Test d-separation with the moralized graph of the ancestors."
function d_separated(dag, x, y, given)
    relevant = filter(v -> any(u -> has_path(dag, v, u), [x; y; given]), vertices(dag))
    graph = SimpleGraph(dag)
    for v in relevant, (a, b) in combinations(inneighbors(dag, v), 2)

        add_edge!(graph, a, b)
    end
    return !has_path(graph, x, y; exclude_vertices = [setdiff(vertices(dag), relevant);
                                                      given])
end

"""
Return the MAGs, the independencies and the PAG of every equivalence class with this
skeleton, by listing all graphs.
"""
function equivalence_classes(n, skeleton)
    classes = Dict()
    for symbols in Iterators.product(fill(["-->", "<--", "<->"], length(skeleton))...)
        mag = parse_graph(MAG, n, join(
            ["$a $symbol $b"
             for ((a, b), symbol) in zip(skeleton, symbols)], ", "))
        key = independencies(mag)
        key === nothing || push!(get!(classes, key, []), mag)
    end
    return map(collect(classes)) do (independent, mags)
        marks = Dict(ends => allequal(mag.marks[ends] for mag in mags) ? mark : :circle
        for (ends, mark) in first(mags).marks)
        (; mags, independent, pag = PAG(first(mags).graph, marks, collect(1:n)))
    end
end
