"""
    DSeparation(graph, observed = vertices(graph))

A perfect CI test that reads the answers from the true causal graph, to check what an
algorithm does without the mistakes of a real test.

`graph` is a directed acyclic graph from Graphs.jl, or a [`MAG`](@ref). Variable `i` of the
test is the vertex `observed[i]`, and the vertices that are not in `observed` are latent.

# Examples
```jldoctest
julia> using RecursiveCausalDiscovery, Graphs

julia> dag = SimpleDiGraph([0 0 1 0; 0 0 1 0; 0 0 0 1; 0 0 0 0]);

julia> learn_cpdag(DSeparation(dag))
CPDAG with 4 variables and 3 edges:
  1 --> 3
  2 --> 3
  3 --> 4
```
"""
struct DSeparation{G <: AbstractGraph{Int}, L} <: CITest
    dag::G
    "The vertex of each variable."
    observed::Vector{Int}
    names::Vector{L}
end

function DSeparation(dag::AbstractGraph, observed = vertices(dag))
    is_directed(dag) && !is_cyclic(dag) ||
        throw(ArgumentError("The graph must be directed and acyclic."))
    return DSeparation(dag, collect(Int, observed), collect(Int, observed))
end

# A MAG has the same independencies as a DAG in which every <-> edge is a latent common
# cause.
function DSeparation(mag::MAG)
    dag = SimpleDiGraph(nv(mag))
    for edge in edges(mag)
        a, b = src(edge), dst(edge)
        if edge_mark(mag, a, b) === edge_mark(mag, b, a)
            add_vertex!(dag)
            add_edge!(dag, nv(dag), a)
            add_edge!(dag, nv(dag), b)
        else
            add_edge!(dag, edge_mark(mag, a, b) === :arrow ? (a, b) : (b, a))
        end
    end
    return DSeparation(dag, collect(1:nv(mag)), names(mag))
end

Base.names(test::DSeparation) = test.names

function isindependent(test::DSeparation, x::Integer, y::Integer, given)
    return isdseparated(test.dag, test.observed[x], test.observed[y], test.observed[given])
end

"""
    isdseparated(dag, x, y, given)

Return whether `x` and `y` are d-separated by the vertices in `given`: every path between
them has a collider without descendants in `given`, or another vertex that is in `given`.
"""
function isdseparated(dag, x, y, given)
    isgiven = falses(nv(dag))
    isgiven[given] .= true
    # a collider only lets a path through if it or one of its descendants is given
    isopen_collider = has_descendant(dag, isgiven)

    # walk along all paths that are open, and remember if we reach a vertex from a parent or
    # from a child
    from_parent, from_child = falses(nv(dag)), falses(nv(dag))
    from_child[x] = true
    to_visit = [(x, false)]
    while !isempty(to_visit)
        v, came_from_parent = pop!(to_visit)
        v == y && return false
        if came_from_parent ? isopen_collider[v] : !isgiven[v]
            for u in inneighbors(dag, v)
                from_child[u] || push!(to_visit, (u, false))
                from_child[u] = true
            end
        end
        if !isgiven[v]
            for u in outneighbors(dag, v)
                from_parent[u] || push!(to_visit, (u, true))
                from_parent[u] = true
            end
        end
    end
    return true
end

"""
Return for each vertex whether it or one of its descendants is in the set of vertices for
which `isin` is true.
"""
function has_descendant(dag, isin)
    result = copy(isin)
    to_visit = findall(isin)
    while !isempty(to_visit)
        for u in inneighbors(dag, pop!(to_visit))
            result[u] || push!(to_visit, u)
            result[u] = true
        end
    end
    return result
end
