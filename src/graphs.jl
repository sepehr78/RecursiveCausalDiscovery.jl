"""
    CausalGraph <: Graphs.AbstractGraph{Int}

A learned or true graph over named variables: a [`Skeleton`](@ref), [`CPDAG`](@ref),
[`MAG`](@ref) or [`PAG`](@ref).

Vertex `i` is the variable in column `i` of the data, and `names(graph)[i]` is its name. See
also [`edge_table`](@ref) and [`edge_mark`](@ref).

The functions of Graphs.jl that only read a graph work, for example `all_neighbors` or
`connected_components`. For the others, get an ordinary graph with `SimpleGraph(graph)` or
`SimpleDiGraph(graph)`. A [`CPDAG`](@ref) is directed, so `neighbors` leaves out the direct
causes of a variable, and `all_neighbors` has them, too.
"""
abstract type CausalGraph <: AbstractGraph{Int} end

"""
    Skeleton <: CausalGraph

An undirected graph that says which variables are adjacent. `SimpleGraph(skeleton)` is the
same graph without the names.
"""
struct Skeleton{L} <: CausalGraph
    graph::SimpleGraph{Int}
    names::Vector{L}
end

"""
    CPDAG <: CausalGraph

A completed partially directed acyclic graph. It represents all causal graphs that have the
same conditional independencies: an edge is directed if it has the same direction in all of
them, and undirected otherwise.

With [`BackgroundKnowledge`](@ref), it only represents the graphs that agree with it.

As in CausalInference.jl, an undirected edge between `a` and `b` is stored as two edges, `a
→ b` and `b → a`. `SimpleDiGraph(cpdag)` is the same graph without the names.
"""
struct CPDAG{L} <: CausalGraph
    graph::SimpleDiGraph{Int}
    names::Vector{L}

    # `CPDAG(dag, names)` is something else: it computes the CPDAG of a DAG
    CPDAG{L}(graph, names) where {L} = new{L}(graph, names)
end

"""
    MAG <: CausalGraph

A maximal ancestral graph, which is a causal graph over the observed variables when others
are latent. It has two types of edges:

- `a --> b`: `a` is a direct or indirect cause of `b`.
- `a <-> b`: neither is a cause of the other. They have a latent common cause.

We assume that there is no selection bias, so there are no undirected edges.
"""
struct MAG{L} <: CausalGraph
    graph::SimpleGraph{Int}
    marks::Dict{Tuple{Int, Int}, Symbol}
    names::Vector{L}
end

"""
    PAG <: CausalGraph

A partial ancestral graph. It represents all [`MAG`](@ref)s that have the same conditional
independencies. Each end of an edge has an arrowhead or a tail if all of these MAGs have it
there, and a circle otherwise:

- `a --> b`: `a` is a direct or indirect cause of `b`.
- `a <-> b`: neither is a cause of the other. They have a latent common cause.
- `a o-> b`: `b` is not a cause of `a`. It can be either of the above.
- `a o-o b`: it can be any of the above, in either direction.

[`edge_mark`](@ref) returns the mark at one end.
"""
struct PAG{L} <: CausalGraph
    graph::SimpleGraph{Int}
    marks::Dict{Tuple{Int, Int}, Symbol}
    names::Vector{L}
end

"""
    names(graph::CausalGraph)

Return the names of the variables: the column names of a table as `Symbol`s, or the column
numbers of a matrix.
"""
Base.names(g::CausalGraph) = g.names

Graphs.nv(g::CausalGraph) = nv(g.graph)
Graphs.ne(g::CausalGraph) = ne(g.graph)
Graphs.vertices(g::CausalGraph) = vertices(g.graph)
Graphs.edges(g::CausalGraph) = edges(g.graph)
Graphs.edgetype(g::CausalGraph) = edgetype(g.graph)
Graphs.has_vertex(g::CausalGraph, v::Integer) = has_vertex(g.graph, v)
Graphs.has_edge(g::CausalGraph, a::Integer, b::Integer) = has_edge(g.graph, a, b)
Graphs.inneighbors(g::CausalGraph, v::Integer) = inneighbors(g.graph, v)
Graphs.outneighbors(g::CausalGraph, v::Integer) = outneighbors(g.graph, v)
Graphs.is_directed(::Type{<:CausalGraph}) = false
Graphs.is_directed(::Type{<:CPDAG}) = true

function Base.:(==)(g::G, h::G) where {G <: CausalGraph}
    all(f -> getfield(g, f) == getfield(h, f), fieldnames(G))
end
Base.hash(g::CausalGraph, h::UInt) = hash(g.names, hash(collect(edges(g)), h))

"""
    edge_mark(graph::CausalGraph, a::Integer, b::Integer)

Return the mark at the end of `b` of the edge between the variables `a` and `b`: `:arrow`,
`:tail`, or `:circle` if it can be both.

An undirected edge has a tail at both ends.
"""
function edge_mark(g::CausalGraph, a::Integer, b::Integer)
    isadjacent(g, a, b) ||
        throw(ArgumentError("There is no edge between the variables $a and $b."))
    return mark_at_end(g, a, b)
end

mark_at_end(::Skeleton, a, b) = :tail
mark_at_end(g::CPDAG, a, b) = has_edge(g, b, a) ? :tail : :arrow
mark_at_end(g::Union{MAG, PAG}, a, b) = g.marks[a, b]

"""
    edge_table(graph::CausalGraph)

Return all edges as a vector of `(; a, edge, b)`, with the names of the two variables and an
edge like `"-->"`.

The result is a table for all packages that support Tables.jl, for example
`DataFrame(edge_table(graph))`. Edges with an arrowhead at only one end point from `a` to
`b`.

# Examples
```jldoctest
julia> using RecursiveCausalDiscovery, Graphs

julia> edge_table(CPDAG(SimpleDiGraph([0 0 1 0; 0 0 1 0; 0 0 0 1; 0 0 0 0])))
3-element Vector{@NamedTuple{a::Int64, edge::String, b::Int64}}:
 (a = 1, edge = "-->", b = 3)
 (a = 2, edge = "-->", b = 3)
 (a = 3, edge = "-->", b = 4)
```
"""
function edge_table(g::CausalGraph)
    return [edge_row(g, a, b) for a in vertices(g) for b in all_neighbors(g, a) if a < b]
end

function edge_row(g::CausalGraph, a, b)
    if edge_mark(g, b, a) === :arrow && edge_mark(g, a, b) !== :arrow
        a, b = b, a
    end
    return (; a = names(g)[a], edge = draw_edge(g, a, b), b = names(g)[b])
end

function draw_edge(g::CausalGraph, a, b)
    left = (arrow = "<", tail = "-", circle = "o")[edge_mark(g, b, a)]
    right = (arrow = ">", tail = "-", circle = "o")[edge_mark(g, a, b)]
    return left * "-" * right
end

function Base.show(io::IO, g::CausalGraph)
    num_edges = ne(SimpleGraph(g.graph))
    print(io, nameof(typeof(g)), " with ", nv(g), " variables and ",
        num_edges, num_edges == 1 ? " edge" : " edges")
end

function Base.show(io::IO, ::MIME"text/plain", g::CausalGraph)
    show(io, g)
    rows = edge_table(g)
    # the REPL also shows the prompts and the first line
    max_rows = get(io, :limit, false) ? max(displaysize(io)[1] - 5, 1) : length(rows)
    isempty(rows) || print(io, ":")
    for row in first(rows, max_rows)
        print(io, "\n  ", row.a, " ", row.edge, " ", row.b)
    end
    length(rows) > max_rows && print(io, "\n  ⋮")
    return nothing
end
