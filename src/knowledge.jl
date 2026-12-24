"""
    BackgroundKnowledge(; time_order = [], required = [], forbidden = [])

What you already know about the causal graph. Pass it to an algorithm as `knowledge`.

Variables are given by their name, or by their column number if the data are a matrix. The
algorithms assume that the knowledge is correct: if the data contradict it, the learned
graph follows the knowledge. Wrong knowledge can therefore also cause mistakes in other
parts of the graph.

# Arguments
- `time_order`: groups of variables, the earliest one first. They are also known as tiers. A
  variable cannot be a cause, direct or indirect, of a variable in an earlier group.
  Variables of the same group can cause each other. There is no restriction for variables
  that are in no group, and some directions that follow from the order may then stay open.
  If all variables are in a group, all algorithms except [`ROLHC`](@ref) also use the order
  to find the edges.
- `required`: pairs `a => b` for which the edge `a → b` exists.
- `forbidden`: pairs `a => b` for which the edge `a → b` does not exist. The edge `b → a`
  can still exist, unless you forbid it, too.

[`LMARVEL`](@ref) only takes `time_order`. With latent variables, an edge can also stand for
an indirect effect, so it is not clear what a required or forbidden edge would mean.

# Examples
```julia
knowledge = BackgroundKnowledge(
    time_order = [[:age], [:exercise, :calories, :weight, :blood_pressure]],
    forbidden = [:exercise => :calories],
)
learn_cpdag(FisherZ(data); knowledge)
```
"""
struct BackgroundKnowledge
    time_order::Vector{Vector{Any}}
    required::Vector{Pair}
    forbidden::Vector{Pair}
end

function BackgroundKnowledge(; time_order = [], required = [], forbidden = [])
    if any(group -> group isa Union{Symbol, AbstractString}, time_order)
        throw(ArgumentError("time_order must consist of groups of variables, \
            for example [[:a], [:b, :c]]."))
    end
    return BackgroundKnowledge(
        collect(Vector{Any}, time_order), collect(Pair, required), collect(Pair, forbidden))
end

"""
[`BackgroundKnowledge`](@ref) about the variables `1:n` of a data set.
"""
struct Constraints
    "The groups of `time_order`, which we call tiers here."
    tiers::Vector{Vector{Int}}
    "The number of the tier of each variable, or 0 if it is in none."
    tier_of::Vector{Int}
    required::Set{Tuple{Int, Int}}
    forbidden::Set{Tuple{Int, Int}}
    """
    Has a path from `a` to `b` if `b` cannot be a cause of `a`. Vertex `n + t` comes after
    all variables of tier `t`, and before those of the next tier.
    """
    order::SimpleDiGraph{Int}
end

function Constraints(knowledge::BackgroundKnowledge, names)
    index_of = Dict(name => i for (i, name) in enumerate(names))
    function index(name)
        key = haskey(index_of, name) || !(name isa AbstractString) ? name : Symbol(name)
        haskey(index_of, key) || throw(ArgumentError(
            "The background knowledge has $(repr(name)), which is not in the data."))
        return index_of[key]
    end
    tiers = [index.(tier) for tier in knowledge.time_order]
    required = Set((index(a), index(b)) for (a, b) in knowledge.required)
    forbidden = Set((index(a), index(b)) for (a, b) in knowledge.forbidden)

    allunique(Iterators.flatten(tiers)) ||
        throw(ArgumentError("A variable can only be in one group of time_order."))
    isdisjoint(required, forbidden) ||
        throw(ArgumentError("The same edge is both required and forbidden."))

    n = length(names)
    tier_of = zeros(Int, n)
    order = SimpleDiGraph(n + length(tiers))
    for (a, b) in required
        add_edge!(order, a, b)
    end
    for (t, tier) in enumerate(tiers)
        t > 1 && add_edge!(order, n + t - 1, n + t)
        for v in tier
            tier_of[v] = t
            t > 1 && add_edge!(order, n + t - 1, v)
            add_edge!(order, v, n + t)
        end
    end
    is_cyclic(order) &&
        throw(ArgumentError("The required edges form a cycle, or go back in time."))
    return Constraints(tiers, tier_of, required, forbidden, order)
end

"""
    forbids(constraints, a, b)

Return whether the edge `a → b` is impossible.
"""
function forbids(c::Constraints, a, b)
    return 0 < c.tier_of[b] < c.tier_of[a] || (a, b) in c.forbidden || (b, a) in c.required
end

has_complete_time_order(c::Constraints) = !isempty(c.tiers) && !(0 in c.tier_of)

"""
    known_order(constraints, graph)

Return a graph with a path from `a` to `b` if `b` cannot be a cause of `a`.

This includes the edges of `graph` that have only one possible direction. If all variables
are in tiers, these already prevent all paths back in time, so we leave out the order of the
tiers to save time.
"""
function known_order(c::Constraints, graph)
    order = has_complete_time_order(c) ? SimpleDiGraph(nv(c.order)) : copy(c.order)
    foreach(edge -> add_edge!(order, edge...), c.required)
    for edge in edges(graph), (a, b) in ((src(edge), dst(edge)), (dst(edge), src(edge)))

        forbids(c, b, a) && add_edge!(order, a, b)
    end
    return order
end

"""
    correct_edges!(skeleton, constraints)

Add the required edges to `skeleton`, and remove the edges for which no direction agrees
with the knowledge.
"""
function correct_edges!(skeleton, c::Constraints)
    foreach(edge -> add_edge!(skeleton, edge...), c.required)
    for edge in collect(edges(skeleton))
        a, b = src(edge), dst(edge)
        forbids(c, a, b) && forbids(c, b, a) && rem_edge!(skeleton, a, b)
    end

    # If the edges with only one possible direction form a cycle, the data must be wrong
    # about one that they added.
    order = known_order(c, skeleton)
    while (cycle = find_cycle(order)) !== nothing
        a, b = cycle[findfirst(edge -> !has_edge(c.order, edge...), cycle)]
        rem_edge!(order, a, b)
        rem_edge!(skeleton, a, b)
    end
    return skeleton
end

"""
    find_cycle(graph)

Return the edges `(a, b)` of a directed cycle, or `nothing` if there is none.
"""
function find_cycle(graph)
    is_cyclic(graph) || return nothing
    # leave out the vertices that are in no cycle, then every way leads into one
    isleft = trues(nv(graph))
    while true
        ends = [v
                for v in vertices(graph)
                if isleft[v] && !any(u -> isleft[u], outneighbors(graph, v))]
        isempty(ends) && break
        isleft[ends] .= false
    end
    path = [findfirst(isleft)]
    while allunique(path)
        push!(path, first(v for v in outneighbors(graph, last(path)) if isleft[v]))
    end
    start = findfirst(==(last(path)), path)
    return [(path[i], path[i + 1]) for i in start:(length(path) - 1)]
end
