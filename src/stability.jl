"""
    link_stability(learn, data;
                   num_resamples = 200, replace = false, rng = Random.default_rng())

Learn a graph from many random parts of the data, and return how often each edge is found.

`learn` is a function that maps data to a learned graph. By default, each graph is learned
from a random two thirds of the rows, so weak edges have a lower share than they would have
with all rows.

The result has one row for each pair of variables with an edge in at least one graph, the
most frequent ones first. `link` is the share of graphs with an edge between `a` and `b`.
The other columns are the shares of each type of edge, such as `-->` and `<--`. It is a
table for all packages that support Tables.jl.

If you start Julia with several threads (`julia -t auto`), several graphs are learned at the
same time.

# Arguments
- `num_resamples`: how many graphs to learn.
- `replace`: if `true`, draw as many rows as the data have, with replacement. Use this only
  with [`FisherZ`](@ref), for which the shares are then more accurate. Other CI tests take
  repeated rows for more evidence than there is.
- `rng`: the random number generator that draws the rows. The result does not depend on the
  number of threads.

# Examples
```julia
stability = link_stability(data) do part
    learn_cpdag(FisherZ(part))
end
DataFrame(stability)
```
"""
function link_stability(
        learn, data; num_resamples = 200, replace = false, rng = Random.default_rng())
    n = num_rows(data)
    parts = map(1:num_resamples) do _
        replace ? rand(rng, 1:n, n) : randperm(rng, n)[1:(2n ÷ 3)]
    end
    graphs = map_parallel(rows -> learn(take_rows(data, rows))::CausalGraph, parts)

    counts = Dict{Tuple{Int, Int}, Dict{Symbol, Int}}()
    for graph in graphs, edge in edges(SimpleGraph(graph.graph))

        a, b = src(edge), dst(edge)
        counts_of_pair = get!(Dict{Symbol, Int}, counts, (a, b))
        edge_type = Symbol(draw_edge(graph, a, b))
        counts_of_pair[edge_type] = get(counts_of_pair, edge_type, 0) + 1
    end
    variables = isempty(graphs) ? Int[] : names(first(graphs))
    if isempty(counts)
        return @NamedTuple{a::eltype(variables), b::eltype(variables), link::Float64}[]
    end

    edge_types = sort!(collect(union(Symbol[], keys.(values(counts))...)))
    rows = map(sort!(collect(counts); by = first)) do ((a, b), counts_of_pair)
        shares = [get(counts_of_pair, edge_type, 0) / num_resamples
                  for edge_type in edge_types]
        link = sum(values(counts_of_pair)) / num_resamples
        return (; a = variables[a], b = variables[b], link, (edge_types .=> shares)...)
    end
    return sort!(rows; by = row -> row.link, rev = true)
end

num_rows(data::AbstractMatrix) = size(data, 1)
num_rows(data) = Tables.rowcount(Tables.columns(data))

take_rows(data::AbstractMatrix, rows) = data[rows, :]
take_rows(data, rows) = Tables.subset(data, rows)
