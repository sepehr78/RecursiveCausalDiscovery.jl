"""
    random_dag([rng], n, edge_probability)

Return a random directed acyclic graph with `n` vertices from the Erdős–Rényi model, as a
`SimpleDiGraph`.

The numbers of the vertices say nothing about the causal order.
"""
function random_dag(rng::AbstractRNG, n::Integer, edge_probability::Real)
    order = randperm(rng, n)
    dag = SimpleDiGraph(n)
    for j in 1:n, i in 1:(j - 1)

        rand(rng) < edge_probability && add_edge!(dag, order[i], order[j])
    end
    return dag
end

function random_dag(n::Integer, edge_probability::Real)
    random_dag(Random.default_rng(), n, edge_probability)
end

"""
    random_gaussian_data([rng], dag, num_samples)

Return a matrix of samples from a random linear Gaussian model with this causal graph, with
one column per variable.

As in Section 9.1.2 of the paper, each variable is a weighted sum of its parents plus
Gaussian noise. The weights are uniform on [-1.5, -1] and [1, 1.5], and the standard
deviations of the noise on [0.7, 1.2].

# Examples
```jldoctest
julia> using RecursiveCausalDiscovery, Random

julia> rng = Xoshiro(0);

julia> dag = random_dag(rng, 10, 0.2);

julia> data = random_gaussian_data(rng, dag, 1000);

julia> size(data)
(1000, 10)
```
"""
function random_gaussian_data(rng::AbstractRNG, dag::AbstractGraph, num_samples::Integer)
    data = zeros(num_samples, nv(dag))
    for v in topological_sort(dag)
        x = view(data, :, v)
        randn!(rng, x)
        x .*= 0.7 + 0.5 * rand(rng)
        for u in inneighbors(dag, v)
            weight = rand(rng, (-1, 1)) * (1 + rand(rng) / 2)
            @views x .+= weight .* data[:, u]
        end
    end
    return data
end

function random_gaussian_data(dag::AbstractGraph, num_samples::Integer)
    return random_gaussian_data(Random.default_rng(), dag, num_samples)
end

"""
    f1_score(true_graph, learned_graph)

Return the F1 score of the edges of a learned graph, from 0 to 1. It is the harmonic mean of
the share of learned edges that are correct, and the share of true edges that were found.

In directed graphs, an edge with a wrong direction is a mistake. Compare skeletons if
directions do not matter, for example `f1_score(SimpleGraph(dag), learn_skeleton(test))`. In
a [`MAG`](@ref) or [`PAG`](@ref), only the edges count, and not the marks at their ends.
"""
function f1_score(true_graph::AbstractGraph, learned_graph::AbstractGraph)
    num_correct = length(intersect(edges(true_graph), edges(learned_graph)))
    return num_correct == 0 ? 0.0 : 2 * num_correct / (ne(true_graph) + ne(learned_graph))
end
