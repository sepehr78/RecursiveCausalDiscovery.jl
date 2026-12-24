# Names of version 0.2. They still work, and print a deprecation warning with `julia
# --depwarn=yes`.

"""
    rsld(data, ci_test, orient_edges = true; mkbd_ci_test = ci_test)

Deprecated. Use `learn_cpdag(CustomTest(ci_test, data))`, or `learn_cpdag(FisherZ(data))` if
the test was `fisher_z`, which is much faster.
"""
function rsld(data, ci_test::Function, orient_edges = true; mkbd_ci_test = ci_test)
    Base.depwarn(
        "`rsld(data, ci_test)` is deprecated, \
        use `learn_cpdag(CustomTest(ci_test, data))` instead.", :rsld)
    test = CustomTest(ci_test, data)
    boundaries = markov_boundaries(CustomTest(mkbd_ci_test, data))
    orient_edges && return learn_cpdag(test; boundaries).graph
    return SimpleDiGraph(learn_skeleton(test; boundaries).graph)
end

"""
    fisher_z(x, y, given, data, significance_level = 0.01)

Deprecated. Use `isindependent(FisherZ(data; significance_level), x, y, given)`.
"""
function fisher_z(x, y, given, data, significance_level = 0.01)
    Base.depwarn(
        "`fisher_z(x, y, given, data)` is deprecated, \
        use `isindependent(FisherZ(data), x, y, given)` instead.", :fisher_z)
    test = FisherZ(data[:, [given; x; y]]; significance_level)
    k = length(given)
    return isindependent(test, k + 1, k + 2, 1:k)
end

"""
    gen_er_dag_adj_mat(num_vars, edge_prob)

Deprecated. Use [`random_dag`](@ref), which returns a graph.
"""
function gen_er_dag_adj_mat(num_vars, edge_prob)
    Base.depwarn(
        "`gen_er_dag_adj_mat` is deprecated, use `random_dag` instead.", :gen_er_dag_adj_mat)
    return Matrix(adjacency_matrix(random_dag(num_vars, edge_prob)))
end

"""
    gen_gaussian_data(dag_adj_mat, num_samples)

Deprecated. Use [`random_gaussian_data`](@ref).
"""
function gen_gaussian_data(dag_adj_mat, num_samples)
    Base.depwarn("`gen_gaussian_data` is deprecated, \
        use `random_gaussian_data` instead.", :gen_gaussian_data)
    return random_gaussian_data(SimpleDiGraph(dag_adj_mat), num_samples)
end
