module RecursiveCausalDiscovery

using Combinatorics: combinations
using DataStructures: PriorityQueue
using Graphs
using LinearAlgebra
using PrecompileTools: @compile_workload, @setup_workload
using Random
using SpecialFunctions: erfcinv, gamma_inc, logabsbinomial
using Statistics
using Tables

export learn_skeleton, learn_cpdag, learn_pag
export RSLD, RSLW, MARVEL, LMARVEL, ROLHC
export CITest, FisherZ, ChiSquare, GTest, CustomTest, DSeparation, isindependent,
       markov_boundaries
export Skeleton, CPDAG, MAG, PAG, edge_table, edge_mark
export BackgroundKnowledge
export link_stability
export random_dag, random_gaussian_data, f1_score
export rsld, fisher_z, gen_er_dag_adj_mat, gen_gaussian_data  # deprecated

# for new subtypes of CITest, but not exported
@static if VERSION >= v"1.11"
    eval(Expr(:public, :any_independent, :find_coparents, :find_separating_set,
        :always_finds_smallest, :markov_boundary, :updates_by_search))
end

include("graphs.jl")
include("ci_tests.jl")
include("knowledge.jl")

include("recursion.jl")
include("rsl.jl")
include("marvel.jl")
include("lmarvel.jl")
include("rol_hc.jl")

include("partial_correlations.jl")
include("separating_sets.jl")
include("gaussian_boundaries.jl")
include("missing_values.jl")
include("fisher_z.jl")
include("gaussian_removal_order.jl")
include("contingency_tables.jl")
include("categorical_boundaries.jl")
include("contingency_tests.jl")
include("d_separation.jl")

include("orientation.jl")
include("score.jl")
include("latent_variables.jl")
include("learn.jl")
include("stability.jl")
include("simulation.jl")
include("deprecated.jl")

# compile the common cases ahead of time, so that the first call is fast
@setup_workload begin
    x = repeat([1.0, -1.0, 2.0, 0.0, 1.0, 3.0, -2.0], 20)
    y = repeat([0.0, 1.0, 1.0, -2.0, 2.0], 28)
    z = x + y + repeat([1.0, 0.0, -1.0, 0.0], 35)
    data = (; x, y, z, w = z + repeat([0.0, 1.0], 70))
    @compile_workload begin
        matrix = Tables.matrix(data)
        for test in (FisherZ(matrix), ChiSquare(matrix)),
            algorithm in (RSLD(), RSLW(3), MARVEL(), ROLHC())

            learn_cpdag(test, algorithm)
        end
        for test in (FisherZ(matrix), FisherZ(data), ChiSquare(matrix))
            learn_skeleton(test)
            repr(MIME"text/plain"(), learn_cpdag(test))
            repr(MIME"text/plain"(), learn_pag(test))
        end
    end
end

end
