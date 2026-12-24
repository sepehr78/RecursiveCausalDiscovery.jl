# Learn a causal graph from the data in data.csv, and compare it with the true graph.

using RecursiveCausalDiscovery
using CSV
using Graphs
using Tables

# load data (columns are variables and rows are samples)
data = CSV.read(joinpath(@__DIR__, "data.csv"), Tables.matrix)

# learn the causal graph using RSL-D and a Gaussian conditional independence test
cpdag = learn_cpdag(FisherZ(data; significance_level = 0.01), RSLD())
display(cpdag)

# load the true graph
true_adj_mat = CSV.read(joinpath(@__DIR__, "dag_adj_mat.csv"), Tables.matrix; header = false)
true_dag = SimpleDiGraph(true_adj_mat)

# compare with the true CPDAG, because the data cannot determine all directions of the true DAG
println("F1 score of the CPDAG: ", f1_score(CPDAG(true_dag), cpdag))
println("F1 score of the skeleton: ", f1_score(SimpleGraph(true_dag), SimpleGraph(cpdag)))
