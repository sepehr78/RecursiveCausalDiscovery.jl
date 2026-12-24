# Generate random data from a random causal graph, and learn the graph with all algorithms.

using RecursiveCausalDiscovery
using Graphs

# generate a random DAG with 30 variables, where each edge exists with probability 0.1
true_dag = random_dag(30, 0.1)

# generate random Gaussian data with 1000 samples
data = random_gaussian_data(true_dag, 1000)

# learn with each algorithm that assumes no latent variables
test = FisherZ(data)
for algorithm in (RSLD(), RSLW(3), MARVEL(), ROLHC())
    local cpdag = learn_cpdag(test, algorithm)
    println(nameof(typeof(algorithm)), ": F1 score ", f1_score(CPDAG(true_dag), cpdag))
end

# make the first two variables latent, and learn the PAG of the others with L-MARVEL
observed = 3:30
pag = learn_pag(FisherZ(data[:, observed]), LMARVEL())
true_pag = PAG(MAG(true_dag, observed))
println("L-MARVEL: F1 score of the skeleton ", f1_score(SimpleGraph(true_pag), SimpleGraph(pag)))
