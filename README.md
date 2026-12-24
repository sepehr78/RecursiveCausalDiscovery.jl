# RecursiveCausalDiscovery.jl
A Julia implementation of [Recursive Causal Discovery](https://arxiv.org/abs/2403.09300) algorithms. Recursive Causal Discovery (RCD) is an efficient approach for causal discovery (i.e., learning a causal graph from data).

[![CI](https://github.com/sepehr78/RecursiveCausalDiscovery.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/sepehr78/RecursiveCausalDiscovery.jl/actions/workflows/ci.yml)
[![codecov](https://codecov.io/github/sepehr78/RecursiveCausalDiscovery.jl/graph/badge.svg?token=ELQDCTLFCT)](https://codecov.io/github/sepehr78/RecursiveCausalDiscovery.jl)
[![Documentation](https://img.shields.io/badge/docs-main-blue.svg)](https://sepehr78.github.io/RecursiveCausalDiscovery.jl/)

# Overview
I rewrote the package for version 0.3. It now has all the algorithms of the paper, and most of what our Python package [rcd](https://github.com/ban-epfl/rcd) can do. If you used version 0.2, see the [changelog](CHANGELOG.md) for what changed. Your old code should still work, unless it used `opt_fisher_z`.

### Comparison of RCD with the PC algorithm implemented in [CausalInference.jl](https://github.com/mschauer/CausalInference.jl)
The following plots show the F1 score of the learned skeleton (computed using true causal graph), and number of conditional independence (CI) tests done. Each point is the mean of 20 random graphs with 4 neighbors per variable on average, with 1000 samples of Gaussian data, and the bands are two standard errors. Both algorithms use Fisher's Z-test with a significance level of 0.01.

<img src="rcd_vs_pc.png" alt="F1 score and #CI tests of RSL versus PC" width="500"/>

In these plots, RSL finds the Markov boundaries as in the paper, with one test for each pair of variables (at level 2/n² for n variables), so that all its CI tests can be counted. By default, `FisherZ` finds them in a more accurate way, and the F1 score is then 0.95 to 0.96 for 50 to 200 variables.

### Implemented algorithms
 - [x] Recursive Structure Learning (RSL): `RSLD` and `RSLW`
 - [x] MArkov boundary-based Recursive Variable ELimination (MARVEL): `MARVEL`
 - [x] Latent MARVEL (L-MARVEL): `LMARVEL`
 - [x] Removable Order Learning (ROL): `ROLHC`
 - [x] Edge directions
   - [x] Learning v-structures and Meek's rules, for the completed partially directed acyclic graph (CPDAG)
   - [x] FCI's rules, for the partial ancestral graph (PAG) if there are latent variables

Which one should you use? Start with RSL-D, which is the default. If there may be latent variables, i.e., common causes that are not in your data, use L-MARVEL. It needs many samples, better 100 or more per variable. The others are there if you want to compare.

# Installation
Requires at least Julia 1.10
```julia
julia> ]add RecursiveCausalDiscovery
```
Version 0.3 is not registered yet, so this still installs version 0.2. To get the new version already, use
```julia
julia> ]add https://github.com/sepehr78/RecursiveCausalDiscovery.jl
```

# How to use
You need two things: a CI test with your data, and an algorithm.

| Your data | CI test |
| --- | --- |
| Numbers with linear relations | `FisherZ(data)` |
| Categories | `ChiSquare(data)` or `GTest(data)` |
| Anything else | `CustomTest(f, data)` with your own function `f(x, y, given, data)` |

`data` is a matrix or any table, e.g., a `DataFrame`, with one column per variable and one row per sample.

## Simple example
In this example, a csv file named `data.csv` is loaded, and the RSL-D algorithm is used to learn the CPDAG. The conditional independence test is based on the Fisher's Z-test.

```julia
using RecursiveCausalDiscovery
using CSV

# load data (columns are variables and rows are samples)
data = CSV.File("data.csv")

# use a Gaussian conditional independence test
test = FisherZ(data; significance_level = 0.01)

# learn the oriented causal graph using RSL-D
cpdag = learn_cpdag(test, RSLD())
```

This prints all edges with the names of your columns. `-->` is a direct cause, and `---` is an edge whose direction cannot be learned from the data. The result is a graph for [Graphs.jl](https://github.com/JuliaGraphs/Graphs.jl), and `edge_table(cpdag)` returns the edges as a table.

If you only need the edges without directions, use `learn_skeleton(test)`.

See the [examples/rsl_example_w_data.jl](examples/rsl_example_w_data.jl) for a complete example.

## Latent variables
L-MARVEL learns a PAG. There, `-->` is a direct or indirect cause, `<->` means that two variables have a latent common cause, and `o` means that the data cannot tell if there is an arrowhead:

```julia
pag = learn_pag(test, LMARVEL())
```

## Generating random data from DAG and learning from it
You can generate a random DAG using the [Erdos-Renyi model](https://en.wikipedia.org/wiki/Erd%C5%91s%E2%80%93R%C3%A9nyi_model), generate random Gaussian data from it, and check how much of it is learned:

```julia
dag = random_dag(50, 0.05)  # 50 variables, and each edge exists with probability 0.05
data = random_gaussian_data(dag, 1000)
cpdag = learn_cpdag(FisherZ(data))
f1_score(CPDAG(dag), cpdag)
```

See the [examples/rsl_example_wo_data.jl](examples/rsl_example_wo_data.jl) for an example with all algorithms.

## What else it can do
The [documentation](https://sepehr78.github.io/RecursiveCausalDiscovery.jl/) shows how to use your own CI test, missing values, and what you already know about the graph, and how to check how stable each edge is.

# Citation
If you do use this package, please cite our [work](https://arxiv.org/abs/2403.09300).

```bibtex
@article{JMLR:v26:24-0384,
  author  = {Ehsan Mokhtarian and Sepehr Elahi and Sina Akbari and Negar Kiyavash},
  title   = {Recursive Causal Discovery},
  journal = {Journal of Machine Learning Research},
  year    = {2025},
  volume  = {26},
  number  = {61},
  pages   = {1--65},
  url     = {http://jmlr.org/papers/v26/24-0384.html}
}
```

# Acknowledgement
Thanks to [Felix Wechsler](https://github.com/roflmaostc) for helping me with Julia and pushing me to implement RCD in Julia.
