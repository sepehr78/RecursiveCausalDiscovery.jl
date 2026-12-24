# RecursiveCausalDiscovery.jl

This package learns a causal graph from observational data: which variables are connected by an edge, and the directions
of the edges as far as the data can determine them. It implements the algorithms of our paper
[*Recursive Causal Discovery*](https://www.jmlr.org/papers/v26/24-0384.html) (JMLR 2025).

The algorithms find a variable that can be removed without changing the rest of the graph, learn its neighbors, remove
it, and repeat this with the remaining variables. The problem gets smaller with every step, so they need fewer
conditional independence (CI) tests, with fewer given variables.

## Install

You need Julia 1.10 or newer.

```julia
julia> ]add RecursiveCausalDiscovery
```

Version 0.3 is not registered yet, so this still installs version 0.2. To get the new version already, use

```julia
julia> ]add https://github.com/sepehr78/RecursiveCausalDiscovery.jl
```

## First example

The data are a matrix or any table, for example a `DataFrame`, with one column per variable and one row per sample. Here
is a small table with made-up data, in which age affects exercise, and exercise and calories affect weight:

```@example first
using RecursiveCausalDiscovery, Random

rng = Xoshiro(0)
age = randn(rng, 1000)
calories = randn(rng, 1000)
exercise = randn(rng, 1000) - age
weight = randn(rng, 1000) + calories - exercise
data = (; age, calories, exercise, weight)

cpdag = learn_cpdag(FisherZ(data))
```

- `exercise --> weight`: exercise is a direct cause of weight.
- `age --- exercise`: one is a direct cause of the other, but the data fit both directions. You need
  [other knowledge](@ref "Use what you already know") to decide.

The result is a graph for [Graphs.jl](https://juliagraphs.org/Graphs.jl/stable/), in which vertex `i` is the variable in
column `i`. An edge without a direction is stored as two edges, one in each direction. `edge_table(cpdag)` returns all
edges as a table, and `learn_skeleton` only learns the edges, without directions:

```@example first
learn_skeleton(FisherZ(data))
```

## Which CI test?

The algorithms ask many times: are X and Y independent given Z? The CI test answers this from the data, so it has to
suit them.

| Data | Test |
| --- | --- |
| Numbers with linear relations | [`FisherZ`](@ref) |
| Categories | [`ChiSquare`](@ref) or [`GTest`](@ref) |
| Curved relations, or numbers and categories together | your own test as a [`CustomTest`](@ref). Our [Python package](https://github.com/ban-epfl/rcd) has one for this. |

The tests of this package have a `significance_level`, which is 0.01 by default. With a smaller level, you get fewer false edges, but
miss more of the true ones.

## Which algorithm?

You only need two:

| Algorithm | When | Good to know |
| --- | --- | --- |
| [`RSLD()`](@ref RSLD) | If you do not know what to use, start here. It is the default. | It assumes that there are no latent variables and no diamonds. If there are, it can find extra edges and wrong directions. |
| [`LMARVEL()`](@ref LMARVEL) | If there may be latent variables | Use it with `learn_pag`. It is slower, and needs many samples, better 100 or more per variable. |

A latent variable is a common cause that is not in the data. A diamond consists of two non-adjacent causes of the same
variable, and a third cause that is adjacent to both.

The other algorithms of the paper are [`RSLW`](@ref), [`MARVEL`](@ref) and [`ROLHC`](@ref). All of them are used in the
same way, for example `learn_cpdag(FisherZ(data), MARVEL())`.

## What it cannot do

- **The rows have to be independent samples.** For time series or repeated measurements, no test in this package is
  valid.
- **Latent common causes** can lead to wrong edges and directions, except with [`LMARVEL`](@ref).
- **Cycles and selection bias** are not allowed. If X and Y influence each other, or if the rows were selected by a
  variable that depends on both, the result can be wrong.
- **The data cannot determine all directions,** even with an infinite number of samples.
- **CI tests make mistakes,** above all with few samples or weak effects. Take the result as a hypothesis, not as a
  proof.
