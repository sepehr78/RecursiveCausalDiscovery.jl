# Reference

```@index
```

## Learn a graph

```@docs
learn_skeleton
learn_cpdag
learn_pag
```

## Algorithms

```@docs
RSLD
RSLW
MARVEL
LMARVEL
ROLHC
```

## CI tests

```@docs
FisherZ
ChiSquare
GTest
CustomTest
DSeparation
isindependent
markov_boundaries
```

## Graphs

```@docs
RecursiveCausalDiscovery.CausalGraph
Skeleton
CPDAG
MAG
PAG
names(::RecursiveCausalDiscovery.CausalGraph)
edge_table
edge_mark
```

## Knowledge and stability

```@docs
BackgroundKnowledge
link_stability
```

## Random graphs and data

```@docs
random_dag
random_gaussian_data
f1_score
```

## Make your own CI test faster

A new subtype of [`CITest`](@ref) works with two methods. It can also have its own methods for the other functions here.

```@docs
CITest
RecursiveCausalDiscovery.any_independent
RecursiveCausalDiscovery.find_coparents
RecursiveCausalDiscovery.find_separating_set
RecursiveCausalDiscovery.always_finds_smallest
RecursiveCausalDiscovery.markov_boundary
RecursiveCausalDiscovery.updates_by_search
```

## Names of version 0.2

These still work, but are deprecated.

```@docs
rsld
fisher_z
gen_er_dag_adj_mat
gen_gaussian_data
```
