# Guide

## Prepare the data

For [`FisherZ`](@ref), all columns have to be numbers. They count as amounts, so do not use it if your numbers are codes
for categories. The values can also be `missing`. If they are `NaN`, replace them first. This works for a matrix and for
a `DataFrame`:

```@example guide
using RecursiveCausalDiscovery, Random

x = randn(Xoshiro(0), 500, 3)
x[1, 1] = NaN

x = ifelse.(isequal.(x, NaN), missing, x)
learn_skeleton(FisherZ(x))
```

For [`ChiSquare`](@ref) and [`GTest`](@ref), the values can be anything with at most 256 different values per column.
More categories need more samples. Values cannot be missing here, but you can make `"unknown"` a category of its own with
`coalesce.(data, "unknown")`.

## Latent variables

If common causes of your variables may not be in the data, learn a PAG with [`LMARVEL`](@ref). In this example, we know
the true graph, and leave out variable 5, which is a cause of 2 and 3:

```@example guide
using Graphs

dag = SimpleDiGraph(5)
add_edge!(dag, 1, 2)
add_edge!(dag, 4, 3)
add_edge!(dag, 5, 2)
add_edge!(dag, 5, 3)
data = random_gaussian_data(Xoshiro(0), dag, 5000)

pag = learn_pag(FisherZ(data[:, 1:4]))
```

Each end of an edge has one of three marks:

- `a --> b`: `a` is a direct or indirect cause of `b`.
- `a <-> b`: neither is a cause of the other. They have a latent common cause.
- `o` means that the data cannot tell. For example, `a o-> b` can be either of the above.

## Use what you already know

With [`BackgroundKnowledge`](@ref), you can say in which order things happened, and which edges must or cannot exist. It
determines the directions of more edges:

```@example guide
rng = Xoshiro(0)
age = randn(rng, 1000)
calories = randn(rng, 1000)
exercise = randn(rng, 1000) - age
weight = randn(rng, 1000) + calories - exercise
data = (; age, calories, exercise, weight)

# nothing here can be a cause of age
knowledge = BackgroundKnowledge(time_order = [[:age], [:calories, :exercise, :weight]])
learn_cpdag(FisherZ(data); knowledge)
```

Edges are written as pairs, for example `required = [:exercise => :weight]` or `forbidden = [:weight => :exercise]`. For
a matrix, use the column numbers instead of the names.

## How stable is each edge?

[`link_stability`](@ref) learns the graph again from many random parts of the data. An edge that is found every time does
not depend on a few samples. It can still be wrong, for example if the CI test does not suit the data.

```@example guide
rows = link_stability(data; rng = Xoshiro(1)) do part
    learn_cpdag(FisherZ(part))
end
first(rows)
```

The result is a table, so you can write `DataFrame(rows)`. It is faster if you start Julia with several threads, for
example `julia -t 4`.

## Your own CI test

Any function can be a CI test. It gets the column numbers `x` and `y`, a vector `given` with the column numbers of the
other variables, and the data as a matrix, and returns whether `x` and `y` are independent. This one is Fisher's z-test
with ranks instead of the values:

```@example guide
using LinearAlgebra, Statistics

function rank_test(x, y, given, data)
    ranks = mapslices(column -> invperm(sortperm(column)), data[:, [x; y; given]]; dims = 1)
    precision = inv(cor(ranks))
    r = -precision[1, 2] / sqrt(precision[1, 1] * precision[2, 2])
    return abs(atanh(r)) * sqrt(size(data, 1) - length(given) - 3) < 2.576  # level 0.01
end

learn_cpdag(CustomTest(rank_test, data))
```

The algorithms first need the Markov boundary of every variable. Your test is also used for this, given all other
variables, and with many variables it then misses a lot. In this case, use another test to find them:

```@example guide
learn_cpdag(CustomTest(rank_test, data); boundaries = markov_boundaries(FisherZ(data)))
```

If your test can do some work ahead of time, or can answer some of the questions faster, make it a subtype of
[`CITest`](@ref). You need two methods:

```@example guide
using Tables

struct RankTest{L} <: CITest
    fisher_z::FisherZ{L}
end

function RankTest(data::AbstractMatrix)
    return RankTest(FisherZ(mapslices(column -> invperm(sortperm(column)), data; dims = 1)))
end

Base.names(test::RankTest) = names(test.fisher_z)

function RecursiveCausalDiscovery.isindependent(test::RankTest, x::Integer, y::Integer, given)
    return isindependent(test.fisher_z, x, y, given)
end

learn_cpdag(RankTest(Tables.matrix(data)))
```

## Compare with a known graph

To see what an algorithm can do at best, let it read the answers from a true graph with [`DSeparation`](@ref):

```@example guide
dag = random_dag(Xoshiro(3), 20, 0.1)
learn_cpdag(DSeparation(dag), MARVEL()) == CPDAG(dag)
```

`CPDAG(dag)` is the best that can be learned from any data of this graph. So compare a learned CPDAG with it, and not
with the DAG:

```@example guide
data = random_gaussian_data(Xoshiro(4), dag, 1000)
f1_score(CPDAG(dag), learn_cpdag(FisherZ(data)))
```

If only some variables are observed, `PAG(MAG(dag, observed))` is the best that can be learned.
