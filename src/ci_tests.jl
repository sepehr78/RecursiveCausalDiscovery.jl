"""
    CITest

A conditional independence (CI) test together with its data, or anything else that can
answer if two variables are independent given others.

The algorithms never look at the data. They only ask a `CITest`, for example
[`FisherZ`](@ref) for numbers with linear relations, or [`ChiSquare`](@ref) for categories.
[`CustomTest`](@ref) turns any function into a `CITest`, and [`DSeparation`](@ref) reads the
answers from a known graph.

# Implementation

A subtype of `CITest` needs two methods:

| Method | Returns |
| --- | --- |
| `isindependent(test, x, y, given::Vector{Int})` | whether the variables `x` and `y` are independent given the others |
| `names(test)` | a vector with the names of all variables |

Variables are numbers from 1 on. The algorithms also ask other questions, which by default
are answered with many calls of `isindependent`. If your test can answer them faster or
better, add methods for these functions, too: [`any_independent`](@ref),
[`find_coparents`](@ref), [`find_separating_set`](@ref), [`markov_boundaries`](@ref),
[`markov_boundary`](@ref) and [`updates_by_search`](@ref). They are not exported.
"""
abstract type CITest end

"""
    isindependent(test::CITest, x::Integer, y::Integer, given)

Return whether the variables `x` and `y` are independent given the variables in the vector
`given`.

# Examples
```jldoctest
julia> using RecursiveCausalDiscovery, Graphs

julia> test = DSeparation(path_digraph(3));  # 1 → 2 → 3

julia> isindependent(test, 1, 3, [2])
true

julia> isindependent(test, 1, 3, Int[])
false
```
"""
function isindependent end

num_variables(test::CITest) = length(names(test))

# by default, Julia would print all the data
function Base.show(io::IO, test::CITest)
    print(io, name_of_test(test), " with ", num_variables(test), " variables")
end

name_of_test(test::CITest) = nameof(typeof(test))

"""
    any_independent(test::CITest, variables, given)

Return whether any two of the `variables` are independent given `given` and all other
`variables`.
"""
function any_independent(test::CITest, variables, given)
    return any(combinations(variables, 2)) do (x, y)
        isindependent(test, x, y, [without(variables, x, y); given])
    end
end

"""
    find_coparents(test::CITest, x, boundary, num_left_out)

Find the variables in the Markov boundary of `x` that are only there because of common
children.

A variable `y` is a co-parent if it is independent of `x` given the rest of the `boundary`,
except for some `num_left_out` variables. Return a `Dict` from each co-parent to the first
set that separates it from `x`.
"""
function find_coparents(test::CITest, x, boundary, num_left_out)
    separating_sets = Dict{Int, Vector{Int}}()
    for left_out in combinations(boundary, num_left_out)
        others = setdiff(boundary, left_out)
        for y in others
            haskey(separating_sets, y) && continue
            given = without(others, y)
            isindependent(test, x, y, given) && (separating_sets[y] = given)
        end
    end
    return separating_sets
end

"""
    find_separating_set(test::CITest, x, y, candidates, given = Int[]; smallest = false)

Return a subset of `candidates` that separates `x` and `y` together with `given`, or
`nothing` if there is none.

If `smallest` is `true`, it has to be the first of the smallest ones, in the order of
`combinations`. Otherwise it can be any, which can be much faster to find. The default
method always returns the first of the smallest ones. If yours does not, add a method for
[`always_finds_smallest`](@ref), too.
"""
function find_separating_set(
        test::CITest, x, y, candidates, given = Int[]; smallest = false)
    for size in 0:length(candidates), subset in combinations(candidates, size)

        isindependent(test, x, y, [subset; given]) && return subset
    end
    return nothing
end

"""
    always_finds_smallest(test::CITest)

Return whether [`find_separating_set`](@ref) returns the first of the smallest sets even if
this is not asked for. The default is `true`.
"""
always_finds_smallest(::CITest) = true

"""
    markov_boundaries(test::CITest)

Return the Markov boundary of every variable, as a vector of sorted vectors.

The Markov boundary is the smallest set of variables that makes a variable independent of
all others: its direct causes and effects, and the other direct causes of its effects.

This method tests every pair of variables given all others. That is right for any test that
makes no mistakes, but most tests are weak given many variables. [`FisherZ`](@ref),
[`ChiSquare`](@ref) and [`GTest`](@ref) have better methods.
"""
function markov_boundaries(test::CITest)
    n = num_variables(test)
    boundaries = [Int[] for _ in 1:n]
    for x in 1:n, y in (x + 1):n

        if !isindependent(test, x, y, without(1:n, x, y))
            push!(boundaries[x], y)
            push!(boundaries[y], x)
        end
    end
    return boundaries
end

"""
    markov_boundary(test::CITest, x, candidates)

Return the Markov boundary of `x` when only `candidates` exist besides it, as a sorted
vector.
"""
function markov_boundary(test::CITest, x, candidates)
    return [y for y in candidates if !isindependent(test, x, y, without(candidates, y))]
end

"""
    updates_by_search(test::CITest)

Return whether to update Markov boundaries with [`markov_boundary`](@ref) after a variable
was removed. Otherwise they are updated with `isindependent`, as in the paper. The default
is `false`.
"""
updates_by_search(::CITest) = false

"""
    CustomTest(f, data)

Use the function `f(x, y, given, data)` as a CI test. It returns whether the columns `x` and
`y` of the matrix `data` are independent given the columns in the vector `given`.

`data` is a matrix or a table with one column per variable. For a table, `f` gets a matrix,
too.

By default, the Markov boundaries are found by testing each pair of variables given all
others with `f`. Many tests miss dependencies then, unless there are only a few variables.
If another test is better at this, pass its result to the algorithm, for example
`learn_cpdag(test; boundaries = markov_boundaries(FisherZ(data)))`.

# Examples
```jldoctest
julia> using RecursiveCausalDiscovery, Statistics

julia> data = [0 0 1; 0 1 0; 1 0 0; 1 1 1];

julia> test = CustomTest(data) do x, y, given, data
           isempty(given) && cor(data[:, x], data[:, y]) == 0
       end;

julia> isindependent(test, 1, 2, Int[])
true
```
"""
struct CustomTest{F, D <: AbstractMatrix, L} <: CITest
    f::F
    data::D
    names::Vector{L}
end

function CustomTest(f, data)
    _, names = columns_and_names(data)
    return CustomTest(f, data isa AbstractMatrix ? data : Tables.matrix(data), names)
end

Base.names(test::CustomTest) = test.names

function isindependent(test::CustomTest, x::Integer, y::Integer, given)
    return test.f(x, y, given, test.data)::Bool
end

"""
    columns_and_names(data)

Return a vector with the columns of a matrix or table, and their names.
"""
function columns_and_names(data::AbstractMatrix)
    Base.require_one_based_indexing(data)
    return collect(eachcol(data)), collect(axes(data, 2))
end

function columns_and_names(data)
    Tables.istable(data) ||
        throw(ArgumentError("The data must be a matrix or a table, got a $(typeof(data))."))
    table = Tables.columns(data)
    names = collect(Symbol, Tables.columnnames(table))
    return [Tables.getcolumn(table, name) for name in names], names
end
