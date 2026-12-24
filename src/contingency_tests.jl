"""
The part of a [`ContingencyTest`](@ref) that does the tests.
"""
struct TableTest{S} <: CITest
    statistic::S
    data::CategoricalData
    significance_level::Float64
end

Base.names(test::TableTest) = eachindex(test.data.codes)

function isindependent(test::TableTest, x::Integer, y::Integer, given)
    (; statistic, degrees_of_freedom) = score(
        test.statistic, test.data, x, y, Strata(test.data, given))
    degrees_of_freedom == 0 && return true
    p_value = last(gamma_inc(degrees_of_freedom / 2, max(statistic, 0.0) / 2))
    return p_value >= test.significance_level
end

"""
    ContingencyTest{S} <: CITest

A CI test for categories, which compares the observed counts with those expected under
independence: [`ChiSquare`](@ref) or [`GTest`](@ref).
"""
struct ContingencyTest{S, L} <: CITest
    names::Vector{L}
    tests::TableTest{S}
    search::CategoricalBoundarySearch
end

function ContingencyTest{S}(data; significance_level = 0.01) where {S}
    check_level(significance_level)
    columns, names = columns_and_names(data)
    categorical_data = CategoricalData(columns, names)
    warn_about_constant_columns(names[categorical_data.num_values .== 1])
    tests = TableTest(S(), categorical_data, Float64(significance_level))
    search = CategoricalBoundarySearch(categorical_data)
    return ContingencyTest{S, eltype(names)}(names, tests, search)
end

"""
    ChiSquare(data; significance_level = 0.01)

Pearson's chi-squared test of conditional independence, for categories.

`data` is a matrix or a table with one column per variable and one row per sample. The
values can be anything, for example numbers, strings or `true` and `false`, but there can be
at most 256 different ones in a column. They have no order.

The samples are divided by their values of the given variables, and the test needs enough of
them in each part. With more given variables it misses more and more dependencies.

# Examples
```jldoctest
julia> using RecursiveCausalDiscovery

julia> rain = repeat(["no", "yes"], 100);

julia> sprinkler = repeat(["off", "off", "on", "on"], 50);

julia> wet = @. rain == "yes" || sprinkler == "on";

julia> learn_cpdag(ChiSquare((; rain, sprinkler, wet)))
CPDAG with 3 variables and 2 edges:
  rain --> wet
  sprinkler --> wet
```
"""
const ChiSquare = ContingencyTest{Pearson}

"""
    GTest(data; significance_level = 0.01)

The G-test of conditional independence, for categories. It is a likelihood ratio test, and
used like [`ChiSquare`](@ref).
"""
const GTest = ContingencyTest{LikelihoodRatio}

name_of_test(::ChiSquare) = :ChiSquare
name_of_test(::GTest) = :GTest

Base.names(test::ContingencyTest) = test.names

function isindependent(test::ContingencyTest, x::Integer, y::Integer, given)
    return isindependent(test.tests, x, y, given)
end

# The other questions are about a few variables at a time. Their values often have far fewer
# combinations than there are samples, so we merge the equal rows first.
function restrict((; statistic, data, significance_level)::TableTest, variables)
    return TableTest(statistic, merge_equal_rows(data, variables), significance_level)
end

function any_independent(test::ContingencyTest, variables, given)
    restricted = restrict(test.tests, [variables; given])
    n = length(variables)
    return any_independent(restricted, 1:n, (n + 1):(n + length(given)))
end

function find_coparents(test::ContingencyTest, x, boundary, num_left_out)
    # `x` comes last, so the variables of the boundary keep their numbers
    restricted = restrict(test.tests, [boundary; x])
    k = length(boundary)
    found = find_coparents(restricted, k + 1, 1:k, num_left_out)
    return Dict(boundary[y] => boundary[given] for (y, given) in found)
end

function find_separating_set(
        test::ContingencyTest, x, y, candidates, given = Int[]; smallest = false)
    isindependent(test, x, y, given) && return Int[]  # often this is enough
    n = length(candidates)
    restricted = restrict(test.tests, [candidates; given; x; y])
    k = n + length(given)
    found = find_separating_set(restricted, k + 1, k + 2, 1:n, (n + 1):k)
    return found === nothing ? nothing : candidates[found]
end

markov_boundaries(test::ContingencyTest) = search_all_boundaries(test.search)
function markov_boundary(test::ContingencyTest, x, candidates)
    search_one_boundary(test.search, x, candidates)
end
updates_by_search(::ContingencyTest) = true
