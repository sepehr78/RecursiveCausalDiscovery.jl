"""
    FisherZ(data; significance_level = 0.01)

Fisher's z-test of zero partial correlation, for numbers with linear relations.

`data` is a matrix or a table with one column per variable and one row per sample. The rows
have to be independent samples. The test is made for data with a joint Gaussian
distribution. It can miss relations like a U-shape, and if the relations with the given
variables are curves, it finds dependencies that do not exist.

Values can be `missing`. The correlations are then estimated from all values that are there.
This assumes that whether a value is missing may depend on the values that are there, but
not on the missing value itself. There have to be more rows than variables, better several
times as many.

With fewer samples than variables, the algorithms also work, but they miss many edges of
dense graphs.

# Examples
```jldoctest
julia> using RecursiveCausalDiscovery, Random

julia> x = randn(Xoshiro(0), 1000, 3);

julia> x[:, 2] += x[:, 1];  # 1 → 2 → 3

julia> x[:, 3] += x[:, 2];

julia> isindependent(FisherZ(x), 1, 3, [2])
true
```
"""
struct FisherZ{L} <: CITest
    names::Vector{L}
    correlations::Matrix{Float64}
    num_samples::Int
    """
    Entry `k + 1` is the largest absolute partial correlation given `k` variables that
    counts as independent.
    """
    critical::Vector{Float64}
    search::BoundarySearch
end

function FisherZ(data; significance_level = 0.01)
    check_level(significance_level)
    columns, names = columns_and_names(data)
    columns = map(convert_numbers, columns, names)
    isconstant = allequal.(skipmissing.(columns))
    warn_about_constant_columns(names[isconstant])

    # a constant column has a correlation of 0 with all others
    n = length(names)
    correlations = Matrix{Float64}(I, n, n)
    varying = findall(!, isconstant)
    matrix = reduce(hcat, columns)[:, varying]
    num_samples = size(matrix, 1)
    if any(ismissing, matrix)
        num_samples = min(num_samples, count_common_rows(matrix, names[varying]))
        correlations[varying, varying] = estimate_correlations(matrix)
    else
        correlations[varying, varying] = cor(convert(Matrix{Float64}, matrix))
    end

    critical = fisher_critical.(num_samples, 0:(n - 1), Float64(significance_level))
    return FisherZ(names, correlations, num_samples, critical,
        BoundarySearch(correlations, num_samples))
end

function check_level(significance_level)
    0 < significance_level < 1 && return nothing
    throw(ArgumentError(
        "The significance level must be between 0 and 1, got $significance_level."))
end

"Return a column as `Float64`s, without changing missing values."
function convert_numbers(column, name)
    all(value -> value isa Union{Missing, Real}, column) || throw(ArgumentError(
        "Column $(repr(name)) does not consist of numbers, which FisherZ needs."))
    all(isfinite, skipmissing(column)) || throw(ArgumentError(
        "Column $(repr(name)) has NaN or infinite values. \
        Use `missing` for a missing value."))
    # adding 0.0 turns -0.0 into 0.0
    return [ismissing(value) ? missing : Float64(value) + 0.0 for value in column]
end

function warn_about_constant_columns(names)
    isempty(names) && return nothing
    # link_stability may find the same columns many times
    @warn "No edges can be learned for columns with the same value in all rows: \
        $(join(names, ", "))" maxlog=1 _id=hash(names)
    return nothing
end

"""
    fisher_critical(num_samples, num_given, significance_level)

Return the smallest absolute partial correlation given `num_given` variables that Fisher's
z-test rejects.
"""
function fisher_critical(num_samples, num_given, significance_level)
    normal_quantile = sqrt(2) * erfcinv(significance_level)
    return tanh(normal_quantile / sqrt(max(num_samples - num_given - 3, 1)))
end

Base.names(test::FisherZ) = test.names

function isindependent(test::FisherZ, x::Integer, y::Integer, given)
    variables = [given; x; y]
    k = length(given)
    inverse = test.correlations[variables, variables]
    if !invert!(inverse)
        # Some variables are almost linearly dependent. The pseudoinverse still gives an
        # answer.
        inverse = pinv(test.correlations[variables, variables]; rtol = 1e-15)
    end
    return isweak(inverse, k + 1, k + 2, test.critical[k + 1])
end

function any_independent(test::FisherZ, variables, given)
    length(variables) < 2 && return false
    all_variables = [variables; given]
    inverse = test.correlations[all_variables, all_variables]
    invert!(inverse) || return @invoke any_independent(test::CITest, variables, given)
    critical = test.critical[length(all_variables) - 1]
    for i in eachindex(variables), j in 1:(i - 1)

        isweak(inverse, i, j, critical) && return true
    end
    return false
end

function find_coparents(test::FisherZ, x, boundary, num_left_out)
    num_left_out < length(boundary) || return Dict{Int, Vector{Int}}()
    variables = [x; boundary]
    inverse = test.correlations[variables, variables]
    invert!(inverse) ||
        return @invoke find_coparents(test::CITest, x, boundary, num_left_out)
    critical = test.critical[length(boundary) - num_left_out]
    found = find_coparents!(
        Dict{Int, Vector{Int}}(), inverse, Int[], num_left_out, critical)
    without_both(y, left_out) = without(boundary, variables[y], variables[left_out]...)
    return Dict(variables[y] => without_both(y, left_out) for (y, left_out) in found)
end

function find_separating_set(
        test::FisherZ, x, y, candidates, given = Int[]; smallest = false)
    variables = [x; y; candidates; given]
    n = length(candidates) + 2
    swept = test.correlations[variables, variables]
    slow_search() = @invoke find_separating_set(
        test::CITest, x, y, candidates, given; smallest)

    all(k -> sweep!(swept, k, MIN_VARIANCE), (n + 1):length(variables)) ||
        return slow_search()
    covariance = swept[1:n, 1:n]
    critical = test.critical[(length(given) + 1):(length(given) + n - 1)]

    # most searches end with no or one candidate, and do not need the inverse
    pair = PairCovariance(covariance)
    isdegenerate(pair) && return slow_search()
    isweak(pair, critical[1]) && return Int[]
    for i in eachindex(candidates)
        with_candidate = eliminate(pair, covariance, i)
        if covariance[i + 2, i + 2] < MIN_VARIANCE || isdegenerate(with_candidate)
            return slow_search()
        end
        isweak(with_candidate, critical[2]) && return [candidates[i]]
    end

    if !all(k -> sweep!(swept, k, MIN_VARIANCE), 1:n) ||
       any(k -> -swept[k, k] >= 1 / MIN_VARIANCE, axes(swept, 1))
        return slow_search()
    end
    root = SearchNode(Int[], collect(eachindex(candidates)), covariance, -swept[1:n, 1:n])
    search = SeparatingSetSearch(critical)
    found = smallest ? find_smallest(search, root) : find_any(search, root)
    return found === nothing ? nothing : candidates[sort(found)]
end

always_finds_smallest(::FisherZ) = false

function markov_boundaries(test::FisherZ)
    check_num_samples(test)
    return search_all_boundaries(test.search, test.num_samples)
end

# The significance levels are those of `markov_boundaries`, so they depend on the number of
# all variables. Otherwise the tests would get less and less strict as variables are
# removed.
function markov_boundary(test::FisherZ, x, candidates)
    check_num_samples(test)
    if test.num_samples > num_variables(test) + 1
        return search_one_boundary(test.search, x, candidates)
    end
    no_searches = [KnownSearch[] for _ in 1:num_variables(test)]
    return search_from_both_sides(test.search, x, candidates, no_searches)
end

function check_num_samples(test::FisherZ)
    test.num_samples >= 5 && return nothing
    throw(ArgumentError("FisherZ needs at least 5 samples to find Markov boundaries, \
        got $(test.num_samples)."))
end

function updates_by_search(test::FisherZ)
    test.num_samples >= MIN_SAMPLES_PER_VARIABLE * num_variables(test)
end
