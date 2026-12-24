"""
Categorical data. Row `i` stands for `weights[i]` equal samples.
"""
struct CategoricalData
    "For each variable, the number of the value in each row, from 0 on."
    codes::Vector{Vector{UInt8}}
    num_values::Vector{Int}
    weights::Vector{Int}
end

function CategoricalData(columns, names)
    codes = map(number_categories, columns, names)
    num_values = [Int(maximum(numbers; init = 0x00)) + 1 for numbers in codes]
    return CategoricalData(codes, num_values, ones(Int, length(first(codes))))
end

"Number the different values of a column from 0 on."
function number_categories(column, name)
    any(value -> ismissing(value) || isequal(value, NaN), column) &&
        throw(ArgumentError("Column $(repr(name)) has missing values, \
            which only FisherZ can handle. Remove these rows."))
    numbers = Dict{eltype(column), Int}()
    codes = [get!(numbers, category(value), length(numbers)) for value in column]
    length(numbers) <= 256 || throw(ArgumentError(
        "Column $(repr(name)) has $(length(numbers)) different values. \
        Categorical data can have at most 256."))
    return convert(Vector{UInt8}, codes)
end

category(value) = value
category(value::AbstractFloat) = value + zero(value)  # -0.0 is the same as 0.0

"""
The rows of categorical data, divided by their values of some variables.
"""
struct Strata
    "The number of the stratum of each row, from 1 on."
    of_row::Vector{Int}
    "No stratum has a larger number than this. Some can be empty."
    num::Int
end

function Strata(data::CategoricalData, given)
    of_row = ones(Int, length(data.weights))
    num = 1
    for v in given
        codes, num_values = data.codes[v], data.num_values[v]
        @. of_row = (of_row - 1) * num_values + codes + 1
        num *= num_values
        if num > length(of_row)
            num = renumber!(of_row, num)
        end
    end
    return Strata(of_row, num)
end

"""
    renumber!(numbers, largest)

Replace the different `numbers`, which are at most `largest`, by 1, 2, … in the order in
which they occur. Return how many there are.
"""
function renumber!(numbers, largest)
    # a vector is faster than a dictionary, but could be too long
    largest <= 16 * length(numbers) && return renumber_with!(numbers, zeros(Int, largest))
    return renumber_with!(numbers, Dict{Int, Int}())
end

function renumber_with!(numbers, new_numbers)
    num = 0
    for (i, number) in enumerate(numbers)
        new_number = get(new_numbers, number, 0)
        if new_number == 0
            num += 1
            new_numbers[number] = new_number = num
        end
        numbers[i] = new_number
    end
    return num
end

"""
    merge_equal_rows(data, variables)

Return data with only these variables, in which all rows are different. They are often much
smaller, and all tests give the same results.
"""
function merge_equal_rows(data::CategoricalData, variables)
    (; of_row, num) = Strata(data, variables)
    num = renumber!(of_row, num)
    weights = zeros(Int, num)
    first_rows = Int[]
    for (row, stratum) in enumerate(of_row)
        weights[stratum] == 0 && push!(first_rows, row)
        weights[stratum] += data.weights[row]
    end
    codes = [data.codes[v][first_rows] for v in variables]
    return CategoricalData(codes, data.num_values[variables], weights)
end

"""
The test statistic of Pearson's chi-squared test.
"""
struct Pearson end

"""
The test statistic of the G-test, which is twice the log-likelihood ratio.
"""
struct LikelihoodRatio end

# what one cell of a contingency table adds to the statistic
@inline cell_statistic(::Pearson, observed, expected) = abs2(observed - expected) / expected
@inline function cell_statistic(::LikelihoodRatio, observed, expected)
    return iszero(observed) ? 0.0 : 2 * observed * log(observed / expected)
end

struct Score
    statistic::Float64
    degrees_of_freedom::Int
end

function Base.:+(a::Score, b::Score)
    Score(a.statistic + b.statistic, a.degrees_of_freedom + b.degrees_of_freedom)
end

"""
    score(statistic, data, x, y, strata)

Return the sum of the statistics, and of the degrees of freedom, of the contingency tables
of `x` and `y` in all strata.
"""
function score(statistic, data::CategoricalData, x, y, strata::Strata)
    num_x, num_y, num_rows = data.num_values[x], data.num_values[y], length(data.weights)
    if num_x * num_y * strata.num <= 8 * max(num_rows, 512)
        counts = zeros(Int, num_y, num_x, strata.num)
        for row in 1:num_rows
            count_row!(counts, data, x, y, row, strata.of_row[row])
        end
        return score(statistic, counts)
    end
    # that array would be huge and almost empty, so go through the strata one by one
    return score_each_stratum(statistic, data, x, y, strata)
end

@inline function count_row!(counts, data, x, y, row, stratum)
    @inbounds begin
        i, j = data.codes[x][row] + 1, data.codes[y][row] + 1
        counts[j, i, stratum] += data.weights[row]
    end
    return counts
end

function score_each_stratum(statistic, data::CategoricalData, x, y, (; of_row)::Strata)
    counts = zeros(Int, data.num_values[y], data.num_values[x], 1)
    total = Score(0.0, 0)
    rows = sortperm(of_row)
    start = 1
    while start <= length(rows)
        stop = start
        while stop < length(rows) && of_row[rows[stop + 1]] == of_row[rows[start]]
            stop += 1
        end
        if stop > start  # a single row has no degrees of freedom
            fill!(counts, 0)
            for i in start:stop
                count_row!(counts, data, x, y, rows[i], 1)
            end
            total += score(statistic, counts)
        end
        start = stop + 1
    end
    return total
end

"""
    score(statistic, counts)

Return the same for the numbers of samples `counts[y, x, stratum]`.
"""
function score(statistic, counts::Array{Int, 3})
    x_counts, y_counts = zeros(Int, size(counts, 2)), zeros(Int, size(counts, 1))
    total = Score(0.0, 0)
    @inbounds for stratum in axes(counts, 3)
        fill!(x_counts, 0)
        fill!(y_counts, 0)
        for i in eachindex(x_counts), j in eachindex(y_counts)

            x_counts[i] += counts[j, i, stratum]
            y_counts[j] += counts[j, i, stratum]
        end
        # values that do not occur do not count for the degrees of freedom
        num_x, num_y = count(>(0), x_counts), count(>(0), y_counts)
        min(num_x, num_y) > 1 || continue
        num_samples = sum(x_counts)
        value = 0.0
        for i in eachindex(x_counts), j in eachindex(y_counts)

            if x_counts[i] > 0 && y_counts[j] > 0
                expected = x_counts[i] / num_samples * y_counts[j]
                value += cell_statistic(statistic, counts[j, i, stratum], expected)
            end
        end
        total += Score(value, (num_x - 1) * (num_y - 1))
    end
    return total
end
