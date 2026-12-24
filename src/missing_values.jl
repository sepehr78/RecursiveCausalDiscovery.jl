# Gaussian data with missing values.
#
# FisherZ only needs the correlation matrix and the number of samples. If values are
# missing, both are estimated from all values that are there. No rows are removed, and no
# values are filled in for the tests.

"The tests need at least this many samples."
const MIN_COMMON_ROWS = 5

"""
    count_common_rows(data, names)

Return the number of rows that have both values of a pair of variables, for the pair with
the fewest such rows.

This is the number of samples for the tests. A larger number leads to false edges of the
variables with many missing values.
"""
function count_common_rows(data, names)
    ispresent = convert(Matrix{Float64}, .!ismissing.(data))
    common_rows = ispresent' * ispresent
    common_rows[diagind(common_rows)] .= size(data, 1)
    fewest, pair = findmin(common_rows)
    if fewest < MIN_COMMON_ROWS
        b, a = names[pair[1]], names[pair[2]]
        throw(ArgumentError("Only $(Int(fewest)) rows have both a value of $a \
            and a value of $b. Leave out one of them."))
    end
    return Int(fewest)
end

"""
The iterations stop when no entry of the covariance matrix of the standardized variables
changes by more than this.
"""
const EM_TOLERANCE = 1e-4
const MAX_EM_ITERATIONS = 1000

"""
Added to the variances, so that the covariance matrix has an inverse if variables are
linearly dependent.
"""
const EM_RIDGE = 1e-8

"""
    estimate_correlations(data)

Return the maximum likelihood estimate of the correlation matrix of Gaussian data with
missing values.

This is the EM algorithm. It replaces each missing value by its expectation given the values
that are there in the same row, computes the covariance matrix, adds the uncertainty of the
missing values, and repeats.

If a variable has only about as many values as there are variables, the iterations hardly
get anywhere. They then stop at `MAX_EM_ITERATIONS`, and the estimate for this variable is
not reliable.
"""
function estimate_correlations(data)
    num_samples, n = size(data)
    if num_samples <= n
        throw(ArgumentError(
            "With missing values, there have to be more samples than variables, \
            got $num_samples samples and $n variables."))
    end
    # one column per sample, with 0 for missing values
    values = zeros(n, num_samples)
    for (i, column) in enumerate(eachcol(data))
        present = findall(!ismissing, column)
        numbers = convert(Vector{Float64}, column[present])
        values[i, present] = (numbers .- mean(numbers)) ./ std(numbers; corrected = false)
    end
    gaps = [findall(ismissing, row) for row in eachrow(data)]
    incomplete = findall(!isempty, gaps)

    means = zeros(n)
    covariance = values * values' / num_samples +
                 Diagonal(vec(count(ismissing, data; dims = 1)) / num_samples)
    for _ in 1:MAX_EM_ITERATIONS
        precision = inv(Symmetric(covariance + EM_RIDGE * I))
        uncertainty = zeros(n, n)
        for row in incomplete
            missing_here = gaps[row]
            deviation = values[:, row] - means
            deviation[missing_here] .= 0
            conditional_covariance = inv(Symmetric(precision[missing_here, missing_here]))
            shift = conditional_covariance * (precision[missing_here, :] * deviation)
            values[missing_here, row] = means[missing_here] - shift
            uncertainty[missing_here, missing_here] += conditional_covariance
        end
        means = vec(mean(values; dims = 2))
        deviations = values .- means
        new_covariance = (deviations * deviations' + uncertainty) / num_samples
        largest_change = maximum(abs, new_covariance - covariance)
        covariance = new_covariance
        largest_change <= EM_TOLERANCE && break
    end
    scales = sqrt.(diag(covariance))
    return covariance ./ (scales .* scales')
end
