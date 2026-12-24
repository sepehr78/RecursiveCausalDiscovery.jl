# Markov boundaries of categorical data by local search.
#
# For each variable, the target, this is forward-backward selection with early dropping
# (Borboudakis and Tsamardinos, JMLR 2019). Add the variable with the strongest dependence
# given those already chosen, and drop for good all variables that are independent. This
# finds the neighbors, and a second run finds the co-parents. It only has to look at
# neighbors of neighbors.

"In the second run, tests with fewer samples than this per degree of freedom do not count."
const MIN_SAMPLES_PER_DEGREE = 20

"Contingency tables with at most this many cells are counted with sets of rows."
const MAX_CELLS_FOR_BITS = 128

"""
What the search for Markov boundaries needs to know about categorical data.
"""
struct CategoricalBoundarySearch
    data::CategoricalData
    """
    For each variable, the set of rows with each of its values. Counting the common rows of
    two sets takes about one instruction for 64 to 512 rows. Empty for variables with many
    values.
    """
    rows_with_value::Vector{Vector{BitVector}}
    "Smallest strength of a significant dependence."
    critical::Float64
end

function CategoricalBoundarySearch(data::CategoricalData)
    rows_with_value = map(data.codes, data.num_values) do codes, num_values
        [codes .== value
         for value in 0:(num_values - 1) if num_values <= MAX_CELLS_FOR_BITS]
    end
    level = 1 / length(data.codes)^2
    return CategoricalBoundarySearch(data, rows_with_value, sqrt(2) * erfcinv(2 * level))
end

"""
    strength(score)

Return the normal quantile with the same p-value as a chi-squared statistic, by the
approximation of Barndorff-Nielsen. For all p-values below 0.01, the relative error of the
p-value is at most 16%.
"""
function strength((; statistic, degrees_of_freedom)::Score)
    # close to the degrees of freedom the p-value is large, and the formula is inaccurate
    statistic <= 1.001 * degrees_of_freedom && return 0.0
    excess = statistic - degrees_of_freedom
    root = sqrt(excess - degrees_of_freedom * log(statistic / degrees_of_freedom))
    return root + log(excess / sqrt(2 * degrees_of_freedom) / root) / root
end

"""
    score_candidates(search, target, chosen, candidates)

Return the score of the G-test of the target and each candidate given the chosen variables.
"""
function score_candidates(search::CategoricalBoundarySearch, target, chosen, candidates)
    (; data, rows_with_value) = search
    strata = Strata(data, chosen)
    num_groups = data.num_values[target] * strata.num
    if num_groups * minimum(v -> data.num_values[v], candidates) > MAX_CELLS_FOR_BITS
        return [score(LikelihoodRatio(), data, target, v, strata) for v in candidates]
    end

    # the rows of each value of the target in each stratum
    groups = [falses(length(data.weights))
              for _ in 1:data.num_values[target], _ in 1:strata.num]
    for (row, stratum) in enumerate(strata.of_row)
        groups[data.codes[target][row] + 1, stratum][row] = true
    end
    return map(candidates) do v
        num_groups * data.num_values[v] > MAX_CELLS_FOR_BITS &&
            return score(LikelihoodRatio(), data, target, v, strata)
        counts = [count_common(rows, group) for rows in rows_with_value[v], group in groups]
        return score(LikelihoodRatio(), counts)
    end
end

function count_common(a::BitVector, b::BitVector)
    total = 0
    @inbounds @simd for i in eachindex(a.chunks, b.chunks)
        total += count_ones(a.chunks[i] & b.chunks[i])
    end
    return total
end

"""
    grow!(chosen, search, target, candidates, min_samples_per_degree)

Add the candidate with the strongest dependence, until no candidate is dependent.
"""
function grow!(chosen, search::CategoricalBoundarySearch,
        target, candidates, min_samples_per_degree)
    num_samples = length(search.data.weights)
    while !isempty(candidates)
        scores = score_candidates(search, target, chosen, candidates)
        strengths = map(scores) do score
            num_samples >= min_samples_per_degree * score.degrees_of_freedom ?
            strength(score) : 0.0
        end
        strongest = argmax(strengths)
        strengths[strongest] > search.critical || break
        push!(chosen, candidates[strongest])
        strengths[strongest] = 0.0
        candidates = candidates[strengths .> search.critical]
    end
    return chosen
end

"""
    shrink!(chosen, search, target)

Remove the variable with the weakest dependence, until all are dependent on the target given
the others.
"""
function shrink!(chosen, search::CategoricalBoundarySearch, target)
    data = merge_equal_rows(search.data, [chosen; target])
    left = collect(eachindex(chosen))
    while !isempty(left)
        strengths = map(left) do i
            strength(score(LikelihoodRatio(), data, length(chosen) + 1,
                i, Strata(data, without(left, i))))
        end
        weakest = argmin(strengths)
        strengths[weakest] > search.critical && break
        deleteat!(left, weakest)
    end
    return keepat!(chosen, left)
end

function run_first(search::CategoricalBoundarySearch, target, candidates)
    return shrink!(grow!(Int[], search, target, candidates, 0), search, target)
end

function run_again(search::CategoricalBoundarySearch, target, chosen, candidates)
    others = setdiff(candidates, chosen, target)
    grown = grow!(copy(chosen), search, target, others, MIN_SAMPLES_PER_DEGREE)
    return shrink!(grown, search, target)
end

"""
    search_all_boundaries(search)

Search for the Markov boundary of every variable.
"""
function search_all_boundaries(search::CategoricalBoundarySearch)
    variables = eachindex(search.data.codes)
    first_results = map_parallel(variables) do v
        run_first(search, v, without(variables, v))
    end
    near = make_symmetric(first_results)
    return make_symmetric(map_parallel(variables) do v
        run_again(search, v, first_results[v], sort!(union(near[v], near[near[v]]...)))
    end)
end

map_parallel(f, xs) = map(fetch, [Threads.@spawn(f(x)) for x in xs])

"""
    search_one_boundary(search, x, candidates)

Search for the Markov boundary of `x` when only `candidates` exist besides it.
"""
function search_one_boundary(search::CategoricalBoundarySearch, x, candidates)
    return sort!(run_again(search, x, run_first(search, x, candidates), candidates))
end
