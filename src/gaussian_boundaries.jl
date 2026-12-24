# Markov boundaries of Gaussian data by local search, which also works with fewer samples
# than variables.
#
# For each variable, the target: add the variable with the largest partial correlation given
# those already chosen, as long as it is significant. Then remove those that are not
# significant given the others, and start again.
#
# With enough samples, the search starts with the variables that total conditioning finds,
# which tests each pair of variables given all others. The search alone would miss variables
# that only matter together with others.

"""
Smallest part of a variable's variance that the others may leave unexplained here. This is
lower than for the CI tests, because the search has no slower version to fall back to.
"""
const MIN_VARIANCE_IN_SEARCH = 1e-12

const MAX_ROUNDS = 5

"""
With fewer samples per variable, tests given almost all variables are too weak to be of use.
"""
const MIN_SAMPLES_PER_VARIABLE = 2

"""
With so many samples per variable, total conditioning misses little. The search would then
do more harm than good if a hidden variable influences many others: these all become
dependent on each other, given only a few of them. Total conditioning is still weak for a
variable that the others almost determine, so we search for those with a variance inflation
factor above `HIGH_INFLATION`.
"""
const MANY_SAMPLES_PER_VARIABLE = 30
const HIGH_INFLATION = 10.0

"""
What the search for Markov boundaries needs to know about the data.
"""
struct BoundarySearch
    correlations::Matrix{Float64}
    """
    Entry `k + 1` is the smallest significant partial correlation given `k` variables, for
    adding a variable. The length is the largest number of variables that are chosen.
    """
    add_critical::Vector{Float64}
    "The same for keeping a variable."
    keep_critical::Vector{Float64}
    """
    Two variables are only connected by the search if one of them has a larger variance
    inflation factor than this.
    """
    min_inflation::Float64
end

function BoundarySearch(correlations, num_samples)
    n = size(correlations, 1)
    num_given = 0:(min(n - 1, num_samples - 4) - 1)
    min_inflation = num_samples >= MANY_SAMPLES_PER_VARIABLE * n ? HIGH_INFLATION : 0.0
    return BoundarySearch(
        correlations,
        fisher_critical.(num_samples, num_given, 0.5 / n),
        fisher_critical.(num_samples, num_given, 1 / n^2),
        min_inflation
    )
end

"""
Covariances and variances of all variables given those that were chosen so far.
"""
mutable struct Conditional
    const correlations::Matrix{Float64}
    "Variables with less variance than this cannot be chosen."
    const min_variance::Float64
    "Covariance of each variable with the target."
    const covariance::Vector{Float64}
    """
    Variance of each variable. Zero for the target and the chosen ones, which cannot be
    chosen (again).
    """
    const variance::Vector{Float64}
    "How much of the target's variance each variable explains, or 0 if it cannot be chosen."
    const explained::Vector{Float64}
    """
    For each chosen variable, the covariances of all variables with the part of it that the
    variables chosen before do not explain, scaled to variance one. Only the first
    `num_chosen` vectors are used.
    """
    const directions::Vector{Vector{Float64}}
    num_chosen::Int
    target_variance::Float64
end

function Conditional(correlations, min_variance)
    n = size(correlations, 1)
    return Conditional(
        correlations, min_variance, zeros(n), zeros(n), zeros(n), Vector{Float64}[], 0, 1.0)
end

"""
    start!(conditional, target, chosen, canchoose)

Start again with another target and the variables in `chosen`. Only variables for which
`canchoose` is true can be added.
"""
function start!(conditional::Conditional, target, chosen, canchoose)
    copyto!(conditional.covariance, view(conditional.correlations, :, target))
    fill!(conditional.variance, 1.0)
    conditional.variance[target] = 0.0
    conditional.num_chosen = 0
    conditional.target_variance = 1.0
    foreach(v -> choose!(conditional, v), chosen)
    for v in eachindex(conditional.variance)
        canchoose(v) || (conditional.variance[v] = 0.0)
    end
    update_explained!(conditional)
    return conditional
end

function choose!(conditional::Conditional, chosen)
    (; correlations, covariance, variance, directions) = conditional
    scale = 1 / sqrt(variance[chosen])
    conditional.num_chosen += 1
    conditional.num_chosen > length(directions) && push!(directions, similar(covariance))
    direction = directions[conditional.num_chosen]
    copyto!(direction, view(correlations, :, chosen))
    for k in 1:(conditional.num_chosen - 1)
        subtract!(direction, directions[k][chosen], directions[k])
    end
    direction .*= scale

    weight = covariance[chosen] * scale
    conditional.target_variance -= weight * weight
    variance[chosen] = 0.0
    subtract!(covariance, weight, direction)
    @inbounds @simd for i in eachindex(variance, direction)
        variance[i] -= direction[i] * direction[i]
    end
    update_explained!(conditional)
    return conditional
end

function subtract!(y, weight, x)
    @inbounds @simd for i in eachindex(y, x)
        y[i] -= weight * x[i]
    end
    return y
end

function update_explained!(conditional::Conditional)
    (; covariance, variance, explained, min_variance) = conditional
    @inbounds @simd for i in eachindex(covariance, variance, explained)
        explained[i] = ifelse(
            variance[i] > min_variance, covariance[i] * covariance[i] /
                                        variance[i], 0.0)
    end
    return conditional
end

"""
Return how much of the target's variance the strongest variable explains, and which one it
is.
"""
function find_strongest(conditional::Conditional)
    (; explained) = conditional
    largest = 0.0
    @inbounds @simd for i in eachindex(explained)
        largest = ifelse(explained[i] > largest, explained[i], largest)
    end
    return largest, something(findfirst(==(largest), explained), 1)
end

"""
    search_boundary!(conditional, search, target, start, canchoose)

Search for the Markov boundary of `target`, beginning with the variables in `start`. Return
the boundary, and all variables that were added at some point.
"""
function search_boundary!(
        conditional::Conditional, search::BoundarySearch, target, start, canchoose)
    (; add_critical, keep_critical) = search
    chosen = copy(start)
    ever_added = Int[]
    for round in 1:MAX_ROUNDS
        start!(conditional, target, chosen, canchoose)
        num_before = length(chosen)
        while length(chosen) < length(add_critical)
            # only rounding errors are left of a target that depends linearly on the chosen
            # variables
            conditional.target_variance > conditional.min_variance || break
            explained, v = find_strongest(conditional)
            explained > add_critical[length(chosen) + 1]^2 * conditional.target_variance ||
                break
            choose!(conditional, v)
            push!(chosen, v)
            push!(ever_added, v)
        end
        num_after = length(chosen)
        round > 1 && num_after == num_before && break
        drop_weak!(chosen, conditional, target, keep_critical)
        length(chosen) == num_after && break
    end
    return chosen, ever_added
end

"""
    drop_weak!(chosen, conditional, target, critical)

Remove the weakest variable in `chosen` until all are dependent on the target given the
others.
"""
function drop_weak!(chosen, conditional::Conditional, target, critical)
    variables = [target; chosen]
    inverse = conditional.correlations[variables, variables]
    invert!(inverse, conditional.min_variance) || return chosen
    left = collect(2:length(variables))
    strength(i) = inverse[1, i]^2 / (inverse[1, 1] * inverse[i, i])
    while !isempty(left)
        weakest = argmin(k -> strength(left[k]), eachindex(left))
        strength(left[weakest]) > critical[length(left)]^2 && break
        inverse = leave_out(inverse, left[weakest])
        deleteat!(left, weakest)
    end
    return keepat!(chosen, left .- 1)
end

"""
    search_all_boundaries(search, num_samples)

Search for the Markov boundary of every variable, starting from total conditioning if there
are enough samples.
"""
function search_all_boundaries(search::BoundarySearch, num_samples)
    start, isinflated = condition_on_all(search, num_samples)
    tasks = map(Iterators.partition(eachindex(start), 64)) do targets
        Threads.@spawn begin
            conditional = Conditional(search.correlations, MIN_VARIANCE_IN_SEARCH)
            map(targets) do x
                canchoose(v) = isinflated[x] || isinflated[v]
                first(search_boundary!(conditional, search, x, start[x], canchoose))
            end
        end
    end
    return make_symmetric(reduce(vcat, map(fetch, tasks); init = Vector{Int}[]))
end

"""
    condition_on_all(search, num_samples)

Return the Markov boundaries that total conditioning finds, and which variables have a high
variance inflation factor.

Without enough samples, or if some variables depend linearly on others, the result would be
arbitrary. Then we return empty boundaries, and the search can connect all variables.
"""
function condition_on_all(search::BoundarySearch, num_samples)
    n = size(search.correlations, 1)
    boundaries = [Int[] for _ in 1:n]
    num_samples >= MIN_SAMPLES_PER_VARIABLE * n || return boundaries, trues(n)
    precision = invert_large(search.correlations)
    precision === nothing && return boundaries, trues(n)

    critical = fisher_critical(num_samples, n - 2, 1 / n^2)
    inflation = diag(precision)
    scales = sqrt.(inflation)
    for j in 1:n, i in 1:(j - 1)

        if abs(precision[i, j]) > critical * scales[i] * scales[j]
            push!(boundaries[i], j)
            push!(boundaries[j], i)
        end
    end
    return map(sort!, boundaries), inflation .> search.min_inflation
end

"""
    invert_large(correlations)

Return the inverse of a correlation matrix, or `nothing` if some variables are almost
linearly dependent. Only the upper triangle is valid.
"""
function invert_large(correlations)
    factorization = cholesky(Symmetric(correlations); check = false)
    issuccess(factorization) || return nothing
    precision = LAPACK.potri!('U', factorization.factors)
    return all(i -> precision[i, i] < 1 / MIN_VARIANCE_IN_SEARCH, axes(precision, 1)) ?
           precision : nothing
end

"""
    make_symmetric(found)

Return Markov boundaries in which two variables are connected if the search for at least one
of them has found the other.
"""
function make_symmetric(found)
    boundaries = copy.(found)
    for (x, boundary) in enumerate(found), y in boundary

        push!(boundaries[y], x)
    end
    return map(unique! ∘ sort!, boundaries)
end

"""
    search_one_boundary(search, x, candidates)

Search for the Markov boundary of `x` when only `candidates` exist besides it, starting from
total conditioning.
"""
function search_one_boundary(search::BoundarySearch, x, candidates)
    variables = [x; candidates]
    correlations = search.correlations[variables, variables]
    inverse = copy(correlations)
    num_given = length(candidates) - 1
    if 0 <= num_given < length(search.keep_critical) &&
       invert!(inverse, MIN_VARIANCE_IN_SEARCH)
        critical = search.keep_critical[num_given + 1]
        start = [i for i in 2:length(variables) if !isweak(inverse, 1, i, critical)]
        isinflated = diag(inverse) .> search.min_inflation
    else
        start, isinflated = Int[], trues(length(variables))
    end
    canchoose = let isinflated = isinflated
        i -> isinflated[1] || isinflated[i]
    end
    conditional = Conditional(correlations, MIN_VARIANCE_IN_SEARCH)
    boundary, _ = search_boundary!(conditional, search, 1, start, canchoose)
    return sort!(variables[boundary])
end

"""
A search that started with no variables. Its result stays the same if we leave out variables
that it never added.
"""
struct KnownSearch
    "The variables that existed."
    variables::BitSet
    ever_added::BitSet
    boundary::Vector{Int}
end

"""
    search_from_both_sides(search, x, candidates, known_searches)

Search for the Markov boundary of `x` when only `candidates` exist besides it, without total
conditioning.

A single search misses many variables then, so we also look for the candidates whose own
search finds `x`. `known_searches` has the earlier searches for each variable, and new ones
are added to it.
"""
function search_from_both_sides(search::BoundarySearch, x, candidates, known_searches)
    variables = BitSet([x; candidates])
    conditional = Conditional(search.correlations, MIN_VARIANCE_IN_SEARCH)
    function find(target)
        return recall!(known_searches[target], variables) do
            search_boundary!(conditional, search, target, Int[], in(variables))
        end
    end
    boundary = find(x)
    return filter(y -> y in boundary || x in find(y), candidates)
end

"""
    recall!(search, known, variables)

Return the boundary that `search()` finds if only `variables` exist, from the `known`
searches if possible.
"""
function recall!(search, known, variables)
    i = findfirst(known) do earlier
        issubset(variables, earlier.variables) && issubset(earlier.ever_added, variables)
    end
    if i === nothing
        boundary, ever_added = search()
        pushfirst!(known, KnownSearch(variables, BitSet(ever_added), boundary))
    elseif i > 1
        pushfirst!(known, popat!(known, i))  # the next question is probably similar
    end
    return first(known).boundary
end
