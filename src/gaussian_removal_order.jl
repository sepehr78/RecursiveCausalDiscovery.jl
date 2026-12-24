# The hill climbing of ROL-HC for FisherZ.
#
# Positions count from the END of the removal order: `variables[1]` is removed last, and
# `variables[k]` when exactly `variables[1:k]` are left. Let L be the Cholesky factor of the
# correlation matrix in this order. Row k of its inverse belongs to the moment when
# `variables[k]` is removed. We store it as column k of W. With S[j, k] = W[j, 1]^2 + ... +
# W[j, k]^2, the squared partial correlation of the variables at j and k given all others
# that are left is W[j, k]^2 / S[j, k].
#
# Swapping two variables only changes the columns between them, and plane rotations turn the
# old columns into the new ones. So a swap at distance d costs O(d n), and not d inversions
# of a matrix with up to n rows.

"""
We make at most this many swaps before the Cholesky factorization is computed again, so that
rounding errors cannot add up.
"""
const SWAPS_PER_FACTORIZATION = 1000

struct OrderClimb{T <: FisherZ}
    test::T
    """
    Partial correlation above which a variable is in the Markov boundary, by number of given
    variables.
    """
    critical::Vector{Float64}
    variables::Vector{Int}
    W::Matrix{Float64}
    S::Matrix{Float64}
    "Number of neighbors that the variable at each position has when it is removed."
    costs::Vector{Int}
    """
    Costs that were computed before, for a variable followed by its sorted Markov boundary.
    """
    known_costs::Dict{Vector{Int}, Int}
end

function OrderClimb(test::FisherZ, order, W)
    n = length(order)
    critical = fisher_critical.(test.num_samples, 0:(n - 1), 1 / n^2)
    climb = OrderClimb(test, critical, reverse(order), W, zeros(n, n),
        zeros(Int, n), Dict{Vector{Int}, Int}())
    for k in 1:n
        k > 1 && copyto!(view(climb.S, :, k), view(climb.S, :, k - 1))
        climb.costs[k] = add_cost!(
            view(climb.S, :, k), climb, climb.variables[k], view(W, :, k), k)
    end
    return climb
end

"""
    factorize_reversed(test, order)

Return the matrix W for this order, or `nothing` if some variables are almost linearly
dependent.
"""
function factorize_reversed(test::FisherZ, order)
    reversed = reverse(order)
    correlations = Symmetric(test.correlations[reversed, reversed])
    factorization = cholesky(correlations; check = false)
    issuccess(factorization) || return nothing
    W = Matrix(inv(factorization.U))
    # this limit is lower than elsewhere, because every swap adds rounding errors
    return all(row -> sum(abs2, row) < 1e8, eachrow(W)) ? W : nothing
end

"""
    add_cost!(sums, climb, x, column, num_left)

Return the number of neighbors that `x` has if it is removed when `num_left` variables are
left. `column` is its column of W. Its squares are added to `sums`, which is its column of S
then.
"""
function add_cost!(sums, climb::OrderClimb, x, column, num_left)
    (; test, critical, variables, known_costs) = climb
    @. sums += abs2(column)
    num_left == 1 && return 0
    limit = critical[num_left - 1]^2
    boundary = [variables[j]
                for j in eachindex(column)
                if abs2(column[j]) > limit * sums[j] && variables[j] != x]
    length(boundary) < 2 && return length(boundary)
    sort!(boundary)
    return get!(known_costs, [x; boundary]) do
        length(boundary) - length(find_coparents(test, x, boundary, 1))
    end
end

"""
    exchange!(earlier, later, position)

Exchange two consecutive variables. `earlier` and `later` are their columns of W, and
`earlier` is at `position`. Afterwards `later` is its column without the earlier variable,
and `earlier` is its column given the later variable.
"""
function exchange!(earlier, later, position)
    norm = hypot(earlier[position], later[position])
    rotate!(earlier, later, earlier[position] / norm, later[position] / norm)
    later[position] = 0
    return earlier, later
end

"""
    improve!(climb, q, max_swaps)

Swap the variable at position `q` with the first of the `max_swaps` variables after it in
the removal order that lowers the total cost. Return whether there is one.
"""
function improve!(climb::OrderClimb, q, max_swaps)
    (; variables, W, S, costs) = climb
    # the column of the variable of position q, which moves further and further down
    moved = W[1:q, q]
    # those of the variables at positions q - 1, q - 2, ..., p, given also the moved
    # variable
    given_moved = Vector{Float64}[]
    for p in (q - 1):-1:max(q - max_swaps, 1)
        column, moved = exchange!(W[1:q, p], moved, p)
        push!(given_moved, column)

        # all columns between p and q after the swap, from the bottom up
        sums = p > 1 ? S[1:q, p - 1] : zeros(q)
        new_columns = [moved]
        new_costs = [add_cost!(sums, climb, variables[q], moved, p)]
        old_cost = sum(view(costs, p:q))
        last_column = copy(column)
        for i in (p + 1):q
            sum(new_costs) < old_cost || break
            if i < q
                x = variables[i]
                last_column, column = exchange!(last_column, copy(given_moved[q - i]), p)
            else
                x, column = variables[p], last_column
            end
            push!(new_columns, column)
            push!(new_costs, add_cost!(sums, climb, x, column, i))
        end
        if sum(new_costs) < old_cost
            costs[p:q] = new_costs
            swap!(climb, p, q, new_columns)
            return true
        end
    end
    return false
end

function swap!((; variables, W, S)::OrderClimb, p, q, new_columns)
    n = length(variables)
    variables[p], variables[q] = variables[q], variables[p]
    for (k, column) in zip(p:q, new_columns)
        W[1:q, k] = column
    end
    for k in p:n
        W[p, k], W[q, k] = W[q, k], W[p, k]
    end
    for k in p:q, j in 1:k

        S[j, k] = abs2(W[j, k]) + (j < k ? S[j, k - 1] : 0.0)
    end
    for k in (q + 1):n
        S[p, k], S[q, k] = S[q, k], S[p, k]
    end
    return nothing
end

"""
[`FisherZ`](@ref) with fewer samples than variables. ROL-HC then repeats many searches for
Markov boundaries, so we remember them.
"""
struct RememberingFisherZ{T <: FisherZ} <: CITest
    test::T
    known_searches::Vector{Vector{KnownSearch}}
end

function RememberingFisherZ(test)
    return RememberingFisherZ(test, [KnownSearch[] for _ in 1:num_variables(test)])
end

function markov_boundary((; test, known_searches)::RememberingFisherZ, x, candidates)
    return search_from_both_sides(test.search, x, candidates, known_searches)
end

function find_coparents((; test)::RememberingFisherZ, x, boundary, num_left_out)
    return find_coparents(test, x, boundary, num_left_out)
end

# The orders are compared with the Markov boundaries of total conditioning, which a swap
# changes in a simple way.
function improve_order(test::FisherZ, order, max_iters, max_swaps)
    check_num_samples(test)
    n = length(order)
    if test.num_samples <= n + 1
        return improve_order(RememberingFisherZ(test), order, max_iters, max_swaps)
    end
    while max_iters > 0
        W = factorize_reversed(test, order)
        W === nothing &&
            return @invoke improve_order(test::CITest, order, max_iters, max_swaps)
        climb = OrderClimb(test, order, W)
        num_iters = min(max_iters, SWAPS_PER_FACTORIZATION)
        num_swaps = 0
        q = n
        while q > 1 && num_swaps < num_iters
            if improve!(climb, q, max_swaps)
                num_swaps += 1
                # for variables that are removed even earlier, no swap helped before, and
                # nothing has changed since
                q = min(q + max_swaps, n)
            else
                q -= 1
            end
        end
        order = reverse(climb.variables)
        num_swaps < num_iters && break
        max_iters -= num_swaps
    end
    return order
end

# The factorization gives the result of total conditioning for all variables at once, and
# the variance inflation factors.
function boundaries_along(test::FisherZ, order)
    if test.num_samples <= length(order) + 1
        return boundaries_along(RememberingFisherZ(test), order)
    end
    W = factorize_reversed(test, order)
    W === nothing && return @invoke boundaries_along(test::CITest, order)
    (; keep_critical, min_inflation) = test.search
    reversed = reverse(order)
    conditional = Conditional(test.correlations[reversed, reversed], MIN_VARIANCE_IN_SEARCH)
    inflation = zeros(length(order))
    boundaries = similar(order, Vector{Int})
    for k in eachindex(reversed)
        column = view(W, :, k)
        @. inflation += abs2(column)
        limit = k > 1 ? get(keep_critical, k - 1, Inf)^2 : 0.0
        start = [j for j in 1:(k - 1) if abs2(column[j]) > limit * inflation[j]]
        canchoose(j) = j < k &&
                       (inflation[k] > min_inflation || inflation[j] > min_inflation)
        found, _ = search_boundary!(conditional, test.search, k, start, canchoose)
        boundaries[reversed[k]] = sort!(reversed[found])
    end
    return boundaries
end
