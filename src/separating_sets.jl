# Search for a set that separates two variables, without going through all subsets of the
# candidates.
#
# A node of the search is a set S of candidates that were chosen and a set R of candidates
# that are still open. Let C(T) be the 2 x 2 covariance matrix of x and y given S and a
# subset T of R. It lies between C(R) and C({}) in the order of positive semidefinite
# matrices. If no matrix between these two has a correlation that is small enough, there is
# no separating set below the node (see `gap`). Most nodes are discarded like this.

"""
The covariance matrix of the variables `x` and `y` that we want to separate.
"""
struct PairCovariance
    xx::Float64
    xy::Float64
    yy::Float64
end

PairCovariance(A::Matrix) = PairCovariance(A[1, 1], A[2, 1], A[2, 2])

isweak(c::PairCovariance, critical) = isweak(c.xy, c.xx, c.yy, critical)
isdegenerate(c::PairCovariance) = !(c.xx > MIN_VARIANCE && c.yy > MIN_VARIANCE)

@inline function Base.inv(c::PairCovariance)
    determinant = c.xx * c.yy - c.xy * c.xy
    return PairCovariance(c.yy / determinant, -c.xy / determinant, c.xx / determinant)
end

"""
The matrix after candidate `i` of the symmetric matrix `A` has been eliminated. The first
two rows belong to `x` and `y`.
"""
Base.@propagate_inbounds function eliminate(c::PairCovariance, A::Matrix, i)
    x, y, variance = A[i + 2, 1], A[i + 2, 2], A[i + 2, i + 2]
    return PairCovariance(c.xx - x * x / variance, c.xy - x * y / variance, c.yy -
                                                                            y * y /
                                                                            variance)
end

struct SearchNode
    "Positions of the chosen candidates in the list of candidates."
    chosen::Vector{Int}
    "Positions of the open candidates, in the order of the rows of the matrices."
    open::Vector{Int}
    "Covariance matrix of `x`, `y` and the open candidates given the chosen ones."
    covariance::Matrix{Float64}
    "Inverse of `covariance`. Eliminating a candidate here means that it does not exist."
    precision::Matrix{Float64}
end

"""
Decide if open candidate `i` is chosen or left out. The last open candidate takes its place.
"""
function decide(node::SearchNode, i, ischosen)
    open = copy(node.open)
    candidate = open[i]
    open[i] = open[end]
    pop!(open)
    return SearchNode(
        ischosen ? [node.chosen; candidate] : node.chosen, open,
        replace_by_last(node.covariance, i + 2, ischosen), replace_by_last(
            node.precision, i +
                            2, !ischosen)
    )
end

"""
Delete row and column `k` of the symmetric matrix `A`, and move the last one there. If
`eliminate` is true, subtract first what they explain of the others.
"""
function replace_by_last(A::Matrix{Float64}, k, eliminate)
    n = size(A, 1)
    result = Matrix{Float64}(undef, n - 1, n - 1)
    @inbounds for j in 1:(n - 1)
        source = j == k ? n : j
        factor = eliminate ? A[k, source] / A[k, k] : 0.0
        @simd for i in 1:(n - 1)
            result[i, j] = A[i, source] - factor * A[i, k]
        end
        if k < n
            result[k, j] = A[n, source] - factor * A[n, k]
        end
    end
    return result
end

"""
    gap(most, least, critical, sign, scale)

Return a number that is only positive if all covariance matrices C with `least` ≤ C ≤ `most`
have an absolute correlation above `critical`.

For any `scale` > 0, |C.xy| ≤ critical * sqrt(C.xx * C.yy) implies f(C) ≤ 0 with f(C) = sign
* C.xy - critical / 2 * (C.xx / scale + scale * C.yy). This function is linear in C, so its
smallest value is f(least) plus the negative eigenvalue that f has on `most - least`. We
return twice this smallest value.
"""
@inline function gap(most, least, critical, sign, scale)
    f(c) = sign * c.xy - 0.5 * critical * (c.xx / scale + scale * c.yy)
    determinant = (most.xx - least.xx) * (most.yy - least.yy) - (most.xy - least.xy)^2
    f_most, f_least = f(most), f(least)
    trace = f_most - f_least
    return f_most + f_least - sqrt(trace * trace +
                (1 - critical * critical) * ifelse(determinant > 0, determinant, 0.0))
end

struct SeparatingSetSearch
    "Entry `k + 1` is the critical value given `k` candidates."
    critical::Vector{Float64}
    "The largest critical value given at most `k` candidates."
    largest_critical::Vector{Float64}
end

SeparatingSetSearch(critical) = SeparatingSetSearch(critical, accumulate(max, critical))

"""
    expand!(nodes, search, node, size_to_beat)

Look for a separating set with fewer than `size_to_beat` candidates below a node of the
search.

Go down as long as it is clear what to do with some candidate. Return the positions of the
candidates in the set, or `nothing`. If a decision has to be tried both ways, add these two
nodes to `nodes`.
"""
function expand!(nodes, search::SeparatingSetSearch, node, size_to_beat)
    while true
        num_chosen, num_open = length(node.chosen), length(node.open)
        num_chosen < size_to_beat || return nothing
        most = PairCovariance(node.covariance)
        isweak(most, search.critical[num_chosen + 1]) && return node.chosen
        largest_size = min(num_chosen + num_open, size_to_beat - 1)
        num_chosen < largest_size || return nothing

        critical = search.critical[num_chosen + 2]
        next = findfirst(1:num_open) do i
            isweak(eliminate(most, node.covariance, i), critical)
        end
        next === nothing || return [node.chosen; node.open[next]]
        num_chosen + 1 < largest_size || return nothing

        gap_with, gap_without = find_gaps(node, search.largest_critical[largest_size + 1])
        any(i -> gap_with[i] > 0 && gap_without[i] > 0, 1:num_open) && return nothing
        for i in num_open:-1:1
            if gap_with[i] > 0 || gap_without[i] > 0
                node = decide(node, i, gap_without[i] > 0)
            end
        end
        if length(node.open) == num_open
            i = argmax(i -> gap_without[i], num_open:-1:1)
            push!(nodes, decide(node, i, true), decide(node, i, false))
            return nothing
        end
    end
end

"""
    find_gaps(node, critical)

Return two vectors for the open candidates. If `gap_with[i]` is positive, no separating set
contains candidate `i`. If `gap_without[i]` is positive, all separating sets contain it.
"""
function find_gaps(node, critical)
    most, precision = PairCovariance(node.covariance), PairCovariance(node.precision)
    least = inv(precision)
    scale = sqrt((most.xx + least.xx) / (most.yy + least.yy))
    direction = sign(most.xy)
    gap_with, gap_without = similar(node.open, Float64), similar(node.open, Float64)
    @inbounds for i in eachindex(gap_with, gap_without)
        most_with = eliminate(most, node.covariance, i)
        least_without = inv(eliminate(precision, node.precision, i))
        gap_with[i] = gap(most_with, least, critical, direction, scale)
        gap_without[i] = gap(most, least_without, critical, direction, scale)
    end
    return gap_with, gap_without
end

"""
Add the candidate that lowers the correlation most, again and again, until the chosen ones
separate the two variables.
"""
function find_greedily(search::SeparatingSetSearch, node)
    while !isempty(node.open)
        most = PairCovariance(node.covariance)
        best = argmin(eachindex(node.open)) do i
            c = eliminate(most, node.covariance, i)
            c.xy * c.xy / (c.xx * c.yy)
        end
        node = decide(node, best, true)
        isweak(PairCovariance(node.covariance), search.critical[length(node.chosen) + 1]) &&
            return node.chosen
    end
    return nothing
end

"""
Return any separating set, or `nothing`.
"""
function find_any(search::SeparatingSetSearch, root)
    found = find_greedily(search, root)
    nodes = [root]
    while found === nothing && !isempty(nodes)
        found = expand!(nodes, search, pop!(nodes), length(root.open) + 1)
    end
    return found
end

"""
Return the size of the smallest separating set below `root`, or `size` if there is none that
is smaller. Any set of size `good_enough` ends the search.
"""
function smallest_size(search::SeparatingSetSearch, root, size, good_enough = 0)
    nodes = [root]
    while !isempty(nodes) && size > good_enough
        found = expand!(nodes, search, pop!(nodes), size)
        size = found === nothing ? size : length(found)
    end
    return size
end

"""
Return the smallest separating set that comes first in the order of `combinations`, or
`nothing`.
"""
function find_smallest(search::SeparatingSetSearch, root)
    num_candidates = length(root.open)
    found = find_greedily(search, root)
    size = smallest_size(search, root, found === nothing ? num_candidates + 1 :
                                       length(found))
    size > num_candidates && return nothing

    node = root
    for candidate in 1:num_candidates
        length(node.chosen) == size && break
        i = findfirst(==(candidate), node.open)
        with_candidate = decide(node, i, true)
        ispossible = smallest_size(search, with_candidate, size + 1, size) == size
        node = ispossible ? with_candidate : decide(node, i, false)
    end
    return node.chosen
end
