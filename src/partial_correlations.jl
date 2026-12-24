# Fast answers to questions about partial correlations.
#
# If x and y are part of a set V, the inverse of the correlation matrix of V contains their
# partial correlation given the rest of V. One inverse therefore answers a question about
# every pair in V.
#
# `critical[k + 1]` is the largest absolute partial correlation given `k` variables that
# counts as independent.

"""
Smallest part of a variable's variance that the others may leave unexplained in a CI test.
With less, rounding errors matter.
"""
const MIN_VARIANCE = 1e-8

"""
    sweep!(A, k, min_variance)

Apply the sweep operator to the covariance matrix `A`. Sweeping all variables turns `A` into
minus its inverse.

Return `false` if the variables that were swept before explain almost all variance of
variable `k`.
"""
function sweep!(A::Matrix{Float64}, k, min_variance)
    n = size(A, 1)
    pivot = A[k, k]
    pivot > min_variance || return false
    row = A[:, k]
    @inbounds for j in 1:n
        factor = row[j] / pivot
        @simd for i in 1:n
            A[i, j] -= factor * row[i]
        end
        A[k, j] = factor
    end
    @inbounds for i in 1:n
        A[i, k] = row[i] / pivot
    end
    A[k, k] = -1 / pivot
    return true
end

"""
    invert!(A, min_variance = MIN_VARIANCE)

Turn the covariance matrix `A` into its inverse. Return `false` if some variables are almost
linearly dependent.
"""
function invert!(A::Matrix{Float64}, min_variance = MIN_VARIANCE)
    all(k -> sweep!(A, k, min_variance), axes(A, 1)) || return false
    A .*= -1
    return all(k -> A[k, k] < 1 / min_variance, axes(A, 1))
end

"""
    isweak(covariance, variance_x, variance_y, critical)

Return whether the absolute correlation is smaller than `critical`.
"""
@inline function isweak(covariance, variance_x, variance_y, critical)
    return covariance * covariance < critical * abs(critical) * variance_x * variance_y
end

function isweak(A::Matrix, i::Integer, j::Integer, critical)
    isweak(A[i, j], A[i, i], A[j, j], critical)
end

"""
    leave_out(inverse, z)

Return the inverse for the case that variable `z` does not exist. Its own row and column
become zero.
"""
function leave_out(inverse::Matrix{Float64}, z)
    result = similar(inverse)
    @inbounds for j in axes(inverse, 2)
        factor = inverse[j, z]
        @simd for i in axes(inverse, 1)
            result[i, j] = inverse[i, j] - inverse[i, z] * factor / inverse[z, z]
        end
    end
    return result
end

"""
    find_coparents!(found, inverse, left_out, num_left_out, critical)

Find the co-parents of the first variable among the others, see [`find_coparents`](@ref).

`inverse` does not contain the variables in `left_out` anymore, and `num_left_out` others
are still to be left out. `found[y]` becomes the first set of variables without which `y` is
independent of the first variable.
"""
function find_coparents!(found, inverse, left_out, num_left_out, critical)
    if num_left_out == 0
        for y in 2:size(inverse, 1)
            if !haskey(found, y) && y ∉ left_out && isweak(inverse, 1, y, critical)
                found[y] = copy(left_out)
            end
        end
        return found
    end
    for z in (isempty(left_out) ? 2 : last(left_out) + 1):size(inverse, 1)
        push!(left_out, z)
        find_coparents!(found, leave_out(inverse, z), left_out, num_left_out - 1, critical)
        pop!(left_out)
    end
    return found
end
