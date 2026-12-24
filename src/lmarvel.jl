"""
    LMARVEL()

MARVEL for causal graphs that may have latent variables (L-MARVEL, Algorithm 6 of the
paper).

Two observed variables are adjacent in the learned graph if no set of observed variables
separates them. The number of CI tests grows exponentially with the size of the Markov
boundaries. L-MARVEL needs many samples, better 100 or more per variable.
"""
struct LMARVEL <: RecursiveAlgorithm end

# (x, y, z) with y < z that passed Theorem 32 once and never need to be tested again
# (SkipCheck_mat in the paper)
initial_memory(::LMARVEL, n) = Set{NTuple{3, Int}}()

# Theorem 32: for every `y` in the Markov boundary and every neighbor `z` of `x`, some
# subset of the Markov boundary separates `y` and `z`, or no such subset together with `x`
# does.
function isremovable(algorithm::LMARVEL, r::Recursion, x)
    boundary, passed = r.boundaries[x], r.memory
    for z in find_neighbors!(algorithm, r, x), y in boundary

        triple = (x, minmax(y, z)...)
        (y == z || triple in passed) && continue
        others = without(boundary, y, z)
        if find_separating_set(r.test, y, z, others) === nothing &&
           find_separating_set(r.test, y, z, others, [x]) !== nothing
            return false
        end
        push!(passed, triple)
    end
    return true
end

# With latent variables, two variables can be in each other's Markov boundary only because
# of a longer collider path through `x`, for example y → v ↔ x ← z, where `y` is not a
# neighbor of `x`.
affected_by_removal(::LMARVEL, r::Recursion, x, neighbors) = r.boundaries[x]
