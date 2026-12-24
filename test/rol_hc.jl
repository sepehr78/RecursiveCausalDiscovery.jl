"The number of edges for a removal order, computed from scratch."
function cost(test, order)
    boundaries = RCD.boundaries_along(test, order)
    return sum(
        x -> length(boundaries[x]) - length(RCD.find_coparents(test, x, boundaries[x], 1)),
        order; init = 0)
end

@testset "climbs from bad orders" begin
    rng = Xoshiro(1)
    for _ in 1:60
        dag = random_dag(rng, 7, 0.3)
        has_diamond(dag) && continue
        initial_order = randperm(rng, 7)
        test = DSeparation(dag)
        before = learn_skeleton(test, ROLHC(; max_iters = 0, initial_order))
        after = learn_skeleton(test, ROLHC(; max_swaps = 6, initial_order))
        @test ne(dag) <= ne(after) <= ne(before) == cost(test, initial_order)
        @test issubset(SimpleGraph(dag), after.graph)
    end
end

"""
Number of neighbors of `x` if only `others` are left, with total conditioning at the level 1
/ n^2.
"""
function cost_from_scratch(test, x, others)
    isempty(others) && return 0
    critical = RCD.fisher_critical(test.num_samples, length(others) - 1, 1 /
                                                                         length(names(test))^2)
    precision = inv(test.correlations[[x; others], [x; others]])
    boundary = sort([y
                     for (i, y) in enumerate(others)
                     if precision[1, i + 1]^2 >
                        critical^2 * precision[1, 1] * precision[i + 1, i + 1]])
    return length(boundary) - length(RCD.find_coparents(test, x, boundary, 1))
end

"The hill climbing without any shortcuts, which starts at the end of the removal order."
function simple_climb(test, order, max_iters, max_swaps)
    total_cost(order) = sum(i -> cost_from_scratch(test, order[i], order[(i + 1):end]), eachindex(order))
    for _ in 1:max_iters
        swaps = [(a, b) for a in eachindex(order)
                 for b in (a + 1):min(a + max_swaps, length(order))]
        swapped = [(other = copy(order); other[[a, b]] = other[[b, a]]; other)
                   for (a, b) in swaps]
        better = findfirst(other -> total_cost(other) < total_cost(order), swapped)
        better === nothing && return order
        order = swapped[better]
    end
    return order
end

@testset "the fast climb makes the same swaps" begin
    rng = Xoshiro(2)
    num_changed = 0
    for _ in 1:100
        n = rand(rng, 1:9)
        test = FisherZ(random_gaussian_data(rng, random_dag(rng, n, 0.4), rand(rng, (
            12, 20, 100))))
        order = randperm(rng, n)
        max_iters, max_swaps = rand(rng, (1, 3, 1000)), rand(rng, 1:n)
        climbed = RCD.improve_order(test, order, max_iters, max_swaps)
        @test climbed == simple_climb(test, order, max_iters, max_swaps)
        num_changed += climbed != order
    end
    @test num_changed > 30
end

@testset "all Markov boundaries along an order" begin
    rng = Xoshiro(3)
    for _ in 1:30
        n = rand(rng, 1:15)
        test = FisherZ(random_gaussian_data(rng, random_dag(rng, n, 0.3), rand(rng, (
            10, 50, 500))))
        order = randperm(rng, n)
        @test RCD.boundaries_along(test, order) ==
              @invoke RCD.boundaries_along(test::CITest, order)
    end
end

@testset "remembered searches with few samples" begin
    rng = Xoshiro(3)
    test = FisherZ(random_gaussian_data(rng, random_dag(rng, 30, 0.05), 20))
    remembering = RCD.RememberingFisherZ(test)
    for _ in 1:300
        x, candidates... = shuffle(rng, 1:30)[1:rand(rng, 5:30)]
        sort!(candidates)
        @test RCD.markov_boundary(remembering, x, candidates) ==
              RCD.markov_boundary(test, x, candidates)
    end
end
