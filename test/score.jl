"The score of a whole DAG: twice the log-likelihood minus the number of parameters."
function total_score(test, dag)
    return sum(vertices(dag)) do x
        parents = inneighbors(dag, x)
        sum(eachindex(parents); init = 0.0) do i
            RCD.improvement(only(RCD.parent_gains(test, x, parents[1:(i - 1)], [parents[i]])))
        end
    end
end

function parity_data(rng, N)
    data = rand(rng, 0:1, N, 5)
    @. data[:, 3] = ifelse($rand(rng, N) < 0.8, data[:, 1] | data[:, 2], data[:, 3])
    @. data[:, 5] = ifelse($rand(rng, N) < 0.8, data[:, 3] & data[:, 4], data[:, 5])
    return data
end

no_order(n) = SimpleDiGraph(n)

@testset "gains are log-likelihood ratios" begin
    rng = Xoshiro(1)
    data = randn(rng, 200, 4) * randn(rng, 4, 4)
    test = FisherZ(data)
    residual_variance(v, given) = (
        X = [ones(200) data[:, given]]; var(data[:, v] - X * (X \ data[:, v])))
    gains = RCD.parent_gains(test, 1, [2], [3, 4])
    for (gain, y) in zip(gains, 3:4)
        @test gain.log_likelihood ≈
              200 * log(residual_variance(1, [2]) / residual_variance(1, [2, y])) rtol = 1e-4
        @test gain.num_parameters ≈ 200 / 197
    end
    @test all(isnan, RCD.parent_gains(FisherZ(data[1:14, :]), 1, [2, 3], [4]))

    test = ChiSquare(parity_data(rng, 200))
    gain = only(RCD.parent_gains(test, 1, [2], [3]))
    @test gain.num_parameters == 2
    @test gain.log_likelihood ≈ RCD.score(
        RCD.LikelihoodRatio(), test.tests.data, 1, 3, RCD.Strata(test.tests.data, [2])).statistic
    @test isnan(only(RCD.parent_gains(test, 1, [2, 3, 4], [5]))) == (5 * 32 > 200)
    @test isnan(only(RCD.parent_gains(ChiSquare(parity_data(rng, 150)), 1, [2, 3, 4], [5])))
end

@testset "finds a better DAG with the same edges" begin
    rng = Xoshiro(2)
    num_changed = 0
    for i in 1:60
        dag = random_dag(rng, 6, 0.5)
        test = isodd(i) ? FisherZ(random_gaussian_data(rng, dag, 300)) :
               ChiSquare(rand(rng, 1:2, 1000, 6))
        start = SimpleDiGraph(6)
        for edge in edges(dag)
            add_edge!(start, minmax(src(edge), dst(edge))...)
        end
        better = RCD.improve_directions(test, start, no_order(6))
        @test !is_cyclic(better) && SimpleGraph(better) == SimpleGraph(dag)
        @test total_score(test, better) >= total_score(test, start) - 1e-6
        num_changed += better != start
    end
    @test num_changed > 20
end

@testset "several edges are reversed together" begin
    rng = Xoshiro(3)
    causes = randn(rng, 2000, 4)
    test = FisherZ([causes sum(causes; dims = 2) + randn(rng, 2000)])
    wrong = SimpleDiGraph(Edge.([5 => 1, 5 => 2, 5 => 3, 5 => 4]))
    @test RCD.improve_directions(test, wrong, no_order(5)) == reverse(wrong)
end

@testset "known directions stay" begin
    rng = Xoshiro(4)
    x, y = randn(rng, 1000), randn(rng, 1000)
    test = FisherZ([x x + y + 0.3 * randn(rng, 1000) y])  # 1 → 2 ← 3
    wrong = SimpleDiGraph(Edge.([2 => 1, 2 => 3]))
    @test RCD.improve_directions(test, wrong, no_order(3)) == reverse(wrong)
    order = SimpleDiGraph(3)
    add_edge!(order, 2, 1)
    @test RCD.improve_directions(test, wrong, order) == wrong
    @test learn_cpdag(test) == CPDAG(SimpleDiGraph(Edge.([1 => 2, 3 => 2])))
end
