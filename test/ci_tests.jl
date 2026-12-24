"The textbook version of Fisher's z-test, with the residuals of two regressions."
function textbook_fisher_z(data, x, y, given, level)
    N = size(data, 1)
    predictors = [ones(N) data[:, given]]
    residual(v) = data[:, v] - predictors * (predictors \ data[:, v])
    z = atanh(cor(residual(x), residual(y))) * sqrt(N - length(given) - 3)
    return erfc(abs(z) / sqrt(2)) >= level
end

"The textbook version of the tests with contingency tables."
function textbook_contingency_test(data, x, y, given, level, cell)
    total, degrees_of_freedom = 0.0, 0
    for stratum in unique(eachrow(data[:, given]))
        rows = filter(row -> data[row, given] == stratum, axes(data, 1))
        xs, ys = unique(data[rows, x]), unique(data[rows, y])
        degrees_of_freedom += (length(xs) - 1) * (length(ys) - 1)
        for a in xs, b in ys

            observed = count(row -> data[row, x] == a && data[row, y] == b, rows)
            expected = count(row -> data[row, x] == a, rows) *
                       count(row -> data[row, y] == b, rows) / length(rows)
            total += cell(observed, expected)
        end
    end
    return degrees_of_freedom == 0 ||
           gamma_inc(degrees_of_freedom / 2, max(total, 0) / 2)[2] >= level
end

pearson_cell(observed, expected) = (observed - expected)^2 / expected
g_cell(observed, expected) = observed == 0 ? 0.0 : 2observed * log(observed / expected)

"Categorical data in which each variable depends on the two before it."
function random_categories(rng, N, n, k)
    data = rand(rng, 1:k, N, n)
    for v in 3:n, row in 1:N

        rand(rng) < 0.5 && (data[row, v] = mod1(data[row, v - 1] + data[row, v - 2], k))
    end
    return data
end

random_question(rng, n) = (v = shuffle(rng, 1:n); (v[1], v[2], v[3:rand(rng, 2:n)]))

@testset "FisherZ is Fisher's z-test" begin
    rng = Xoshiro(1)
    for level in (0.01, 0.2), N in (15, 200)

        data = random_gaussian_data(rng, random_dag(rng, 8, 0.4), N)
        test = FisherZ(data; significance_level = level)
        for _ in 1:200
            x, y, given = random_question(rng, 8)
            @test isindependent(test, x, y, given) ==
                  textbook_fisher_z(data, x, y, given, level)
        end
    end
end

@testset "tests with contingency tables" begin
    rng = Xoshiro(2)
    for level in (0.01, 0.2), N in (30, 500), k in (2, 4, 30)
        data = random_categories(rng, N, 6, k)
        for (T, cell) in ((ChiSquare, pearson_cell), (GTest, g_cell))
            test = T(data; significance_level = level)
            for _ in 1:30
                x, y, given = random_question(rng, 6)
                @test isindependent(test, x, y, given) ==
                      textbook_contingency_test(data, x, y, given, level, cell)
            end
        end
    end
end

"Gaussian data in which some variables depend linearly on others."
function dependent_data(rng)
    data = randn(rng, 100, 7)
    data[:, 4] = data[:, 1] - data[:, 2]
    data[:, 6] = data[:, 5] + 1e-6 * randn(rng, 100)
    return data
end

@testset "empty strata have no degrees of freedom" begin
    # no row has the value 1 of both given variables
    given = [0 0; 0 1; 1 0]
    data = [repeat(given, inner = (100, 1)) rand(Xoshiro(0), 1:2, 300, 2)]
    table = GTest(data).tests.data
    @test RCD.score(RCD.LikelihoodRatio(), table, 3, 4, RCD.Strata(table, [1, 2])).degrees_of_freedom ==
          3
end

@testset "fast answers are those of single tests, $name" for (name, make_test) in [
    "FisherZ" =>
        rng -> FisherZ(random_gaussian_data(rng, random_dag(rng, 7, 0.5), rand(rng, (
            12, 40, 1000)))),
    "linear dependence" => rng -> FisherZ(dependent_data(rng)),
    "ChiSquare" =>
        rng -> ChiSquare(random_categories(rng, rand(rng, (30, 1000)), 7, rand(rng, 2:4)))
]
    rng = Xoshiro(3)
    for _ in 1:60
        test = make_test(rng)
        variables = shuffle(rng, 1:7)
        k = rand(rng, 2:6)
        boundary, given = sort(variables[1:k]), variables[(k + 1):end]
        @test RCD.any_independent(test, boundary, given) ==
              @invoke RCD.any_independent(test::CITest, boundary, given)

        x = last(variables)
        for num_left_out in 0:3
            found = RCD.find_coparents(test, x, boundary, num_left_out)
            @test found ==
                  @invoke RCD.find_coparents(test::CITest, x, boundary, num_left_out)
        end

        a, b, candidates, given = variables[1], variables[2], sort(variables[3:6]),
        variables[7:7]
        slow = @invoke RCD.find_separating_set(test::CITest, a, b, candidates, given)
        @test RCD.find_separating_set(test, a, b, candidates, given; smallest = true) ==
              slow
        found = RCD.find_separating_set(test, a, b, candidates, given)
        @test slow === nothing ? found === nothing :
              isindependent(test, a, b, [found; given])
    end
end

@testset "Markov boundaries of data" begin
    rng = Xoshiro(4)
    for (n, N) in ((10, 1000), (40, 1000), (40, 5000))
        mistakes = map(1:10) do _
            dag = random_dag(rng, n, 2 / n)
            found = markov_boundaries(FisherZ(random_gaussian_data(rng, dag, N)))
            correct = markov_boundaries(DSeparation(dag))
            sum(length.(symdiff.(found, correct)))
        end
        @test mean(mistakes) < 6
    end
    # x → z ← y, where all combinations of x and y are equally frequent
    x, y = repeat([false, true], 1200), repeat(1:3; inner = 2, outer = 400)
    z = [rand(rng) < 0.2 ? rand(rng, 1:3) : a ? b : 3 for (a, b) in zip(x, y)]
    @test markov_boundaries(ChiSquare((; x, y, z))) == [[2, 3], [1, 3], [1, 2]]
    @test RCD.markov_boundary(ChiSquare((; x, y, z)), 1, [2]) == []
end

@testset "own test" begin
    rng = Xoshiro(5)
    dag = random_dag(rng, 8, 0.2)
    data = exact_data(rng, dag)
    test = CustomTest((x, y, given, data) -> textbook_fisher_z(data, x, y, given, 1 - 1e-6), data)
    for algorithm in (RSLD(), RSLW(3), MARVEL(), ROLHC())
        @test learn_cpdag(test, algorithm) == CPDAG(dag)
    end
    @test test isa CustomTest && names(test) == 1:8
end

"A test with nothing but the two methods that a test needs."
struct MinimalTest <: CITest
    names::StepRange{Char, Int}
end
Base.names(test::MinimalTest) = test.names
function RCD.isindependent(::MinimalTest, x::Integer, y::Integer, given::Vector{Int})
    return isindependent(DSeparation(path_digraph(4)), x, y, given)
end

@testset "own subtype" begin
    test = MinimalTest('a':'d')
    knowledge = BackgroundKnowledge(required = ['a' => 'b'])
    for algorithm in (RSLD(), RSLW(2), MARVEL(), ROLHC())
        @test edge_table(learn_cpdag(test, algorithm; knowledge)) ==
              [(a = v, edge = "-->", b = v + 1) for v in 'a':'c']
    end
    @test ne(learn_pag(test)) == 3
end

@testset "constant columns have no edges" begin
    rng = Xoshiro(6)
    x = randn(rng, 200)
    data = [x ones(200) x + randn(rng, 200)]
    test = @test_logs (:warn, r"same value in all rows: 2") FisherZ(data)
    @test edge_table(learn_cpdag(test)) == [(a = 1, edge = "---", b = 3)]
    test = @test_logs (:warn, r"same value in all rows: 2") ChiSquare(data .> 0)
    @test edge_table(learn_cpdag(test)) == [(a = 1, edge = "---", b = 3)]
    # these numbers are only different as integers, or not at all
    for large in (2^60, big(2)^60)
        data = [large .+ (1:5) [0.0, -0.0, 0.0, 0.0, 0.0] 1:5]
        test = @test_logs (:warn, r"same value in all rows: 1, 2") FisherZ(data)
        @test ne(learn_skeleton(test)) == 0
        @test test.correlations == I
    end
end

@testset "columns with different types of numbers" begin
    # as Float32, all values of `a` would be the same
    a, b = repeat([2^24, 2^24 + 1], 5), repeat(Float32[0, 1], 5)
    gap = [missing; b[2:end]]
    for test in (ChiSquare((; a, b)), FisherZ((; a, b)), FisherZ((; a, gap)))
        @test !isindependent(test, 1, 2, Int[])
    end
end

@testset "zero and negative zero are the same category" begin
    test = @test_logs (:warn, r"same value in all rows: 1") ChiSquare([0.0 0.0; -0.0 1.0])
    @test ne(learn_skeleton(test)) == 0
end

@testset "wrong data" begin
    @test_throws "matrix or a table" FisherZ(1:3)
    @test_throws "Column :b does not consist of numbers" FisherZ((
        a = 1:3, b = ["x", "y", "z"]))
    @test_throws "Column :b has NaN" FisherZ((a = 1:3, b = [1.0, NaN, 2.0]))
    @test_throws "between 0 and 1" FisherZ(randn(5, 2); significance_level = 1)
    @test_throws "Column 2 has 257 different values" ChiSquare([1:257 1:257][:, [1, 2]] .*
                                                               [0 1])
    @test_throws "Column :a has missing values" GTest((a = [1, missing], b = [1, 2]))
    @test_throws "Column :a has missing values" GTest((a = [1.0, NaN], b = [1, 2]))
end
