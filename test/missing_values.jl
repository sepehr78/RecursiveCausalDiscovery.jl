"Set some of the values to missing."
remove_values(rng, data, share) = ifelse.(rand(rng, size(data)...) .< share, missing, data)

@testset "the estimate is a maximum of the likelihood" begin
    rng = Xoshiro(1)
    data = remove_values(rng, random_gaussian_data(rng, random_dag(rng, 4, 0.6), 300), 0.2)
    data = (data .- [mean(skipmissing(c)) for _ in 1:1, c in eachcol(data)]) ./
           [std(skipmissing(c)) for _ in 1:1, c in eachcol(data)]
    function log_likelihood(correlations, means, scales)
        covariance = correlations .* (scales * scales')
        return sum(eachrow(data)) do row
            there = findall(!ismissing, row)
            isempty(there) && return 0.0
            deviation = Float64.(row[there]) - means[there]
            sigma = covariance[there, there]
            -(logdet(sigma) + deviation' * (sigma \ deviation)) / 2
        end
    end
    # the best means and scales for given correlations, by coordinate search
    function best_likelihood(correlations)
        parameters, step = [zeros(4); ones(4)], 0.1
        value(p) = log_likelihood(correlations, p[1:4], p[5:8])
        while step > 1e-5
            better = false
            for i in 1:8, s in (-step, step)

                other = copy(parameters)
                other[i] += s
                value(other) > value(parameters) && (parameters = other; better = true)
            end
            better || (step /= 4)
        end
        return value(parameters)
    end
    estimate = RCD.estimate_correlations(data)
    best = best_likelihood(estimate)
    for (i, j) in combinations(1:4, 2), change in (-0.05, 0.05)

        other = copy(estimate)
        other[i, j] = other[j, i] = estimate[i, j] + change
        isposdef(other) && @test best_likelihood(other) < best
    end
end

@testset "learning with missing values" begin
    rng = Xoshiro(2)
    algorithms = RCD.Algorithm[RSLD(), RSLW(3), MARVEL(), ROLHC()]
    scores = map(1:10) do _
        dag = random_dag(rng, 10, 0.2)
        test = FisherZ(remove_values(rng, random_gaussian_data(rng, dag, 2000), 0.1))
        [f1_score(SimpleGraph(dag), learn_skeleton(test, a)) for a in algorithms]
    end
    @test all(>(0.85), mean(scores))
end

@testset "number of samples" begin
    data = Matrix{Union{Missing, Float64}}(randn(Xoshiro(3), 50, 3))
    data[1:20, 1] .= missing
    data[41:50, 2] .= missing
    @test FisherZ(data).num_samples == 20
    data[21:36, 1] .= missing
    @test_throws "Only 4 rows have both a value of 1 and a value of 2" FisherZ(data)
    @test_throws "more samples than variables" FisherZ([missing randn(1, 9); randn(8, 10)])
    # columns with the same value in all rows do not count
    data = [randn(Xoshiro(4), 50, 2) [fill(missing, 48); 1; 1]]
    @test (@test_logs (:warn,) FisherZ(data)).num_samples == 50
end
