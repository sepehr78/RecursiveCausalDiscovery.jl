"Every algorithm that has to be exact for this graph."
function exact_algorithms(dag)
    k = clique_number(dag)
    algorithms = [MARVEL(), LMARVEL(), RSLW(k), RSLW(k + 1)]
    return has_diamond(dag) ? algorithms : [algorithms; RSLD(); ROLHC()]
end

@testset "all graphs with up to 5 variables" begin
    for n in 1:5, dag in ordered_dags(n)

        test = DSeparation(dag)
        cpdag = CPDAG(dag)
        for algorithm in exact_algorithms(dag)
            @test SimpleGraph(learn_skeleton(test, algorithm).graph) == SimpleGraph(dag)
            algorithm isa LMARVEL || @test learn_cpdag(test, algorithm) == cpdag
        end
    end
end

@testset "random graphs" begin
    rng = Xoshiro(1)
    for _ in 1:100
        n = rand(rng, 6:10)
        dag = random_dag(rng, n, rand(rng) * 0.4)
        for test in (DSeparation(dag), exact_fisher_z(rng, dag)),
            algorithm in exact_algorithms(dag)

            @test SimpleGraph(learn_skeleton(test, algorithm).graph) == SimpleGraph(dag)
            algorithm isa LMARVEL ||
                @test learn_cpdag(test, algorithm; use_score = false).graph ==
                      CPDAG(dag).graph
        end
    end
end

@testset "random graphs with latent variables" begin
    rng = Xoshiro(2)
    for _ in 1:100
        dag = random_dag(rng, 9, 0.1 + 0.2 * rand(rng))
        observed = randperm(rng, 9)[1:6]
        mag = MAG(dag, observed)
        for test in (DSeparation(dag, observed), exact_fisher_z(rng, dag, observed))
            @test learn_skeleton(test, LMARVEL()).graph == mag.graph
            @test learn_pag(test).marks == PAG(mag).marks
        end
    end
end

@testset "RSL-D only adds edges if there are diamonds" begin
    rng = Xoshiro(3)
    dags = filter(has_diamond, [random_dag(rng, 8, 0.4) for _ in 1:100])
    @test length(dags) > 20
    for dag in dags
        skeleton = learn_skeleton(DSeparation(dag), RSLD())
        @test issubset(SimpleGraph(dag), SimpleGraph(skeleton.graph))
    end
end

@testset "own Markov boundaries" begin
    rng = Xoshiro(4)
    dag = random_dag(rng, 8, 0.25)
    test = exact_fisher_z(rng, dag)
    boundaries = markov_boundaries(DSeparation(dag))
    original = deepcopy(boundaries)
    @test learn_skeleton(test, MARVEL(); boundaries).graph == SimpleGraph(dag)
    @test boundaries == original
    # the order and the variable itself do not matter
    @test learn_skeleton(test; boundaries = [reverse([x; boundaries[x]]) for x in 1:8]) ==
          learn_skeleton(test; boundaries)
    @test learn_skeleton(test; boundaries = Vector{Int32}.(boundaries)) ==
          learn_skeleton(test; boundaries)
    @test_throws "for each of the 8 variables" learn_skeleton(test; boundaries = boundaries[1:7])
    @test_throws "symmetric" learn_skeleton(test; boundaries = [
        [2], Int[], fill(Int[], 6)...])
    @test_throws "ROLHC" learn_skeleton(test, ROLHC(); boundaries)
end

@testset "fewer samples than variables" begin
    rng = Xoshiro(5)
    algorithms = RCD.Algorithm[RSLD(), RSLW(3), MARVEL(), LMARVEL(), ROLHC()]
    scores = map(1:5) do _
        dag = random_dag(rng, 100, 0.01)
        test = FisherZ(random_gaussian_data(rng, dag, 60))
        [f1_score(SimpleGraph(dag), learn_skeleton(test, a)) for a in algorithms]
    end
    @test all(>(0.85), mean(scores))
end

@testset "almost no data" begin
    for algorithm in (RSLD(), RSLW(2), MARVEL(), LMARVEL(), ROLHC())
        for n in 0:3
            @test ne(learn_skeleton(DSeparation(SimpleDiGraph(n)), algorithm)) == 0
        end
        @test nv(learn_skeleton(FisherZ(randn(Xoshiro(0), 10, 1)), algorithm)) == 1
    end
    test = FisherZ(randn(Xoshiro(0), 4, 3))
    @test_throws "at least 5 samples" learn_skeleton(test)
    @test_throws "at least 5 samples" learn_skeleton(test, ROLHC(initial_order = [1, 2, 3]))
end

@testset "wrong arguments" begin
    test = DSeparation(path_digraph(3))
    @test_throws "Use learn_pag" learn_cpdag(test, LMARVEL())
    @test_throws "no latent variables" learn_pag(test, RSLD())
    @test_throws "at least 1" RSLW(0)
    @test_throws "every column number" learn_skeleton(test, ROLHC(; initial_order = [1, 2]))
end
