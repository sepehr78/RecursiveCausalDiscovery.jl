@testset "true CPDAG" begin
    for n in 1:5, dag in ordered_dags(n)

        @test CPDAG(dag).graph == cpdag_by_enumeration(dag)
    end
    rng = Xoshiro(1)
    for _ in 1:50
        dag = random_dag(rng, 8, 0.3)
        @test CPDAG(dag).graph == cpdag_by_enumeration(dag)
    end
    @test_throws "acyclic" CPDAG(cycle_digraph(3))
    @test_throws "directed" CPDAG(cycle_graph(3))
    @test names(CPDAG(path_digraph(2), (:a, :b))) == [:a, :b]
    @test_throws "name for each of the 3 variables" CPDAG(path_digraph(3), [:a, :b])
end

# CustomTest has no score, so these check the orientation with the tests alone
answers(f, n) = CustomTest((x, y, given, data) -> f(x, y, given), zeros(1, n))

@testset "contradictory tests still give a valid CPDAG" begin
    rng = Xoshiro(2)
    for _ in 1:200
        skeleton = SimpleGraph(random_dag(rng, 7, 0.4))
        sets = Dict((x, y) => randsubseq(rng, 1:7, 0.5) for x in 1:7 for y in 1:7)
        test = answers((x, y, given) -> rand(rng, Bool), 7)
        constraints = RCD.Constraints(BackgroundKnowledge(), 1:7)
        cpdag = RCD.orient_skeleton(skeleton, (x, y) -> sets[minmax(x, y)], test, constraints)
        @test SimpleGraph(cpdag) == skeleton
        # it is the CPDAG of a DAG if directing it without new v-structures works, and leads
        # back to it
        dag = RCD.find_dag(cpdag, constraints)
        @test !is_cyclic(dag) && CPDAG(dag).graph == cpdag
    end
end

@testset "the v-structure that contradicts the fewest others is kept" begin
    # 1 - 2 - 3 - 4 - 5 with v-structures at 2, 3 and 4, where the one at 3 contradicts both
    # others
    test = answers((x, y, given) -> false, 5)
    cpdag = RCD.orient_skeleton(
        path_graph(5), (x, y) -> Int[], test, RCD.Constraints(BackgroundKnowledge(), 1:5))
    @test all(edge -> has_edge(cpdag, edge...) && !has_edge(cpdag, reverse(edge)...),
        [(1, 2), (3, 2), (3, 4), (5, 4)])
end

@testset "v-structure with weak effects" begin
    # 2 is in the separating set of 1 and 3, but the simple tests show that it is their
    # common effect
    constraints = RCD.Constraints(BackgroundKnowledge(), 1:3)
    orient(test) = RCD.orient_skeleton(path_graph(3), (x, y) -> [2], test, constraints)
    @test orient(answers((x, y, given) -> isempty(given), 3)) ==
          SimpleDiGraph(Edge.([1 => 2, 3 => 2]))
    @test orient(answers((x, y, given) -> true, 3)) == SimpleDiGraph(path_graph(3))
end
