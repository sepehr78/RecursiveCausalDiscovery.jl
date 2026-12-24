constraints(n; knowledge...) = RCD.Constraints(BackgroundKnowledge(; knowledge...), 1:n)

"""
Random knowledge that agrees with a DAG. `tiered` is the share of variables in tiers, and
`known` that of known edges.
"""
function random_knowledge(rng, dag; tiered, known)
    order = topological_sort(dag)
    first_end, second_end = minmax(rand(rng, 0:nv(dag), 2)...)
    tiers = [
        order[1:first_end], order[(first_end + 1):second_end], order[(second_end + 1):end]]
    return BackgroundKnowledge(;
        time_order = [filter(_ -> rand(rng) < tiered, tier) for tier in tiers],
        required = [src(edge) => dst(edge) for edge in edges(dag) if rand(rng) < known],
        forbidden = [a => b for a in vertices(dag)
                     for b in vertices(dag)
                     if a != b && !has_edge(dag, a, b) && rand(rng) < known]
    )
end

"Whether a graph has the required edges, no forbidden ones, and no effect before a cause."
function agrees(dag, knowledge)
    tier_of = Dict(v => t for (t, tier) in enumerate(knowledge.time_order) for v in tier)
    return all(((a, b),) -> has_edge(dag, a, b), knowledge.required) &&
           !any(((a, b),) -> has_edge(dag, a, b), knowledge.forbidden) &&
           !any(a != b && tier_of[a] > tier_of[b] && has_path(dag, a, b)
           for a in keys(tier_of) for b in keys(tier_of))
end

function directed_edges(cpdag)
    SimpleDiGraph([e for e in edges(cpdag) if !has_edge(cpdag, dst(e), src(e))])
end

kinds = [(tiered = 1, known = 0), (tiered = 0, known = 0.2), (tiered = 0.6, known = 0.2)]

@testset "all directions that follow, $kind" for kind in kinds
    rng = Xoshiro(1)
    for _ in 1:100
        dag = random_dag(rng, 6, rand(rng, (0.4, 0.7)))
        knowledge = random_knowledge(rng, dag; kind...)
        cpdag = RCD.dag_to_cpdag(dag, RCD.Constraints(knowledge, 1:6))
        correct = cpdag_by_enumeration(dag; agrees = other -> agrees(other, knowledge))
        # with incomplete tiers and known edges, all directions are correct, but some can be
        # missing
        @test kind == last(kinds) ? issubset(correct, cpdag) : cpdag == correct
    end
end

@testset "fourth rule of Meek" begin
    dag = SimpleDiGraph(Edge.([1 => 2, 1 => 3, 1 => 4, 3 => 4, 4 => 2]))
    cpdag = RCD.dag_to_cpdag(dag, constraints(4; required = [3 => 4, 4 => 2]))
    @test has_edge(cpdag, 1, 2) && !has_edge(cpdag, 2, 1)
end

@testset "knowledge wins against the tests, $kind" for kind in kinds
    rng = Xoshiro(2)
    for _ in 1:100
        dag = random_dag(rng, 6, 0.5)
        knowledge = random_knowledge(rng, dag; kind...)
        sets = Dict((x, y) => randsubseq(rng, 1:6, 0.5) for x in 1:6 for y in 1:6)
        test = CustomTest((x, y, given, data) -> rand(rng, Bool), zeros(1, 6))
        cpdag = RCD.orient_skeleton(
            SimpleGraph(dag), (x, y) -> sets[minmax(x, y)], test, RCD.Constraints(knowledge, 1:6))
        @test SimpleGraph(cpdag) == SimpleGraph(dag)
        @test agrees(RCD.find_dag(cpdag, RCD.Constraints(knowledge, 1:6)), knowledge)
    end
end

@testset "exact with a perfect test" begin
    rng = Xoshiro(3)
    for _ in 1:60
        dag = random_dag(rng, 7, 0.3)
        knowledge = random_knowledge(rng, dag; rand(rng, kinds)...)
        algorithms = RCD.Algorithm[MARVEL(), RSLW(clique_number(dag))]
        has_diamond(dag) || append!(algorithms, [RSLD(), ROLHC()])
        for test in (DSeparation(dag), exact_fisher_z(rng, dag)), algorithm in algorithms

            cpdag = learn_cpdag(test, algorithm; knowledge, use_score = false)
            @test cpdag.graph == RCD.dag_to_cpdag(dag, RCD.Constraints(knowledge, 1:7))
        end

        observed = sort(randperm(rng, 7)[1:5])
        mag = MAG(dag, observed)
        tiers_only = BackgroundKnowledge(;
            time_order = [intersect(tier, observed) for tier in knowledge.time_order])
        pag = learn_pag(DSeparation(dag, observed); knowledge = tiers_only)
        @test pag == PAG(mag, RCD.Constraints(tiers_only, observed))
    end
end

@testset "the last tier is removed first" begin
    rng = Xoshiro(4)
    for _ in 1:40
        dag = random_dag(rng, 8, 0.25)
        order = topological_sort(dag)
        tiers = [order[1:3], Int[], order[4:6], order[7:8]]
        findings = RCD.find_edges(MARVEL(), DSeparation(dag), constraints(8; time_order = tiers))
        @test issorted(
            [findfirst(tier -> x in tier, tiers)
             for x in invperm(findings.position)]; rev = true)
        @test findings.skeleton == SimpleGraph(dag)
    end
end

@testset "edges that contradict the data" begin
    # In the data, a → b, and c has nothing to do with them. We require c → b, and forbid
    # any edge of a and b.
    rng = Xoshiro(5)
    a, c = randn(rng, 500), randn(rng, 500)
    b = a + randn(rng, 500)
    knowledge = BackgroundKnowledge(; required = [:c => :b], forbidden = [
        :a => :b, :b => :a])
    for algorithm in (RSLD(), RSLW(3), MARVEL(), ROLHC())
        cpdag = learn_cpdag(FisherZ((; a, b, c)), algorithm; knowledge)
        @test edge_table(cpdag) == [(a = :c, edge = "-->", b = :b)]
    end
    # 1 → 2 → 3 → 1 is impossible, so an edge that the tests found has to go
    knowledge = BackgroundKnowledge(; required = [1 => 2], forbidden = [3 => 2, 1 => 3])
    skeleton = learn_skeleton(DSeparation(SimpleDiGraph([0 1 1; 0 0 1; 0 0 0])); knowledge)
    @test ne(skeleton) == 2 && has_edge(skeleton, 1, 2)
end

@testset "wrong knowledge" begin
    learn(; knowledge...) = learn_cpdag(
        FisherZ(randn(Xoshiro(0), 20, 3)); knowledge = BackgroundKnowledge(; knowledge...))
    @test_throws "[[:a], [:b, :c]]" BackgroundKnowledge(; time_order = [:a, [:b, :c]])
    @test_throws "4, which is not in the data" learn(; required = [1 => 4])
    @test_throws "only be in one group" learn(; time_order = [[1], [1, 2]])
    @test_throws "both required and forbidden" learn(; required = [1 => 2], forbidden = [1 =>
        2])
    @test_throws "cycle" learn(; required = [1 => 2, 2 => 3, 3 => 1])
    @test_throws "back in time" learn(; time_order = [[1], Int[], [2]], required = [
        2 => 3, 3 => 1])
    for knowledge in (BackgroundKnowledge(; required = [1 => 2]), BackgroundKnowledge(;
        forbidden = [1 => 2]))
        @test_throws "only time_order" learn_pag(DSeparation(path_digraph(3)); knowledge)
        @test_throws "only time_order" learn_skeleton(DSeparation(path_digraph(3)), LMARVEL(); knowledge)
    end
end
