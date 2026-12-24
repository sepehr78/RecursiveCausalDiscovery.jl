skeleton = learn_skeleton(DSeparation(SimpleDiGraph([0 1 0; 0 0 0; 0 1 0])))
cpdag = CPDAG(SimpleDiGraph([0 1 0 0; 0 0 1 0; 0 0 0 0; 0 1 0 0]))
mag = MAG(SimpleDiGraph([0 1 0 0; 0 0 0 0; 0 0 0 0; 0 1 1 0]), [1, 2, 3])
pag = PAG(mag)

@testset "edges" begin
    @test edge_table(skeleton) ==
          [(a = 1, edge = "---", b = 2), (a = 2, edge = "---", b = 3)]
    @test edge_table(cpdag) == [(a = 1, edge = "-->", b = 2),
        (a = 2, edge = "-->", b = 3), (a = 4, edge = "-->", b = 2)]
    @test edge_table(mag) == [(a = 1, edge = "-->", b = 2), (a = 2, edge = "<->", b = 3)]
    @test edge_table(pag) == [(a = 1, edge = "o->", b = 2), (a = 3, edge = "o->", b = 2)]
    @test (edge_mark(cpdag, 1, 2), edge_mark(cpdag, 2, 1),
        edge_mark(pag, 2, 1), edge_mark(skeleton, 1, 2)) == (:arrow, :tail, :circle, :tail)
    for graph in (skeleton, cpdag, mag, pag)
        @test_throws "no edge between the variables 1 and 3" edge_mark(graph, 1, 3)
    end
end

@testset "graphs for Graphs.jl" begin
    @test SimpleGraph(skeleton) == skeleton.graph && SimpleDiGraph(cpdag) == cpdag.graph
    @test is_directed(cpdag) && !is_directed(skeleton) && !is_directed(pag)
    @test connected_components(skeleton) == [[1, 2, 3]]
    @test topological_sort(cpdag)[end] == 3
    @test nv(pag) == 3 && ne(pag) == 2 && has_vertex(pag, 3) && !has_edge(pag, 1, 3) &&
          degree(pag) == [1, 2, 1]
end

@testset "equality" begin
    @test cpdag == CPDAG(copy(SimpleDiGraph(cpdag))) &&
          hash(cpdag) == hash(CPDAG(copy(SimpleDiGraph(cpdag))))
    @test pag != mag && pag == PAG(mag) &&
          skeleton != learn_skeleton(DSeparation(path_digraph(3), [1, 2]))
end

@testset "printing" begin
    text(x; context...) = sprint(show, MIME"text/plain"(), x; context = IOContext(stdout, context...))
    @test text(pag) == "PAG with 3 variables and 2 edges:\n  1 o-> 2\n  3 o-> 2"
    @test text(learn_skeleton(DSeparation(SimpleDiGraph(1)))) ==
          "Skeleton with 1 variables and 0 edges"
    @test repr(cpdag) == "CPDAG with 4 variables and 3 edges"
    @test endswith(text(CPDAG(path_digraph(100)); limit = true, displaysize = (10, 80)), "5 --- 6\n  ⋮")
end

@testset "names" begin
    rng = Xoshiro(1)
    x = randn(rng, 500)
    table = (; x, y = x + randn(rng, 500))
    @test names(learn_cpdag(FisherZ(table))) == [:x, :y]
    @test names(learn_cpdag(FisherZ(Tables.rowtable(table)))) == [:x, :y]
    @test names(learn_cpdag(FisherZ([table.x table.y]))) == [1, 2]
    @test learn_cpdag(FisherZ(table)) == CPDAG(path_digraph(2), [:x, :y])
    knowledge = BackgroundKnowledge(; required = ["x" => "y"])
    @test Tables.columntable(edge_table(learn_cpdag(FisherZ(table); knowledge))) ==
          (a = [:x], edge = ["-->"], b = [:y])
end

@testset "stability" begin
    rng = Xoshiro(2)
    x, z = randn(rng, 300), randn(rng, 300)
    data = (; x, y = x + randn(rng, 300), z, weak = z + 6 * randn(rng, 300))
    learn(part) = learn_cpdag(FisherZ(part))
    shares = link_stability(learn, data; num_resamples = 50, rng = Xoshiro(3))
    @test Tables.istable(shares)
    @test (shares[1].a, shares[1].b, shares[1].link) == (:x, :y, 1.0)
    @test shares[1][Symbol("---")] + get(shares[1], Symbol("-->"), 0) +
          get(shares[1], Symbol("<--"), 0) ≈ 1
    @test shares == link_stability(learn, data; num_resamples = 50, rng = Xoshiro(3))
    link_stability(randn(rng, 30, 2); num_resamples = 3, replace = true) do part
        @test size(part, 1) == 30
        learn(part)
    end
    @test isempty(link_stability(learn, randn(rng, 30, 2); num_resamples = 0))
    no_edges = link_stability(part -> Skeleton(SimpleGraph(2), [:x, :y]), data)
    @test isempty(no_edges) && Tables.schema(no_edges).names == (:a, :b, :link)
end

@testset "names of version 0.2" begin
    rng = Xoshiro(4)
    dag = SimpleDiGraph([0 0 1 0; 0 0 1 0; 0 0 0 1; 0 0 0 0])
    data = random_gaussian_data(rng, dag, 1000)
    ci_test = (x, y, given, data) -> fisher_z(x, y, given, data, 0.01)
    learned = @test_deprecated rsld(data, ci_test)
    @test learned == rsld(Tables.table(data), ci_test) == CPDAG(dag).graph
    @test rsld(data, ci_test, false) == SimpleDiGraph(SimpleGraph(dag))
    @test size(gen_gaussian_data(gen_er_dag_adj_mat(5, 0.5), 20)) == (20, 5)
    @test f1_score(dag, learned) == 1
    @test f1_score(dag, SimpleDiGraph(4)) == 0
end
