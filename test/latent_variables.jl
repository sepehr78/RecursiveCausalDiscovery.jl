# skeletons that need a certain orientation rule, or on which contradicting CI tests do not
# lead to a valid PAG directly
skeletons = [
    [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4)],  # R3
    [(1, 2), (2, 3), (3, 4), (4, 1)],  # R9
    [(1, 2), (2, 3), (3, 4), (2, 5), (3, 5), (4, 5)],  # R4 with two colliders
    [(1, 2), (1, 3), (2, 3), (2, 4), (2, 5), (3, 4), (3, 5)]  # contradictions
]
no_constraints(n) = RCD.Constraints(BackgroundKnowledge(), 1:n)

@testset "all MAGs with the skeleton $skeleton" for skeleton in skeletons
    rng = Xoshiro(1)
    n = maximum(maximum, skeleton)
    classes = equivalence_classes(n, skeleton)
    for (; mags, independent, pag) in classes
        @test all(mag -> PAG(mag) == pag, mags)

        # any separating sets give the same result
        chosen = Dict(pair => rand(rng, sets) for (pair, sets) in independent)
        @test RCD.orient_with_latents(
            pag.graph, (x, y) -> chosen[minmax(x, y)], no_constraints(n), collect(1:n)) ==
              pag

        mag = rand(rng, mags)
        @test learn_pag(DSeparation(mag)) == pag
    end

    # contradicting separating sets still give the PAG of one of the classes
    pags = [class.pag for class in classes]
    for _ in 1:100
        sets = Dict((x, y) => randsubseq(rng, 1:n, 0.5) for x in 1:n for y in 1:n)
        @test RCD.orient_with_latents(first(pags).graph, (x, y) -> sets[minmax(x, y)],
            no_constraints(n), collect(1:n)) in pags
    end
end

@testset "rules that need many edges" begin
    # listing all graphs with these skeletons takes too long here, so this was done once to
    # find the correct PAGs
    mag = parse_graph(MAG,
        7,
        "1 --> 4, 2 --> 4, 3 --> 4, 2 --> 5, 3 --> 5, 5 --> 4, 5 --> 6, 6 --> 4, 6 --> 1, 7 --> 1")
    pag = parse_graph(PAG,
        7,
        "1 --> 4, 2 o-> 4, 3 o-> 4, 2 o-> 5, 3 o-> 5, 5 --> 4, 5 --> 6, 6 --> 4, 6 --> 1, 7 o-> 1")
    @test PAG(mag) == pag  # R8
    mag = parse_graph(MAG, 5, "1 --> 2, 3 --> 2, 5 --> 2, 4 --> 1, 5 --> 1, 4 --> 3, 3 --> 5, 4 --> 5")
    pag = parse_graph(PAG, 5, "1 --> 2, 3 --> 2, 5 --> 2, 4 o-o 1, 5 o-o 1, 4 o-o 3, 3 o-o 5, 4 o-o 5")
    @test PAG(mag) == pag  # R10
end

@testset "true MAG" begin
    rng = Xoshiro(2)
    for _ in 1:50
        dag = random_dag(rng, 8, 0.3)
        observed = randperm(rng, 8)[1:5]
        mag = MAG(dag, observed)
        @test names(mag) == observed
        for (x, y) in combinations(1:5, 2)
            others = powerset(setdiff(1:5, x, y))
            @test all(others) do given
                d_separated(dag, observed[x], observed[y], observed[given]) ==
                isindependent(DSeparation(mag), x, y, given)
            end
            has_edge(mag, x, y) || continue
            @test (edge_mark(mag, y, x) === :tail) ==
                  has_path(dag, observed[x], observed[y])
        end
    end
end
