# The files in `data` have small data sets, and what version 0.4.0 of the Python package
# `rcd` learns from them with the default settings.

parse_value(text) = isempty(text) ? missing : something(tryparse(Float64, text), text)

function read_data(name)
    lines = split.(readlines(joinpath(@__DIR__, "data", "$name.csv")), ',')
    columns = map(i -> [parse_value(line[i]) for line in lines[2:end]], eachindex(lines[1]))
    return NamedTuple{Tuple(Symbol.(lines[1]))}(columns)
end

function draw_edges(graph)
    position = Dict(name => i for (i, name) in enumerate(names(graph)))
    rows = sort(edge_table(graph); by = row -> minmax(position[row.a], position[row.b]))
    return join(["$(row.a) $(row.edge) $(row.b)" for row in rows], ", ")
end

tests = Dict("FisherZ" => FisherZ, "ChiSquare" => ChiSquare, "GTest" => GTest)
algorithms = Dict(string(a) => a for a in (RSLD(), RSLW(3), MARVEL(), LMARVEL()))
algorithms = merge(algorithms, Dict("ROLHC()" => ROLHC()))
learners = Dict("skeleton" => learn_skeleton, "cpdag" => learn_cpdag, "pag" => learn_pag)

for line in eachline(joinpath(@__DIR__, "data", "graphs.txt"))
    setting, edges = split(line, ": "; keepempty = true)
    data, test, algorithm, kind = split(setting)
    @testset "$setting" begin
        @test draw_edges(learners[kind](tests[test](read_data(data)), algorithms[algorithm])) ==
              edges
    end
end
