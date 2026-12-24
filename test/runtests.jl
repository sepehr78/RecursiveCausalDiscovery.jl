using RecursiveCausalDiscovery
using Aqua
using Combinatorics: combinations, powerset
using Graphs
using LinearAlgebra
using Random
using SpecialFunctions: erfc, gamma_inc
using Statistics
using Tables
using Test

const RCD = RecursiveCausalDiscovery

include("ground_truth.jl")

@testset "RecursiveCausalDiscovery" begin
    @testset "algorithms" include("algorithms.jl")
    @testset "orientation" include("orientation.jl")
    @testset "latent variables" include("latent_variables.jl")
    @testset "background knowledge" include("knowledge.jl")
    @testset "CI tests" include("ci_tests.jl")
    @testset "missing values" include("missing_values.jl")
    @testset "score" include("score.jl")
    @testset "removal orders" include("rol_hc.jl")
    @testset "graphs and tables" include("graphs.jl")
    @testset "same results as in Python" include("reference.jl")
    @testset "code quality" include("quality.jl")
end
