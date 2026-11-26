# Non-regression against FluxOptics: outputs of test/make_reference.jl, compared to
# rounding (relative 1e-6 in norm). Skipped without the reference file.
module ReferenceTests

using Test
using LinearAlgebra
using Random
using Serialization
using FPSS

include("reference_cases.jl")

function compare(path, cases)
    if isfile(path)
        ref = deserialize(path)
        out = cases(FPSS, Random)
        for name in sort(collect(keys(ref)))
            @testset "$name" begin
                for f in keys(ref[name])
                    a, b = getfield(out[name], f), getfield(ref[name], f)
                    @test norm(a - b) <= 1e-6 * norm(b)
                end
            end
        end
    else
        @info "No reference outputs of FluxOptics ($path): run test/make_reference.jl"
        @test_skip false
    end
end

@testset "non-regression against FluxOptics" begin
    @testset "scalar" begin
        compare(joinpath(@__DIR__, "data", "scalar_reference.jls"), scalar_reference_cases)
    end
    @testset "vectorial" begin
        compare(joinpath(@__DIR__, "data", "vectorial_reference.jls"),
                vectorial_reference_cases)
    end
    @testset "unidirectional" begin
        compare(joinpath(@__DIR__, "data", "unidirectional_reference.jls"),
                uni_reference_cases)
    end
end

end
