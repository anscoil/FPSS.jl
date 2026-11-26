# Non-regression against FluxOptics: outputs of test/make_reference.jl, compared to
# rounding (relative 1e-6 in norm). Skipped without the reference file.
module ReferenceTests

using Test
using LinearAlgebra
using Random
using Serialization
using FPSS

include("reference_cases.jl")

const PATH = joinpath(@__DIR__, "data", "scalar_reference.jls")

@testset "non-regression against FluxOptics" begin
    if isfile(PATH)
        ref = deserialize(PATH)
        out = scalar_reference_cases(FPSS, Random)
        for name in sort(collect(keys(ref)))
            @testset "$name" begin
                for f in (:tE, :tdzE, :rE, :rdzE)
                    a, b = getfield(out[name], f), getfield(ref[name], f)
                    @test norm(a - b) <= 1e-6 * norm(b)
                end
            end
        end
    else
        @info "No reference outputs of FluxOptics ($PATH): run test/make_reference.jl"
        @test_skip false
    end
end

end
