using Test
using FPSS

@testset "FPSS" begin
    include("fields.jl")
    include("scalar.jl")
    include("reference.jl")
end
