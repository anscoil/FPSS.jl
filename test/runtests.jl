using Test
using FPSS

@testset "FPSS" begin
    include("fields.jl")
    include("scalar.jl")
    include("vectorial.jl")
    include("solvers.jl")
    include("gradient.jl")
    include("unidirectional.jl")
    include("smoothing.jl")
    include("reference.jl")
end
