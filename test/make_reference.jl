# Reference outputs of FluxOptics for the non-regression tests of FPSS (test/reference.jl).
# Run once with the environment of FluxOptics (branch krylov-resume-recycle), from FPSS:
#     julia --project=/path/to/FluxOptics.jl test/make_reference.jl
using FluxOptics
using Random
using Serialization

include("reference_cases.jl")

path = joinpath(@__DIR__, "data", "scalar_reference.jls")
mkpath(dirname(path))
serialize(path, scalar_reference_cases(FluxOptics, Random))
println("written: ", path)
