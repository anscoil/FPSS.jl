# Reference outputs of FluxOptics for the non-regression tests of FPSS (test/reference.jl).
# Run once with the environment of FluxOptics (branch krylov-resume-recycle), from FPSS:
#     julia --project=/path/to/FluxOptics.jl test/make_reference.jl
using FluxOptics
using Random
using Serialization

include("reference_cases.jl")

for (name, cases) in (("scalar", scalar_reference_cases),
                      ("vectorial", vectorial_reference_cases),
                      ("unidirectional", uni_reference_cases))
    path = joinpath(@__DIR__, "data", "$(name)_reference.jls")
    mkpath(dirname(path))
    serialize(path, cases(FluxOptics, Random))
    println("written: ", path)
end
