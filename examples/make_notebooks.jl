# Notebooks of the examples from their Literate sources (literate/*.jl), without outputs:
#     julia --project=examples examples/make_notebooks.jl
using Literate

for file in sort(readdir(joinpath(@__DIR__, "literate"); join = true))
    endswith(file, ".jl") || continue
    Literate.notebook(file, @__DIR__; execute = false, credit = false)
end
