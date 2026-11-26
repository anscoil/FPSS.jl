# Notebooks of the examples from their Literate sources (literate/*.jl), in examples/:
#     julia --project=examples examples/make_notebooks.jl                     # without outputs
#     julia --project=examples examples/make_notebooks.jl --execute           # run, with outputs
#     julia --project=examples examples/make_notebooks.jl --execute 00 02     # some of them
# Executed notebooks run the reference codes: start from the activated conda environment
# (or set FPSS_PYTHON). The figures and printed outputs are stored in the notebooks.
using Literate

execute = "--execute" in ARGS
selected = filter(!=("--execute"), ARGS)
sources = filter(sort(readdir(joinpath(@__DIR__, "literate"); join = true))) do file
    endswith(file, ".jl") &&
        (isempty(selected) || any(s -> startswith(basename(file), s), selected))
end
isempty(sources) && error("no Literate source matches $(selected)")
for file in sources
    println(execute ? "Running " : "Converting ", basename(file))
    t = @elapsed Literate.notebook(file, @__DIR__; execute, credit = false)
    execute && println("  done in $(round(t; digits = 1)) s")
end
