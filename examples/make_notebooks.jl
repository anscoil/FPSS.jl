# Notebooks of the examples from their Literate sources (literate/*.jl), in examples/:
#     julia --project=examples examples/make_notebooks.jl                  # all, without outputs
#     julia --project=examples examples/make_notebooks.jl 01               # some, without outputs
#     julia --project=examples examples/make_notebooks.jl --execute 00 01  # run, with outputs
#     julia --project=examples examples/make_notebooks.jl --execute --gpu 01
# The arguments that are not options select the sources by the start of their name.
# --gpu runs the computations of the notebooks on the GPU (FPSS_DEVICE=gpu, which the
# notebooks read; CUDA must be in examples/Project.toml). In Jupyter, start it with
# FPSS_DEVICE=gpu set, or change DEVICE at the top of the notebook.
# Executed notebooks run the reference codes: start from the activated conda environment
# (or set FPSS_PYTHON). The figures and printed outputs are stored in the notebooks, which
# are also copied to examples/notebooks/ (tracked in git, rendered by the documentation).
using Literate
using JSON

# The figures of Makie are stored twice in an executed notebook, as image/png and as an
# HTML <img> of the same PNG: the copy kept in notebooks/ drops the HTML one
function drop_html_images!(path)
    nb = JSON.parsefile(path)
    for cell in nb["cells"], out in get(cell, "outputs", [])
        data = get(out, "data", nothing)
        (data isa AbstractDict && haskey(data, "image/png") && haskey(data, "text/html")) ||
            continue
        # The HTML copy carries the display size of the figure, half its pixels at the
        # resolution of CairoMakie: it is kept as the metadata of the PNG
        html = data["text/html"]
        html = html isa AbstractVector ? join(html) : string(html)
        w = match(r"width=['\"]?(\d+)", html)
        h = match(r"height=['\"]?(\d+)", html)
        if !isnothing(w) && !isnothing(h)
            haskey(out, "metadata") || (out["metadata"] = Dict{String, Any}())
            out["metadata"]["image/png"] = Dict("width" => parse(Int, w[1]),
                                                "height" => parse(Int, h[1]))
        end
        delete!(data, "text/html")
    end
    # Indented as Jupyter writes notebooks (one space), so that a notebook rewritten here or
    # saved from Jupyter has the same format and git shows readable diffs
    open(path, "w") do io
        JSON.print(io, nb, 1)
        println(io)
    end
end

const OPTIONS = ("--execute", "--gpu")
for a in ARGS
    startswith(a, "--") && !(a in OPTIONS) &&
        error("unknown option $a; options: $(join(OPTIONS, ", "))")
end
execute = "--execute" in ARGS
"--gpu" in ARGS && (ENV["FPSS_DEVICE"] = "gpu")
selected = filter(a -> !startswith(a, "--"), ARGS)
sources = filter(sort(readdir(joinpath(@__DIR__, "literate"); join = true))) do file
    endswith(file, ".jl") &&
        (isempty(selected) || any(s -> startswith(basename(file), s), selected))
end
isempty(sources) && error("no Literate source matches $(selected)")
for file in sources
    println(execute ? "Running " : "Converting ", basename(file))
    t = @elapsed Literate.notebook(file, @__DIR__; execute, credit = false)
    execute || continue
    println("  done in $(round(t; digits = 1)) s")
    # Executed notebooks are also kept in notebooks/ (tracked), from which the
    # documentation renders the tutorials
    name = splitext(basename(file))[1] * ".ipynb"
    mkpath(joinpath(@__DIR__, "notebooks"))
    cp(joinpath(@__DIR__, name), joinpath(@__DIR__, "notebooks", name); force = true)
    drop_html_images!(joinpath(@__DIR__, "notebooks", name))
end
