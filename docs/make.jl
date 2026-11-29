# Documentation of FPSS.jl, from the root of the repository:
#     julia --project=docs -e 'using Pkg; Pkg.instantiate()'
#     julia --project=docs docs/make.jl
# The getting-started page is run at each build (CPU, a few seconds). The tutorials are
# the executed notebooks of examples/notebooks/, rendered with their stored outputs and
# not run again (they need the GPU and the reference codes; see the README).
using Documenter
using Literate
using JSON
using Base64
using FPSS

const DOCS = @__DIR__
const SRC = joinpath(DOCS, "src")
const NOTEBOOKS = joinpath(DOCS, "..", "examples", "notebooks")
const TUTORIALS = joinpath(SRC, "tutorials")
const REPO = "https://github.com/anscoil/FPSS.jl"
const PRETTY = get(ENV, "CI", "false") == "true"   # pretty URLs on the CI only

Literate.markdown(joinpath(DOCS, "literate", "getting_started.jl"), SRC;
                  documenter = true, credit = false)

# ---------------------------------------------------------------------------------------
# Executed notebooks to Markdown pages: markdown cells as they are, code cells as Julia
# blocks that Documenter does not run, outputs as text blocks or PNG figures.

text(x) = x isa AbstractVector ? join(x) : string(x)
strip_ansi(s) = replace(s, r"\e\[[0-9;]*[A-Za-z]" => "")

function fenced(io, lang, body)
    body = rstrip(body)
    isempty(body) && return
    fence = occursin("```", body) ? "~~~~" : "```"
    println(io, fence, lang, "\n", body, "\n", fence, "\n")
end

"""Display width of a PNG output, from its metadata (see examples/make_notebooks.jl)."""
function png_width(out)
    meta = get(get(out, "metadata", Dict()), "image/png", nothing)
    meta isa AbstractDict && haskey(meta, "width") ? meta["width"] : nothing
end

function write_output(io, out, name, k)
    kind = get(out, "output_type", "")
    if kind == "stream"
        fenced(io, "", strip_ansi(text(out["text"])))
    elseif kind in ("execute_result", "display_data")
        data = out["data"]
        if haskey(data, "image/png")
            file = "$(name)_$(k).png"
            png = base64decode(replace(text(data["image/png"]), r"\s" => ""))
            write(joinpath(TUTORIALS, "figures", file), png)
            width = png_width(out)
            if isnothing(width)
                println(io, "![](figures/$file)\n")
            else
                # Display size of the figure: raw HTML, whose path Documenter does not
                # rewrite, hence the level added by the pretty URLs
                src = (PRETTY ? "../" : "") * "figures/$file"
                println(io, "```@raw html\n<img src=\"$src\" width=\"$width\" alt=\"\">",
                        "\n```\n")
            end
        elseif haskey(data, "image/svg+xml")
            file = "$(name)_$(k).svg"
            write(joinpath(TUTORIALS, "figures", file), text(data["image/svg+xml"]))
            println(io, "![](figures/$file)\n")
        elseif haskey(data, "text/markdown")
            println(io, text(data["text/markdown"]), "\n")
        elseif haskey(data, "text/plain")
            fenced(io, "", strip_ansi(text(data["text/plain"])))
        end
    elseif kind == "error"
        fenced(io, "", strip_ansi(join(out["traceback"], "\n")))
    end
end

function notebook_page(path)
    name = splitext(basename(path))[1]
    nb = JSON.parsefile(path)
    page = joinpath(TUTORIALS, name * ".md")
    k = 0
    open(page, "w") do io
        println(io, "```@meta\nEditURL = \"$REPO/blob/main/examples/literate/$name.jl\"\n```\n")
        for cell in nb["cells"]
            if cell["cell_type"] == "markdown"
                println(io, text(cell["source"]), "\n")
            elseif cell["cell_type"] == "code"
                fenced(io, "julia", text(cell["source"]))
                for out in get(cell, "outputs", [])
                    write_output(io, out, name, k += 1)
                end
            end
        end
        println(io, "*Notebook: [`examples/notebooks/$name.ipynb`]($REPO/blob/main/",
                "examples/notebooks/$name.ipynb), from its source ",
                "[`examples/literate/$name.jl`]($REPO/blob/main/examples/literate/$name.jl).*")
    end
    title = String(strip(lstrip(first(filter(l -> startswith(l, "# "),
                                             split(text(nb["cells"][1]["source"]), "\n"))),
                                '#')))
    title => "tutorials/$name.md"
end

mkpath(joinpath(TUTORIALS, "figures"))
notebooks = isdir(NOTEBOOKS) ?
            sort(filter(f -> endswith(f, ".ipynb"), readdir(NOTEBOOKS; join = true))) :
            String[]
isempty(notebooks) && @warn "no executed notebook in examples/notebooks: no tutorial pages"
tutorials = map(notebook_page, notebooks)

makedocs(;
         modules = [FPSS],
         authors = "Nicolas Barré",
         sitename = "FPSS.jl",
         format = Documenter.HTML(; prettyurls = PRETTY,
                                  canonical = "https://anscoil.github.io/FPSS.jl",
                                  edit_link = "main", size_threshold = 2^22,
                                  size_threshold_warn = 2^20),
         doctest = false,
         checkdocs = :none,
         warnonly = [:missing_docs, :cross_references],
         pages = ["Home" => "index.md",
                  "Getting started" => "getting_started.md",
                  "Tutorials" => ["tutorials/index.md"; tutorials],
                  "Reference" => ["Fields and media" => "api/fields.md",
                                  "Components" => "api/components.md",
                                  "Permittivity" => "api/permittivity.md",
                                  "System and solvers" => "api/system.md",
                                  "New components" => "api/extending.md"]])

deploydocs(; repo = "github.com/anscoil/FPSS.jl", devbranch = "main")
