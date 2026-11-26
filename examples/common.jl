# Shared tools of the notebooks: the reference codes (Python scripts of references/) run as
# separate processes, their output shown as it comes, their results read back from npz
# files into Julia arrays.
using JSON
using NPZ

const EXAMPLES = @__DIR__
const DATA = joinpath(EXAMPLES, "data")

"""Python of the reference codes: FPSS_PYTHON, or the `python` of the environment from
which Jupyter was started (the conda environment of environment.yml)."""
python() = get(ENV, "FPSS_PYTHON", "python")

"""
    run_reference(script, params; output, force = false)

Run the script of references/ with the parameters `params` (a NamedTuple or a Dict,
written to JSON), show its output as it comes, and return its results, the arrays of the
npz file `output` in examples/data, as a Dict. The results are kept with their
parameters: a later call with the same parameters reads them back without running the
script, unless `force = true`.
"""
function run_reference(script, params; output, force::Bool = false)
    mkpath(DATA)
    out = joinpath(DATA, output)
    text = JSON.json(params)
    stored = out * ".json"
    if !force && isfile(out) && isfile(stored) && read(stored, String) == text
        println("$output: results of an earlier run with the same parameters")
        return npzread(out)
    end
    params_file = tempname() * ".json"
    write(params_file, text)
    err_file = tempname()
    path = joinpath(EXAMPLES, "references", script)
    cmd = pipeline(`$(python()) -u $path --params $params_file --output $out`;
                   stderr = err_file)
    try
        open(cmd) do io
            for line in eachline(io)
                println(line)
            end
        end
    catch e
        e isa ProcessFailedException || rethrow()
        lines = split(read(err_file, String), '\n')
        error("$script failed:\n" * join(lines[max(1, end - 30):end], '\n'))
    end
    warnings = strip(read(err_file, String))
    isempty(warnings) || println("(stderr of $script)\n", warnings)
    write(stored, text)
    npzread(out)
end

"""MSTM built by references/build_mstm.py, and its build tag."""
function mstm_status()
    ext = joinpath(EXAMPLES, "references", "ext")
    exe = joinpath(ext, Sys.iswindows() ? "mstm.exe" : "mstm")
    tag = joinpath(ext, "mstm.build")
    (; exe, built = isfile(exe), tag = isfile(tag) ? strip(read(tag, String)) : nothing)
end
