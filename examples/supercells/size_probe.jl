# Supercells of the size study of notebook 05, outside the notebook, to compare the times
# of FPSS and FDTDX with the same solver for every size: an estimate of the memory first,
# then the solves, kept in data/ and, with --store, written to supercells/stored/ for the
# notebook. GPU only.
#
#   julia -t auto --project=examples examples/supercells/size_probe.jl estimate
#   julia -t auto --project=examples examples/supercells/size_probe.jl fpss 10 12 13
#   julia -t auto --project=examples examples/supercells/size_probe.jl fdtdx 12 13
#   (add --store to write the results to stored/)
#
# Random layouts (--layout=random): the diagonal layout becomes smoother as m grows (the
# angle turns by 180°/m from one copy to the next), so that its products mix the effect
# of the size with that of the layout. The random layouts keep the angle set k·180°/10 at
# every size; with --draws=N, N independent draws per size (random_1 .. random_N), for
# the small sizes, where a single draw of 4 or 25 pillars is not representative. The
# 10 × 10 point is the random layout of the notebook (stored for both codes).
#
#   ... size_probe.jl fpss 2 5 --layout=random --draws=3 --store       (about 4 min)
#   ... size_probe.jl fpss 12 13 --layout=random --store               (about 45 min)
#   ... size_probe.jl fdtdx 2 5 --layout=random --draws=3 --store      (about 10 min)
#   ... size_probe.jl fdtdx 12 13 --layout=random --store              (about 20 min)
#   julia -t auto --project=examples examples/supercells/size_probe.jl random
#   julia -t auto --project=examples examples/supercells/size_probe.jl fdtdx-random --store
#   julia -t auto --project=examples examples/supercells/size_probe.jl timing
#   julia -t auto --project=examples examples/supercells/size_probe.jl relax30 --store
#
# The last command checks the stored random layout of notebook 05 (a run of the paper,
# with FluxOptics) against FPSS, with the settings of the notebook (one plane every five
# slices, 10.2 GB): products, time, zero order, efficiencies and deviation D. It writes
# nothing to stored/ (about 11 min). The command fdtdx-random solves the random layout
# with FDTDX again (about 5 min), so that its stored GPU memory is measured as in the
# notebook (the stored run of the paper was measured on the whole device). The command
# timing solves the diagonal 10 × 10 supercell at 30 nm (20 pixels per cell) with the
# tolerances 10⁻³ and 10⁻⁴, one after the other in this process, and prints the time of
# each polarization and per product, to check the time of the strict run of the notebook
# (142 s for 1114 products, against 53 s for 680 at 10⁻³ in the paper). About 4 min.
# The command relax30 computes again the strict run at 30 nm of the accuracy study
# outside the notebook, where its time was 142 s against 81 s here, and stores it.
#
# Memory. The basis of 120 vectors of the notebook, one plane stored every five slices,
# reaches the 11.7 GB of the GPU of the paper just above 10 × 10. A smaller basis would
# need more products and bias the comparison; the storage step does not change the
# products (612 and 589 at step 10 against 615 and 599 at step 5, at 10 × 10 in the runs
# of the paper), only the interpolation between the stored planes. FPSS therefore keeps
# GMRES-DR(120, 80) and stores one plane every ten slices, which halves each vector:
# 8.5 GB at 12 × 12 and 9.9 GB at 13 × 13. The 10 × 10 run at step 10 calibrates the time
# against the notebook (294 s against 270 s in the paper). FDTDX needs 7.9 GB at 12 × 12
# and 9.3 GB at 13 × 13, and does not fit at 15 × 15 (12.4 GB). Each solve stops before
# it starts if the estimate exceeds 92 % of the free memory (FPSS), or fails without
# stopping the next ones (FDTDX). Run FDTDX in a separate command, after FPSS.
#
# Times on the GPU of the paper, extrapolated: FPSS 5, 9 and 12 min at 10, 12 and 13;
# FDTDX 7 and 9 min at 12 and 13.

const MODE = isempty(ARGS) ? "estimate" : first(ARGS)
const STORE = "--store" in ARGS
const SIZES = [parse(Int, a) for a in ARGS[2:end] if all(isdigit, a)]
"""Value of the option --name=value of the command line, or default."""
function option(name, default)
    for a in ARGS
        startswith(a, "--$name=") && return split(a, "="; limit = 2)[2]
    end
    default
end
const LAYOUTS = let layout = option("layout", "diagonal"),
                    draws = parse(Int, option("draws", "1"))
    layout in ("diagonal", "random") || error("--layout=diagonal or --layout=random")
    layout == "diagonal" ? [:diagonal] : [Symbol("random_", d) for d in 1:draws]
end
const MODES = ("estimate", "fpss", "fdtdx", "random", "fdtdx-random", "timing", "relax30")
MODE in MODES || error("mode: " * join(MODES, ", "))
MODE in ("estimate", "random", "fdtdx-random", "timing", "relax30") || !isempty(SIZES) ||
    error("give the sizes m, e.g. fpss 10 12 13")

using FPSS
using CUDA
using FFTW
using LinearAlgebra
using Printf
const EX = joinpath(@__DIR__, "..")
include(joinpath(EX, "common.jl"))
include(joinpath(EX, "pillars", "pillars.jl"))
include(joinpath(EX, "supercells", "supercells.jl"))
include(joinpath(EX, "supercells", "notebook.jl"))
FFTW.set_num_threads(1)
BLAS.set_num_threads(1)

const SETTINGS = (; memory = 120, deflation = 80, step = 10)
const TAG = "_step$(SETTINGS.step)"

"""
GPU memory of FPSS (GiB) for an m × m diagonal supercell at 30 pixels per cell and 456
slices, fitted on the runs of the paper at 10 × 10 (GMRES-DR with 40, 60 and 120 vectors
at step 5, 120 at step 10, within 0.05 GiB): a fixed part and 68 MB per vector at step
5, both in proportion to the area, the vectors and part of the rest in inverse proportion
to the step.
"""
fpss_gpu_GiB(m; step, memory) =
    (m / 10)^2 * (1.56 + 1.04 * 5 / step + memory * 0.0634 * 5 / step)

"""Host memory (GiB) of the permittivity of the slices: smoothed tensors, 5 Float64 per
pixel and slice, twice for the copies made while building the systems."""
fpss_host_GiB(m, num) = 2 * (m * num.Nx)^2 * num.nz * 40 / 2^30

fdtdx_gpu_GiB(m) = 5.51 * (m / 10)^2          # 5.51 GiB at 10 × 10 (nvidia-smi)

"""Free and total memory of the GPU (bytes), whatever the version of CUDA.jl."""
function gpu_info()
    for info in (() -> CUDA.memory_info(), () -> CUDA.Mem.info())
        try
            return info()
        catch
        end
    end
    (NaN, NaN)
end
free_gpu_GiB() = gpu_info()[1] / 2^30
gpu_memory() = (gpu_info()[2] - gpu_info()[1]) / 2^30      # in use, pool included
free_host_GiB() = Sys.free_memory() / 2^30

p = pillar(:scalloped)
IM0 = SUPERCELLS["fpss"]["im_n0"]
num = merge(supercell_numerics(; memory = SETTINGS.memory,
                               deflation = SETTINGS.deflation),
            (; step = SETTINGS.step))

function estimate()
    @printf("GPU: %s, %.1f GiB free; host: %.1f GiB free\n", CUDA.name(CUDA.device()),
            free_gpu_GiB(), free_host_GiB())
    for m in (10, 12, 13, 14, 15)
        @printf("%2d × %-2d FPSS, 120 vectors, step 5: %5.1f GiB\n", m, m,
                fpss_gpu_GiB(m; step = 5, memory = 120))
        @printf("        FPSS, %d vectors, step %d: %5.1f GiB (host %.1f GiB)\n",
                SETTINGS.memory, SETTINGS.step,
                fpss_gpu_GiB(m; SETTINGS.step, SETTINGS.memory), fpss_host_GiB(m, num))
        @printf("        FDTDX: %5.1f GiB\n", fdtdx_gpu_GiB(m))
    end
end

"""Stops if the estimate exceeds 92 % of the free memory, on the GPU or the host."""
function check_memory(m; settings = num)
    gpu = fpss_gpu_GiB(m; settings.step, settings.memory)
    host = fpss_host_GiB(m, settings)
    @printf("%d × %d: estimated %.1f GiB on the GPU (%.1f free), ", m, m, gpu,
            free_gpu_GiB())
    @printf("%.1f GiB on the host (%.1f free)\n", host, free_host_GiB())
    gpu < 0.92 * free_gpu_GiB() ||
        error("not enough GPU memory for $m × $m: close what uses the GPU")
    host < 0.92 * free_host_GiB() || error("not enough host memory")
end

function fpss(m, layout = :diagonal)
    check_memory(m)
    name = fpss_name(layout, m, 30, IM0, num.rtol) * TAG
    d = supercell_case(name; compute = true, store = STORE) do
        warm_up_supercell(p, num; device = cu, graph = true, release = CUDA.reclaim)
        res = try
            solve_supercell(p, num, layout, m; device = cu, graph = true,
                            release = CUDA.reclaim, gpu_memory)
        catch err
            err isa CUDA.OutOfGPUMemoryError || rethrow()
            error("$name: out of GPU memory, the estimate was too low")
        end
        merge(summarize(res, p), Dict{String, Any}("t_eps" => res.t_eps))
    end
    @printf("%s: %d, %d products, %.0f s, |R+T-1| %.1e, GPU %.1f GiB\n", name,
            d["products"]..., d["t_solve"], d["energy"], d["gpu_GB"])
    d
end

function fdtdx(m, layout = :diagonal)
    # No CUDA call here: a CUDA context in this process would take GPU memory from FDTDX
    @printf("FDTDX %d × %d: estimated %.1f GiB (11.7 GiB on the GPU of the paper)\n", m,
            m, fdtdx_gpu_GiB(m))
    flush(stdout)
    name = fdtdx_name(layout, m, 30, SUPERCELLS["fdtdx"]["dft_tol"])
    d = try
        supercell_case(name; compute = true, store = STORE) do
            summarize(fdtdx_supercell(p, layout, m), p)
        end
    catch err
        println("FDTDX $m × $m failed (out of GPU memory if RESOURCE_EXHAUSTED above):")
        println(first(sprint(showerror, err), 2000))
        return nothing
    end
    @printf("%s: %d, %d steps, %.0f s, |R+T-1| %.1e, GPU peak %.1f GiB\n", name,
            d["steps"]..., d["t_solve"], d["energy"], get(d, "gpu_GB", NaN))
    d
end

"""The random layout with the settings of the notebook, against its stored result."""
function random_check()
    nb = supercell_numerics()                    # notebook: step 5, GMRES-DR(120, 80)
    check_memory(10; settings = nb)
    name = fpss_name(:random, 10, 30, IM0, nb.rtol)
    unit = read_stored(unit_fpss_name(30, IM0))["T"]
    d = supercell_case(name * "_check"; compute = true) do
        warm_up_supercell(p, nb; device = cu, graph = true, release = CUDA.reclaim)
        res = solve_supercell(p, nb, :random, 10; device = cu, graph = true,
                              release = CUDA.reclaim, gpu_memory)
        summarize(res, p; unit)
    end
    ref = read_stored(name)
    @printf("random 10 × 10        %12s %9s %9s\n", "products", "time (s)", "GPU (GB)")
    for (label, r) in (("stored (FluxOptics)", ref), ("FPSS, now", d))
        @printf("%-21s %12s %9.0f %9.1f\n", label, @sprintf("%d, %d", r["products"]...),
                r["t_solve"], r["gpu_GB"])
    end
    @printf("largest differences: zero order %.1e, efficiencies (x) %.1e, ",
            maximum(abs, d["T"] .- ref["T"]), maximum(abs, d["eff_x"] .- ref["eff_x"]))
    @printf("(circular) %.1e, D %.1e (RMS of D %.1e)\n",
            maximum(abs, d["eff_circ"] .- ref["eff_circ"]),
            maximum(abs, deviation(d) .- deviation(ref)), rms(deviation(ref)))
end

if MODE == "estimate"
    estimate()
elseif MODE == "random"
    random_check()
elseif MODE == "timing"
    for rtol in (1e-3, 1e-4)
        n20 = supercell_numerics(; Nx_cell = 20, rtol)
        warm_up_supercell(p, n20; device = cu, graph = true, release = CUDA.reclaim)
        res = solve_supercell(p, n20, :diagonal, 10; device = cu, graph = true,
                              release = CUDA.reclaim, gpu_memory)
        @printf("30 nm, rtol %g: %d, %d products; %.1f s and %.1f s (%.3f and %.3f s per ",
                rtol, res.products..., res.t_pol..., (res.t_pol ./ res.products)...)
        @printf("product); permittivity %.1f s\n", res.t_eps)
    end
elseif MODE == "relax30"
    let n20 = supercell_numerics(; Nx_cell = 20)
        name = fpss_name(:diagonal, 10, 20, IM0, n20.rtol)
        unit = read_stored(unit_fpss_name(20, IM0))["T"]
        warm_up_supercell(p, n20; device = cu, graph = true, release = CUDA.reclaim)
        res = solve_supercell(p, n20, :diagonal, 10; device = cu, graph = true,
                              release = CUDA.reclaim, gpu_memory)
        d = summarize(res, p; unit)
        @printf("%s: %d, %d products, %.1f s\n", name, d["products"]..., d["t_solve"])
        STORE && write_stored(name, d)
    end
elseif MODE == "fdtdx-random"
    let dft = SUPERCELLS["fdtdx"]["dft_tol"]
        unit = read_stored(unit_fdtdx_name(30, dft))["T"]
        d = supercell_case(fdtdx_name(:random, 10, 30, dft); compute = true,
                           store = STORE) do
            summarize(fdtdx_supercell(p, :random, 10), p; unit)
        end
        @printf("random, FDTDX: %d, %d steps, %.0f s, GPU peak %.1f GiB\n",
                d["steps"]..., d["t_solve"], get(d, "gpu_GB", NaN))
    end
elseif MODE == "fpss"
    foreach(((m, l),) -> fpss(m, l), Iterators.product(SIZES, LAYOUTS))
else
    foreach(((m, l),) -> fdtdx(m, l), Iterators.product(SIZES, LAYOUTS))
end
