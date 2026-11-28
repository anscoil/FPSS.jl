# The diagonal supercell of 15 × 15 copies (size study of notebook 05), outside the
# notebook: an estimate of the memory first, then the solve, kept in data/ and, with
# --store, written to supercells/stored/ for the notebook. GPU only.
#
#   julia -t auto --project=examples examples/supercells/size_m15.jl estimate
#   julia -t auto --project=examples examples/supercells/size_m15.jl fpss [--store]
#   julia -t auto --project=examples examples/supercells/size_m15.jl fpss-series [--store]
#   julia -t auto --project=examples examples/supercells/size_m15.jl fdtdx [--store]
#
# Memory. The 120-vector basis of the notebook does not fit at 15 × 15: the unknown grows
# with the area, to 38 million complex numbers (153 MB per vector in half precision), and
# the basis alone would take 18 GB. FPSS therefore runs with GMRES-DR(60, 40) and one
# plane stored every ten slices instead of five, which halves each vector; the estimate,
# from the runs of the paper at 10 × 10, is 9.0 GB on the GPU and about 7 GB on the host
# (the permittivity of the 456 slices is painted there). The script stops before the solve
# if the free memory is short. A smaller basis needs more products: at 10 × 10, 60 vectors
# take about 30 % more than 120. To compare like with like, `fpss-series` solves the
# 2 × 2, 5 × 5 and 10 × 10 supercells with the same settings (about 10 min).
#
# FDTDX needed 5.5 GB at 10 × 10, hence about 12.4 GB at 15 × 15, more than the 11.7 GB of
# the GPU of the paper: the run is attempted, and its failure for lack of memory is
# reported without stopping anything else. Run FDTDX after FPSS, in a separate command.
#
# Times on the GPU of the paper (RTX 4070), extrapolated: FPSS about 25 min, FDTDX about
# 12 min if it fits.

const MODE = isempty(ARGS) ? "estimate" : first(ARGS)
const STORE = "--store" in ARGS
MODE in ("estimate", "fpss", "fpss-series", "fdtdx") ||
    error("mode: estimate, fpss, fpss-series or fdtdx")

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

const M = 15
const SETTINGS = (; memory = 60, deflation = 40, step = 10)
const TAG = "_gmresdr$(SETTINGS.memory)_step$(SETTINGS.step)"

"""
GPU memory of FPSS (GiB) for an m × m diagonal supercell at 30 pixels per cell and 456
slices, fitted on the runs of the paper at 10 × 10 (GMRES-DR with 40, 60 and 120 vectors
at step 5, 120 at step 10, within 0.05 GiB): a fixed part and 68 MB per vector at step
5, both in proportion to the area, the vectors and part of the rest in inverse proportion
to the step.
"""
fpss_gpu_GiB(m; step, memory) =
    (m / 10)^2 * (1.56 + 1.04 * 5 / step + memory * 0.0634 * 5 / step)

"""Host memory (GiB) of the permittivity of the slices: Kottke's tensors, 5 Float64 per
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
    for m in (10, M)
        @printf("%2d × %-2d FPSS, 120 vectors, step 5: %5.1f GiB\n", m, m,
                fpss_gpu_GiB(m; step = 5, memory = 120))
        @printf("        FPSS, %d vectors, step %d: %5.1f GiB (host %.1f GiB)\n",
                SETTINGS.memory, SETTINGS.step,
                fpss_gpu_GiB(m; SETTINGS.step, SETTINGS.memory), fpss_host_GiB(m, num))
        @printf("        FDTDX: %5.1f GiB\n", fdtdx_gpu_GiB(m))
    end
end

"""Stops if the estimate exceeds 92 % of the free memory, on the GPU or the host."""
function check_memory(m)
    gpu, host = fpss_gpu_GiB(m; SETTINGS.step, SETTINGS.memory), fpss_host_GiB(m, num)
    @printf("%d × %d: estimated %.1f GiB on the GPU (%.1f free), ", m, m, gpu,
            free_gpu_GiB())
    @printf("%.1f GiB on the host (%.1f free)\n", host, free_host_GiB())
    gpu < 0.92 * free_gpu_GiB() ||
        error("not enough GPU memory: close what uses the GPU, or lower SETTINGS.memory")
    host < 0.92 * free_host_GiB() || error("not enough host memory")
end

function fpss(m)
    check_memory(m)
    name = fpss_name(:diagonal, m, 30, IM0, num.rtol) * TAG
    d = supercell_case(name; compute = true, store = STORE) do
        warm_up_supercell(p, num; device = cu, graph = true, release = CUDA.reclaim)
        res = try
            solve_supercell(p, num, :diagonal, m; device = cu, graph = true,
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

function fdtdx(m)
    # No CUDA call here: a CUDA context in this process would take GPU memory from FDTDX
    @printf("FDTDX %d × %d: estimated %.1f GiB (11.7 GiB on the GPU of the paper)\n", m,
            m, fdtdx_gpu_GiB(m))
    name = fdtdx_name(:diagonal, m, 30, SUPERCELLS["fdtdx"]["dft_tol"])
    d = try
        supercell_case(name; compute = true, store = STORE) do
            summarize(fdtdx_supercell(p, :diagonal, m), p)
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

if MODE == "estimate"
    estimate()
elseif MODE == "fpss"
    fpss(M)
elseif MODE == "fpss-series"
    foreach(fpss, (2, 5, 10))
else
    fdtdx(M)
end
