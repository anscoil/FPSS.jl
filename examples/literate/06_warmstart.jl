# # Warm start on nearby problems
#
# An optimization, or a fine sweep of a parameter, solves many close problems one after
# the other. FPSS solves its fixed point as a correction of the current state, so that
# the solution of the previous problem is a free initial guess for the next one. The
# other two methods of the previous notebooks have no such shortcut. A modal method must
# compute again the eigenmodes of every layer that has changed. A time-domain solver can
# start from the fields of the previous problem, but it must still let the transient of
# the change decay before the fields settle again. This notebook measures what the warm
# start of FPSS brings, from a single pillar to the random supercell of 100 pillars on
# which FDTDX was faster in notebook 05.
#
# **Sequences of problems.** Each sequence starts from a layout and holds five more
# problems; from one problem to the next, every pillar turns by its own random angle,
# drawn from a normal law of zero mean and standard deviation δ, as in the steps of an
# optimization. The steps δ range from 0.02°, the end of a gradient descent, to 2°.
# Three layouts are used: a unit cell of one pillar at θ = 0, the diagonal supercell of
# 5 × 5 pillars of notebook 05, and its random supercell of 10 × 10 pillars.
#
# **Measures.** Each problem is solved twice by GMRES-DR, from a zero state (cold) and
# from the solution of the previous problem (warm), for a single input polarization,
# along x: the warm start acts on each polarization alike, and the times below are those
# of one solve, half of those of notebook 05, which solved both polarizations. For the
# comparison to hold at equal accuracy, the warm solve aims at the absolute residual
# that the cold solve reaches on the same problem, that is, the relative tolerance 10⁻⁴
# times the norm of its right-hand side. The largest difference between the zero orders
# of the two solves, ΔT, checks that the two reach the same solution. The figures and the
# table give means over the five steps of each sequence; the first problem, the same for
# both solves, is left out.
#
# **Settings.** Those of notebook 05: 20 nm pixels, 456 slices, reference index
# 1.4 + 0.1i, GMRES-DR with a basis of 120 vectors stored in half precision, single
# precision. The random 10 × 10 supercell stores one plane every ten slices, so that it
# fits on a GPU of 12 GB, and its cold solves, 4.5 minutes each, are made for the first
# and the last problem only: for the other four, a single product gives the norm of the
# right-hand side, which sets the target of the warm solve.
#
# **Runs.** The unit cells are computed here on the CPU, in about a minute. With the GPU
# (`--gpu`), the diagonal supercells are computed here too, in about twelve minutes. The
# random supercells take about an hour; they come from the runs of the paper, stored
# in `warmstart/stored/`, and are computed again with COMPUTE_STORED = true. The results
# computed here are kept in `data/`, from which a later run reads them.

const DEVICE = Symbol(get(ENV, "FPSS_DEVICE", "cpu"))   # :gpu: FPSS_DEVICE=gpu, see make_notebooks.jl
const LIVE = DEVICE === :gpu       # the diagonal supercells, computed here
const COMPUTE_STORED = false       # true: also the random supercells (1 h, GPU)

using FPSS
using CairoMakie
using FFTW
using LinearAlgebra
using Printf
include("common.jl")
include(joinpath("pillars", "pillars.jl"))
include(joinpath("supercells", "supercells.jl"))
include(joinpath("warmstart", "warmstart.jl"))
include(joinpath("warmstart", "notebook.jl"))
if DEVICE === :gpu
    using CUDA
end
device = DEVICE === :gpu ? CUDA.cu : identity
release = DEVICE === :gpu ? () -> CUDA.reclaim() : () -> nothing
FFTW.set_num_threads(1)
BLAS.set_num_threads(1)
set_theme!(fontsize = 15, Axis = (; titlefont = :regular))
println("FPSS on the ", LIVE ? "GPU" : "CPU (stored supercells)", ", ",
        Threads.nthreads(), " Julia threads")

# ## The runs

δs = WARMSTART["deltas"]
results = Dict{Symbol, Dict{Float64, Any}}(case => Dict() for case in
                                           (:unit, :diagonal, :random))
for δ in δs["unit"]                                     # CPU
    results[:unit][δ] = warm_result(:unit, δ; compute = true)
end
for δ in δs["diagonal"]                                 # GPU
    results[:diagonal][δ] = warm_result(:diagonal, δ; compute = LIVE, device,
                                        graph = LIVE, release)
end
for δ in δs["random"]                                   # stored, or GPU
    results[:random][δ] = warm_result(:random, δ; compute = COMPUTE_STORED && LIVE,
                                      store = true, device, graph = LIVE, release)
end
warm_table(results)

# On every layout and at every step, the warm solves reach the solution of the cold ones:
# their zero orders differ by less than 10⁻⁴, the accuracy set by the tolerance. They
# need fewer products, from a modest saving on the unit cell to a large one on the random
# supercell, where the products from a zero state are the most numerous.

gain_figure(results)

# The gain grows as the step shrinks, and it grows with the cost of the cold solve. The
# solution of the previous problem leaves, in the new one, a residual proportional to the
# step, so that each decade less of step spares the solver one decade of residual. The
# value of that decade is the cost of a decade in a cold solve, which is that of its slow
# modes: about ten products for the unit cell, about a hundred for the diagonal
# supercell, and about four hundred for the random one. On the random supercell, the
# warm start divides the products by 14 at 0.02°, by 8.6 at 0.05°, by 4 at 0.2° and
# still by 1.8 at 2°; on the unit cell, by 2 at most. The warm start thus pays most where it is most needed,
# on the long solves of large and disordered structures, and in the small steps that end
# an optimization.

# ## The random supercell against FDTDX
#
# In notebook 05, FDTDX solved the random 10 × 10 supercell nearly three times faster
# than FPSS from a zero state. Within a sequence of nearby problems, the comparison
# changes. All the times below are those of one input polarization, along x; that of
# FDTDX is its run of notebook 05 for this input, 4736 of its 10425 time steps for both
# polarizations.

fdtdx_random = read_stored(fdtdx_name(:random, 10, 30, SUPERCELLS["fdtdx"]["dft_tol"]))
t_fdtdx = fdtdx_random["t_solve"] * fdtdx_random["steps"][1] / sum(fdtdx_random["steps"])
t_cold = step_mean(results[:random][first(δs["random"])]["cold_time"])
@printf("time of a solve, input along x: FPSS from zero %.0f s, FDTDX %.0f s\n", t_cold,
        t_fdtdx)
random_time_figure(results[:random], t_cold, t_fdtdx)

# From the solution of the previous problem, FPSS solves the random supercell in 18 s for
# steps of 0.02°, 30 s for 0.05° and 64 s for 0.2°, against about 108 s for FDTDX: 6,
# 3.6 and 1.7 times faster. Only for steps of 2° does FDTDX remain faster. The time of FDTDX is
# here that of a run from zero; how much a time-domain solver gains by starting from the
# previous fields is not measured in this notebook, but it must still wait for the decay
# of the transient that the change of the structure starts.

# ## Perspectives
#
# These results are a first measure, on random steps, and several directions remain.
# The steps of a real optimization follow a gradient, and their size changes along the
# descent, from large at the start to small near the optimum, where the warm start pays
# most. The gradient itself needs an adjoint solve, a second fixed point of the same
# cost, which can start in the same way from the adjoint solution of the previous step.
# Finally, the warm start carries over only the solution; the Krylov space can be carried
# over too. At the end of a solve, GMRES-DR holds 80 harmonic Ritz vectors that
# approximate its slowest modes, and these modes change little from one problem to the
# next. Recycling them, as GCRO-DR does, would spare the next solve the products by which
# it rebuilds them, the costly part of a cold solve, and is the most promising extension
# of this study.
