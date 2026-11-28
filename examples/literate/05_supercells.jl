# # Supercells of scalloped pillars: FPSS against FDTDX
#
# A metasurface is usually designed in the locally periodic approximation: each pillar is
# assumed to respond as it would in a periodic array of identical pillars, that is, as its
# unit cell of notebook 04. In a real metasurface, however, the neighbors of a pillar are
# turned differently, and they change its response. A supercell of many pillars measures
# this change, and it is the natural test of an exact solver at the scale where modal
# methods become impractical.
#
# The supercell holds 10 × 10 scalloped pillars of notebook 04, in a periodic cell of
# 6 µm, lit from the substrate at normal incidence. Each pillar takes one of ten angles,
# 0, 18, …, 162°, in two layouts. In the diagonal layout, the angle grows along the
# diagonal, as in a geometric-phase deflector; in the random layout, it is drawn at random
# from the same ten angles. An elliptical pillar is a small birefringent plate: lit by a
# circularly polarized wave, it converts part of it into the opposite circular
# polarization, and this converted part comes out with a phase of 2θ when the pillar is
# turned by θ. This geometric phase, or Pancharatnam–Berry phase, is what a metasurface
# uses to shape a wavefront.
#
# **Reference.** No modal method handles 100 scalloped pillars, and the comparison is
# made with FDTDX, a finite-difference time-domain solver, which notebook 04 validated on
# the unit cells, with Kottke's tensor written at the positions of the Yee grid. Neither
# code is exact here: both have the discretization error of a grid of 20 nm, a few
# percent on a Jones matrix. What they should share is the physics of the supercell.
#
# **Local Jones matrices.** To compare the codes pillar by pillar, the transmitted field
# of the supercell is described by a pixelated model, one Jones matrix per pillar, uniform
# over its cell. These 100 matrices are fitted by least squares to the 137 diffraction
# orders that propagate in the air, in the norm of the transmitted power. The far field
# does not determine every component of the model, for instance a checkerboard of cells,
# whose orders are all evanescent; these components are taken from the unit cells, so
# that the fit is the smallest change of the unit cells that reproduces the far field. The
# deviation from the locally periodic approximation, D, is then the difference between
# the fitted matrix of a pillar and that of its unit cell, both computed by the same code
# on the same grid: D = T_fit − T_unit, a complex 2 × 2 matrix for each of the 100
# pillars. Their discretization errors largely cancel in D, which is the quantity that
# matters for the design of a metasurface.
#
# **Measures of agreement.** All the Jones matrices are zero-order transmissions,
# normalized so that |T_ij|² is a fraction of the incident power. The two codes are
# compared on D through the root mean square of D_FPSS − D_FDTDX over its 400 complex
# elements, written RMS ΔD, which is to be read against the root mean square of D itself.
# The far field is compared through the diffraction efficiencies, the fractions of the
# incident power carried by each of the 137 orders in the air, and Δη is the largest
# difference of an efficiency between the codes.
#
# **Settings.** FPSS runs the vectorial split step with the converged fixed point
# (vFPSS-S) on the GPU, in single precision, with 30 pixels per cell (20 nm) and 456
# slices, one stored every five. The reference index is 1.4 + 0.1i: its real part keeps
# the diffraction orders of the 6 µm cell away from grazing incidence (the closest is
# 0.43 % from it), and its imaginary part damps the slowest modes of the solver, as the
# section on the gauge shows. GMRES-DR stops at a relative residual of 10⁻⁴, with a
# Krylov basis of 120 vectors stored in half precision. Its cost is counted in products:
# a product is one application of the round trip of FPSS to a vector of the Krylov
# space, a forward pass then a backward pass through the 456 slices, and GMRES-DR makes
# one per iteration. On the GPU, each product replays a CUDA graph of the round trip.
# FDTDX uses the same pixel of 20 nm and stops when the zero orders change by less than
# 10⁻⁴ over a period.
#
# **Runs.** This notebook needs the GPU (`--gpu`): the diagonal supercell, the unit cells
# and the small supercells of the size study are computed here, in about fifteen minutes
# on the GPU of the paper (an RTX 4070 of 12 GB), and kept in `data/`. The random layout,
# the study of the gauge and that of the relaxation take several hours; their results come
# from the runs of the paper and are stored in `supercells/stored/`. With
# COMPUTE_STORED = true, they are computed again and the stored files rewritten. Without
# a GPU, the notebook reads every result from `supercells/stored/`.

const DEVICE = Symbol(get(ENV, "FPSS_DEVICE", "cpu"))   # :gpu: FPSS_DEVICE=gpu, see make_notebooks.jl
const LIVE = DEVICE === :gpu       # the runs of about fifteen minutes, computed here
const COMPUTE_STORED = false       # true: also the stored runs (several hours, GPU)

using FPSS
using CairoMakie
using FFTW
using LinearAlgebra
include("common.jl")
include(joinpath("pillars", "pillars.jl"))
include(joinpath("supercells", "supercells.jl"))
include(joinpath("supercells", "notebook.jl"))
if DEVICE === :gpu
    using CUDA
end
device = DEVICE === :gpu ? CUDA.cu : identity
release = DEVICE === :gpu ? () -> CUDA.reclaim() : () -> nothing
FFTW.set_num_threads(1)
BLAS.set_num_threads(1)
ntasks = min(6, Threads.nthreads())
set_theme!(fontsize = 15, Axis = (; titlefont = :regular))
println("FPSS on the ", LIVE ? "GPU" : "CPU (stored results)", ", ",
        Threads.nthreads(), " Julia threads")

# The memory in use on the GPU after a solve, which includes the pool of CUDA.jl, is an
# upper estimate of the peak.

function gpu_memory()
    DEVICE === :gpu || return NaN
    for info in (() -> CUDA.memory_info(), () -> CUDA.Mem.info())
        try
            free, total = info()
            return (total - free) / 2^30
        catch
        end
    end
    NaN
end

# ## The two layouts
#
# Each pillar is drawn by its cross-section at the mask, colored by its geometric phase
# 2θ. In the diagonal layout, the phase makes one full turn along each row and each
# column of the supercell, so that the converted light is deflected into the diffraction
# order (1, 1). The ten pillars of a given angle lie on an antidiagonal and, the supercell
# being periodic, they all have the same neighbors. In the random layout, every pillar
# has its own environment.

p = pillar(:scalloped)
layout_figure(p)

# ## The unit cells
#
# The unit cells at the ten angles are the references of the locally periodic
# approximation, and the prior of the fit. Each code computes them with its own settings
# and grid: FPSS on the CPU, FDTDX on the GPU.

const IM0 = SUPERCELLS["fpss"]["im_n0"]
const DFT = SUPERCELLS["fdtdx"]["dft_tol"]
unit = Dict("FPSS" => supercell_case(() -> fpss_unit(p; im = IM0, ntasks),
                                     unit_fpss_name(30, IM0); compute = LIVE)["T"],
            "FDTDX" => supercell_case(() -> fdtdx_unit(p), unit_fdtdx_name(30, DFT);
                                      compute = LIVE)["T"])
@printf("unit cells, FPSS against FDTDX: largest difference %.1e, RMS %.1e\n",
        maximum(abs, unit["FPSS"] .- unit["FDTDX"]), rms(unit["FPSS"] .- unit["FDTDX"]))

# The difference is taken on the complex elements of the Jones matrices at the ten
# angles. The two codes differ by a few 10⁻² on the unit cells, the error of a grid of
# 20 nm found in notebook 04. This difference is common to the unit cells and the
# supercell of each code, and it largely cancels in D.

# ## The diagonal supercell
#
# The supercell is first solved by FPSS, then by FDTDX, both on the GPU. The solve of
# FPSS is compiled beforehand on a small supercell, so that the time excludes the
# compilation.

num = supercell_numerics()
diagonal = Dict(
    "FPSS" => supercell_case(fpss_name(:diagonal, 10, 30, IM0, num.rtol);
                             compute = LIVE) do
        warm_up_supercell(p, num; device, graph = true, release)
        res = solve_supercell(p, num, :diagonal, 10; device, graph = true, release,
                              gpu_memory)
        summarize(res, p; unit = unit["FPSS"])
    end,
    "FDTDX" => supercell_case(fdtdx_name(:diagonal, 10, 30, DFT); compute = LIVE) do
        summarize(fdtdx_supercell(p, :diagonal, 10), p; unit = unit["FDTDX"])
    end)
lpa_figure(diagonal, unit)

# The figure shows, for an input polarized along x, the power that stays along x and the
# power converted to y by each pillar of the supercell, according to its fitted Jones
# matrix, against its angle, with the unit cells as lines. The ten pillars of a given
# angle are equivalent in this layout, and their markers overlap. In both codes, the
# pillars of the supercell depart from their unit cells by a few percent of power, and
# they depart in the same way: the markers of FPSS and FDTDX move together away from the
# lines of their own unit cells, although these lines differ between the codes.

# ## The random layout
#
# With neighbors of different orientations, every pillar has its own environment. This
# run is stored.

random = Dict(
    "FPSS" => supercell_case(fpss_name(:random, 10, 30, IM0, num.rtol);
                             compute = COMPUTE_STORED && LIVE, store = true) do
        res = solve_supercell(p, num, :random, 10; device, graph = true, release,
                              gpu_memory)
        summarize(res, p; unit = unit["FPSS"])
    end,
    "FDTDX" => supercell_case(fdtdx_name(:random, 10, 30, DFT);
                              compute = COMPUTE_STORED && LIVE, store = true) do
        summarize(fdtdx_supercell(p, :random, 10), p; unit = unit["FDTDX"])
    end)
compared = [:diagonal => (diagonal["FPSS"], diagonal["FDTDX"]),
            :random => (random["FPSS"], random["FDTDX"])]
deviation_figure(compared)

# The figure compares the deviation from the locally periodic approximation,
# D = T_fit − T_unit, as computed by the two codes. Each point is the real or imaginary
# part of one element of D, for one pillar, FPSS in abscissa and FDTDX in ordinate, so
# that the codes agree where the points lie on the diagonal. In the diagonal layout, D
# reaches about 6×10⁻², and the two codes agree on it pillar by pillar to a few 10⁻³,
# although their fitted Jones matrices differ by about 5×10⁻². In the random layout, D is
# several times larger, up to about 0.5, and the two codes again agree on it. The large
# deviations of the random layout are therefore physical, not numerical: with neighbors
# of different orientations, the response of a pillar is no longer that of its unit cell,
# and the locally periodic approximation fails at this contrast.

agreement_table(compared)

# The first two columns give the size of D in each code, its root mean square over the
# 100 pillars and the four elements of their Jones matrices. The next three compare the
# codes: the root mean square and the largest modulus of D_FPSS − D_FDTDX, and the
# correlation |⟨D_FPSS, D_FDTDX⟩| / (‖D_FPSS‖ ‖D_FDTDX‖), equal to 1 for proportional
# deviations. The difference between the codes is five times smaller than D in the
# diagonal layout and ten times smaller in the random one. The last two columns give the
# largest difference of a diffraction efficiency, for an input along x and a circular
# one: the far field of the two codes agrees to between 1 and 2×10⁻² on every order.
#
# For a circular input, the diagonal layout sends nearly all the light into two orders:
# the zero order, 52 % of the incident power with FPSS and 54 % with FDTDX, and the order
# (1, 1), deflected by the geometric phase, 44 % and 42 %; no other order exceeds 10⁻³.
# The random layout spreads the light over all the orders, and the figure below compares
# their efficiencies one by one.

efficiency_figure(random["FPSS"], random["FDTDX"])

# Apart from the zero order, which carries 62 % of the power, the efficiencies range from
# 10⁻⁵ to a few percent, and the two codes agree on them to about 5 % in relative terms
# down to 10⁻³, and to about 10 % down to 10⁻⁴, below which the differences are a few
# 10⁻⁵ of the incident power.

#-

for (layout, (a, b)) in compared
    @printf("%-8s power not explained by a pixelated model: FPSS %.2f %%, FDTDX %.2f %%\n",
            layout, 100 * maximum(a["residual"]), 100 * maximum(b["residual"]))
end

# In the diagonal layout, the pixelated model reproduces the far field exactly: the fit
# leaves no residual. In the random layout, about 1 % of the transmitted power cannot be
# produced by any model with one Jones matrix per pillar, in both codes: the field
# varies within the cells of the pillars, another sign that the approximation of
# independent pillars breaks down.

# ## Cost
#
# The times are those of the two solves, one per input polarization, without
# compilation. The iterations are the products of GMRES-DR for FPSS and the time steps
# for FDTDX, for each input polarization. The two counts are not comparable: a product is
# a round trip through the whole volume, made of FFTs on every slice, whereas a time
# step updates the fields of the Yee grid once. The memory is the peak on the GPU,
# measured with nvidia-smi for FDTDX; for FPSS, the memory in use after the solve, which
# includes the pool of CUDA.jl, gives the same value.

num10 = merge(num, (; step = 10))       # one plane stored every ten slices
step10 = Dict(:diagonal => read_stored(fpss_name(:diagonal, 10, 30, IM0, num.rtol) *
                                       "_step10"),
              :random => supercell_case(fpss_name(:random, 10, 30, IM0, num.rtol) *
                                        "_step10"; live = LIVE) do
                  res = solve_supercell(p, num10, :random, 10; device, graph = true,
                                        release, gpu_memory)
                  summarize(res, p)
              end)
cost_table(["diagonal, FPSS" => diagonal["FPSS"],
            "diagonal, FPSS, step 10" => step10[:diagonal],
            "diagonal, FDTDX" => diagonal["FDTDX"],
            "random, FPSS" => random["FPSS"],
            "random, FPSS, step 10" => step10[:random],
            "random, FDTDX" => random["FDTDX"]])

# On the diagonal layout, the two codes take about the same time. The memory of FPSS is
# set by the Krylov basis rather than by the field: the unknown holds 17 million complex
# numbers, 68 MB per vector in half precision, and the 120 vectors of the basis take 8 of
# the 10 GB, nearly three times the memory of FDTDX. Storing one plane every ten slices
# instead of five (step 10, stored run) halves each vector, and the memory falls to
# 5.8 GB. The products do not change, the time decreases by about 15 %, and the
# efficiencies change by at most 5×10⁻³, a third of the difference between the codes:
# this is what makes room for the larger supercells of the size study below. On the
# random layout, GMRES-DR needs more than twice as many products, whereas FDTDX, whose
# cost per time step does not depend on the layout, even stops earlier; it is then nearly
# three times faster.

# ## The gauge
#
# The reference index n0 of FPSS is a free parameter of the splitting, a gauge: it
# changes the convergence of the fixed point and the error of the splitting, not the
# solution of Maxwell's equations. Its imaginary part is what makes the supercell
# tractable. The 6 µm cell has many diffraction orders, and some of them propagate close
# to grazing incidence in the reference medium; they give slow modes of the round trip,
# on which GMRES-DR stagnates. A small imaginary part of n0 damps these modes, at the
# price of a splitting error that grows with it. The diagonal supercell is solved here
# with four imaginary parts, the other settings unchanged; apart from 0.1, the runs are
# stored.

gauge = map(SUPERCELLS["gauge"]["im"]) do im0
    im0 == IM0 && return im0 => diagonal["FPSS"]
    compute = COMPUTE_STORED && LIVE
    u = supercell_case(() -> fpss_unit(p; im = im0, ntasks), unit_fpss_name(30, im0);
                       compute, store = true)["T"]
    im0 => supercell_case(fpss_name(:diagonal, 10, 30, im0, num.rtol); compute,
                          store = true) do
        n = supercell_numerics(; im = im0)
        res = solve_supercell(p, n, :diagonal, 10; device, graph = true, release,
                              gpu_memory)
        summarize(res, p; unit = u)
    end
end
gauge_figure(gauge)

# With Im(n0) = 0.01, the residual drops quickly by one decade, then stagnates, and
# reaching 10⁻⁴ takes about 2500 products. A larger imaginary part does not change the
# first decade but shortens the stagnation: 950 products at 0.05, 600 at 0.1 and 420 at
# 0.2.
#
# The curves stop where the residual estimated by GMRES-DR first reaches the tolerance.
# This estimate comes from the small projected problem of GMRES and assumes an exact
# basis; with a basis stored in half precision, it becomes optimistic, and the true
# residual b − Ax is then 6 to 9 times larger. FPSS therefore computes the true residual
# at this point and continues until it is below the tolerance. This check costs 3 to 6 %
# more products, counted in the table below.

base = last(first(gauge))
@printf("%-12s %12s %9s %9s %14s %14s\n", "Im(n0)", "products", "time (s)", "|R+T-1|",
        "RMS ΔD vs 0.01", "max Δη vs 0.01")
for (im0, d) in gauge
    @printf("%-12s %12s %9.0f %9.1e %14.1e %14.1e\n", fmt(im0),
            @sprintf("%d, %d", d["products"]...), d["t_solve"], d["energy"],
            rms(deviation(d) .- deviation(base)),
            maximum(abs, d["eff_x"] .- base["eff_x"]))
end

# The price is a bias in the error of the splitting, visible in the energy balance, which
# grows roughly in proportion to Im(n0). On D and on the efficiencies, it stays below
# 10⁻³ up to Im(n0) = 0.1, ten times below the difference between the codes. The gauge
# 0.1 divides the time by four at no measurable cost in accuracy.

# ## The size of the supercell
#
# The number of products of GMRES-DR depends on the size of the supercell and on its
# layout, whereas the cost of a time step of FDTDX grows as the area. The diagonal layout
# alone would mix the two effects: it becomes smoother as it grows, the angle turning by
# 180°/m from one copy to the next. Random layouts, drawn uniformly from the same ten
# angles at every size, isolate the size. Both kinds are solved by both codes for m = 2,
# 5, 10, 12 and 13, with three random draws at 2 and 5, where a few pillars are not
# representative (the figure shows their mean), and one beyond; the random 10 × 10
# supercell is that of the previous sections. Beyond 10 × 10, the basis of 120 vectors
# no longer fits on a GPU of 12 GB with one plane stored every five slices, and FPSS
# stores here one plane every ten slices for all the sizes, as in the table of costs.
# The small diagonal supercells are computed here, the other runs are stored
# (examples/supercells/size_probe.jl).

sizes = Dict(("FPSS", :diagonal) => Dict{Int, Any}(),
             ("FDTDX", :diagonal) => Dict{Int, Any}(10 => [diagonal["FDTDX"]]),
             ("FPSS", :random) => Dict{Int, Any}(10 => [step10[:random]]),
             ("FDTDX", :random) => Dict{Int, Any}(10 => [random["FDTDX"]]))
for m in (2, 5)
    sizes["FPSS", :diagonal][m] = [supercell_case(fpss_name(:diagonal, m, 30, IM0,
                                                            num.rtol) * "_step10";
                                                  compute = LIVE, store = LIVE) do
        res = solve_supercell(p, num10, :diagonal, m; device, graph = true, release,
                              gpu_memory)
        summarize(res, p)
    end]
    sizes["FDTDX", :diagonal][m] = [supercell_case(fdtdx_name(:diagonal, m, 30, DFT);
                                                   compute = LIVE) do
        summarize(fdtdx_supercell(p, :diagonal, m), p)
    end]
end
for m in (10, 12, 13)
    sizes["FPSS", :diagonal][m] = [read_stored(fpss_name(:diagonal, m, 30, IM0,
                                                         num.rtol) * "_step10")]
    m == 10 ||
        (sizes["FDTDX", :diagonal][m] = [read_stored(fdtdx_name(:diagonal, m, 30, DFT))])
end
for (m, draws) in ((2, 1:3), (5, 1:3), (12, 1:1), (13, 1:1))
    layouts = [Symbol("random_", d) for d in draws]
    sizes["FPSS", :random][m] = [read_stored(fpss_name(l, m, 30, IM0, num.rtol) *
                                             "_step10") for l in layouts]
    sizes["FDTDX", :random][m] = [read_stored(fdtdx_name(l, m, 30, DFT)) for l in layouts]
end
size_figure(sizes)

# In both layouts, the number of products grows quickly up to 10 × 10 and slowly beyond:
# from about 60 to 600 and then 735 per polarization for the diagonal layout, from about
# 90 to 1430 and then 1620 for the random one; the three draws differ by less than 10 %
# at 2 × 2 and by up to 20 % at 5 × 5. The flattening is therefore not a property of the
# smooth diagonal layout. From 5 × 5 on, the random layouts need about twice as
# many products as the diagonal ones: they scatter the light into all the orders, whereas
# the diagonal layout sends it into two. Beyond 10 × 10, the cost of FPSS grows mostly
# through the cost of a product, in proportion to the area, except at 13 × 13, where it
# grows faster, probably because the FFTs of 390 points, a multiple of 13, are slower.
#
# The comparison of the times thus depends on the layout. On the diagonal layout, FPSS
# is two to three times faster than FDTDX on the small supercells, and it stays faster up
# to 13 × 13: 233, 397 and 543 s at 10, 12 and 13, against 303, 523 and 612 s. On the
# random layouts, FPSS is faster only on the small supercells, 6 s against 14 s at 2 × 2
# and 55 s against 75 s at 5 × 5. From 10 × 10 on, FDTDX is faster, by 2.3 times at
# 10 × 10 and 3 times at 13 × 13: its cost does not depend on the layout, and it even
# stops earlier on the random ones, whereas FPSS pays for the larger number of products.

# ## Accuracy against time
#
# The comparison at equal resolution does not tell which code reaches a given accuracy
# in the least time, the practical question for a design. Both codes are therefore run on
# the diagonal supercell with pixels of 20, 25 and 30 nm, each with a strict (10⁻⁴) and a
# relaxed (10⁻³) tolerance: the relative residual of GMRES-DR for FPSS, the change of the
# zero orders over a period for FDTDX. The errors are taken against the mean of the runs
# of the two codes at 15 nm, which agree with each other to 3×10⁻³ on the efficiencies
# and 4×10⁻³ on D: on the efficiencies, the largest error over the orders, for an input
# along x; on D, the root mean square of the error. Apart from the runs at 20 nm with the
# strict tolerance, shown above, these runs are stored.

function relax_run(code, Nx_cell, tol)
    compute, live = COMPUTE_STORED && LIVE, LIVE
    if code == "FPSS"
        Nx_cell == 30 && tol == num.rtol && return diagonal["FPSS"]
        u = supercell_case(() -> fpss_unit(p; Nx_cell, im = IM0, ntasks),
                           unit_fpss_name(Nx_cell, IM0); compute, store = true,
                           live)["T"]
        basis = Nx_cell == 40 ? (; memory = 40, deflation = 20) : (;)
        n = supercell_numerics(; Nx_cell, rtol = tol, basis...)
        supercell_case(fpss_name(:diagonal, 10, Nx_cell, IM0, tol); compute,
                       store = true, live) do
            res = solve_supercell(p, n, :diagonal, 10; device, graph = true, release,
                                  gpu_memory)
            summarize(res, p; unit = u)
        end
    else
        Nx_cell == 30 && tol == DFT && return diagonal["FDTDX"]
        u = supercell_case(() -> fdtdx_unit(p; Nx_cell), unit_fdtdx_name(Nx_cell, DFT);
                           compute, store = true, live)["T"]
        supercell_case(fdtdx_name(:diagonal, 10, Nx_cell, tol); compute, store = true,
                       live) do
            summarize(fdtdx_supercell(p, :diagonal, 10; Nx_cell, dft_tol = tol), p;
                      unit = u)
        end
    end
end

rx = SUPERCELLS["relax"]
n_ref = rx["reference_Nx_cell"]
refs = [relax_run("FPSS", n_ref, num.rtol), relax_run("FDTDX", n_ref, DFT)]
η_ref = (refs[1]["eff_x"] .+ refs[2]["eff_x"]) ./ 2
D_ref = (deviation(refs[1]) .+ deviation(refs[2])) ./ 2
points = [begin
              d = relax_run(code, Nx_cell, tol)
              (; code, pixel = round(Int, 1e3 * p.a / Nx_cell), strict = tol < 5e-4,
               time = d["t_solve"], η = maximum(abs, d["eff_x"] .- η_ref),
               D = rms(deviation(d) .- D_ref))
          end
          for (code, runs) in (("FPSS", rx["fpss"]), ("FDTDX", rx["fdtdx"]))
          for (Nx_cell, tol) in runs]
relax_table(points)

# The two codes reach comparable accuracies in comparable times. FDTDX has a slight edge
# on the efficiencies: at a given pixel it is somewhat more accurate, and at the coarsest
# pixel it is also faster. On D, the two codes agree at the strict tolerance, with errors
# of 3 to 10×10⁻³ that do not decrease regularly between 30 and 25 nm. On the
# efficiencies, the error is set by the pixel, from 2 to 3×10⁻² at 30 nm to below 10⁻² at
# 20 nm, and the tolerance hardly matters. It matters more for D, which is a difference
# between two solutions: relaxing it to 10⁻³ saves 35 to 50 % of the time, but raises
# the error on D by a factor of up to 1.6 with FPSS and up to 2.4 with FDTDX. A relaxed
# tolerance thus suffices when only the far field matters, whereas the deviation from the
# locally periodic approximation needs the strict one. Differences of a few 10⁻³ between
# the rows are within the uncertainty of the reference, the agreement of the two codes at
# 15 nm; they explain the irregularities of the table, such as the errors of FDTDX on the
# efficiencies, smaller with the relaxed tolerance than with the strict one.

# ## Summary
#
# On supercells of 10 × 10 scalloped pillars, FPSS and FDTDX, two methods with nothing in
# common, agree on what matters for design: the deviation of each pillar from its unit
# cell, to a few 10⁻³ in the diagonal layout, while their Jones matrices differ by a few
# percent, the error of a grid of 20 nm common to the supercell and the unit cells. Both
# show that the locally periodic approximation holds to a few percent when neighbors
# vary smoothly, as in a deflector, and fails when they are disordered.
#
# On the GPU, FPSS is faster than FDTDX on the diagonal layout at every size that fits,
# up to 13 × 13 copies, by two to three times on the small supercells and by 10 to 25 %
# on the large ones; at 10 × 10, the two codes reach a given accuracy in about the same
# time. On random layouts, FPSS is faster only up to about 5 × 5 copies, and FDTDX is two
# to three times faster from 10 × 10 on. The imaginary part of the reference index is what
# makes FPSS competitive on the diagonal layout: it divides the number of products by
# four, at no measurable cost in accuracy.
