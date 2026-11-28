# # Nanopillar unit cells: a straight and a scalloped pillar against FMMAX and FDTDX
#
# Metasurfaces are arrays of high-contrast dielectric pillars, each of which shapes the
# polarization and the phase of the light that crosses it. Their design rests on the
# response of a single pillar in a periodic cell, and this notebook computes it for the two
# unit cells of the paper: an elliptical pillar of amorphous silicon, 0.72 µm high, in a
# square cell of 0.6 µm on a glass substrate, lit from the substrate at a wavelength of
# 915 nm. The pillar turns by an angle θ inside the fixed cell, which is how a metasurface
# encodes a geometric phase. The cell is smaller than the wavelength in both media, so that
# only the zero order propagates, and the result is its Jones matrix in transmission. These
# cells are a demanding test of the vectorial split step: the contrast between silicon and
# air is high, and the field is singular at the walls of the pillar when it is polarized
# across them.
#
# The first pillar is straight, with an elliptical cross-section of 150 × 300 nm. The second
# has the scalloped sidewall left by a Bosch etching process: its cross-section narrows and
# widens six times along the height, following circular arcs 30 nm deep.
#
# **Errors.** Each code gives the Jones matrix of the zero-order transmission, T[out, in],
# normalized so that |T_ij|² is a fraction of the incident power. The error of a result is
# the largest modulus of its difference with the reference over the four complex elements
# of T, at a given angle of the pillar.
#
# **References.** The errors are measured against FMMAX, an implementation of rigorous
# coupled-wave analysis, run with many Fourier terms in double precision. These references
# take from several minutes to half an hour, so that the notebook reads them from
# `pillars/pillars.toml`; a missing one is computed on the first run and added to the file,
# and COMPUTE_REFERENCES = true computes them all again for comparison.
#
# For the straight pillar, FMMAX is exact along z, since the pillar is a single layer, and
# its only error comes from the truncation of the Fourier series. The reference uses
# 1605 terms; doubling them changes the result by about 10⁻³, which we take as its
# uncertainty.
#
# The scalloped pillar is harder for FMMAX, which must replace the curved sidewall by a
# staircase of L flat layers, and whose error decreases slowly with L because of the sharp
# cusps between scallops. The reference therefore extrapolates to an infinite number of
# layers. With 401 terms, the results at 96 and 192 layers are combined as in a Richardson
# extrapolation, assuming an error proportional to 1/L²: T(∞) ≈ (4·T(192) − T(96))/3. The
# correction T(∞) − T(96) found in this way is then added to the more accurate result with
# 793 terms and 96 layers. The uncertainty of this reference, about 5×10⁻³, reflects both
# the truncation of the Fourier series and the order assumed in the extrapolation, the
# observed one being closer to 1.6 than to 2.
#
# No error smaller than the uncertainty of the reference can be measured against it; the
# figures show this level as a gray band. FMMAX also appears in the comparisons with fewer
# terms, as a code in its own right. FDTDX, a finite-difference time-domain solver, is
# checked on the straight pillar at the end, because notebook 05 relies on it for the
# supercells.
#
# **Model.** FPSS is used in its vectorial form with the converged fixed point (vFPSS-S),
# solved by GMRES with deflated restarting, in single precision with a relative tolerance of
# 10⁻⁴. The pixels crossed by a wall take Kottke's effective permittivity tensor, which
# averages ε along the wall and 1/ε across it, with the curvature correction of the paper.
# The number of slices follows from the stiffness condition of the paper, and the reference
# index n0 = 1.5 + 0.01i keeps every diffraction order of the cell away from grazing
# incidence in the reference medium.
#
# **Times.** The two codes share the same CORES cores of the CPU (6, as in the paper; it
# should be set to the number of physical cores of the machine). FMMAX uses all of them for
# each angle, while vFPSS-S solves CORES problems at once, one per core. When the notebook
# is run with `--gpu`, the GPU only serves FDTDX. The times depend on the machine and give
# orders of magnitude; the paper compares the codes in controlled conditions.

const DEVICE = Symbol(get(ENV, "FPSS_DEVICE", "cpu"))   # :gpu: FPSS_DEVICE=gpu, see make_notebooks.jl
const RUN_FDTDX = DEVICE === :gpu    # FDTDX on the CPU takes much longer
const COMPUTE_REFERENCES = false     # true: FMMAX recomputes the references of the paper
const CORES = 6                      # physical cores given to each code
# FPSS stays on the CPU even with the GPU: the unit cells are small (20 to 80 pixels per
# side), a GPU would run their solves one at a time, each limited by the launch of its
# many small kernels, whereas the CPU runs one angle and polarization per thread
const FPSS_DEVICE = :cpu

using FPSS
using CairoMakie
using FFTW
using LinearAlgebra
include("common.jl")
include(joinpath("pillars", "pillars.jl"))
include(joinpath("pillars", "notebook.jl"))
if FPSS_DEVICE === :gpu
    using CUDA
end
device = FPSS_DEVICE === :gpu ? CUDA.cu : identity
ntasks = FPSS_DEVICE === :gpu ? 1 : min(CORES, Threads.nthreads())
FFTW.set_num_threads(FPSS_DEVICE === :gpu ? Threads.nthreads() : 1)
BLAS.set_num_threads(1)
set_theme!(fontsize = 15, Axis = (; titlefont = :regular))
println("$(Threads.nthreads()) Julia threads, $CORES cores per code, FPSS on ",
        "$FPSS_DEVICE, FDTDX ", RUN_FDTDX ? "on the GPU" : "not run")

# ## The two pillars
#
# The figure draws the two pillars at θ = 0 on a fine grid, for illustration: their
# cross-sections on the left, the scalloped one at its narrowest, and vertical sections
# through their center on the right. The computations below use pixels of 7.5 to 30 nm, so
# that a scallop spans only a few pixels; Kottke's smoothing is what lets such a grid
# represent the curved wall.

straight, scalloped = pillar(:straight), pillar(:scalloped)
structure_figure(straight, scalloped)

# ## The straight pillar as it rotates
#
# The pillar turns from 0 to 90° in steps of 5°. FMMAX uses 401 Fourier terms and vFPSS-S
# 40 pixels per side, the settings of use in the paper. The figure shows how much of an
# input polarized along x stays along x (Txx) or is converted to y (Tyx), with the phase of
# each.

const THETAS = collect(0.0:5.0:90.0)
ref401 = fmmax_pillar(straight, THETAS, 400);

#-

num_rot = pillar_numerics(straight; Nx = 40)
rotation = cached("pillars_rotation", (num_rot, THETAS, CORES, :blas1)) do
    warm_up(straight; device)
    solve_angles(straight, num_rot, deg2rad.(THETAS); device, ntasks)
end
rotation_figure(rotation, ref401)

# The pillar behaves as a quarter-wave plate whose axes follow its rotation: the converted
# power vanishes when the axes are aligned with the input and peaks at 45°. The two codes
# give the same curves, within about 2×10⁻²; at these settings FMMAX is the more accurate of
# the two, as the errors against the reference printed below show.
#
# The rotated pillar is not exactly a rotated wave plate. The cell does not turn with the
# pillar, so that the coupling between neighboring pillars changes with θ; the last printed
# line measures this departure, of the order of 10⁻² in both codes, a physical effect rather
# than a numerical one.

T_paper, unc_straight = straight_reference(straight; compute = COMPUTE_REFERENCES)
k045 = [findfirst(==(θ), THETAS) for θ in (0.0, 45.0)]
@printf("vFPSS-S (40 pixels) against FMMAX (401 terms), 19 angles: max |ΔT| = %.1e\n",
        jones_error(rotation.T, jones(ref401)))
@printf("against the reference of the paper, 0 and 45°: vFPSS-S %.1e, FMMAX %.1e\n",
        jones_error(rotation.T[k045, :, :], T_paper),
        jones_error(jones(ref401)[k045, :, :], T_paper))
plate(T, θs) = maximum(jones_error(T[k, :, :], rotate_jones(T[1, :, :], deg2rad(θ)))
                       for (k, θ) in enumerate(θs))
@printf("departure from the rotated plate: vFPSS-S %.1e, FMMAX %.1e\n",
        plate(rotation.T, THETAS), plate(jones(ref401), THETAS))
run_table([("vFPSS-S, 19 angles", num_rot, rotation)])

# The table compares the cost of the whole rotation. This pillar, invariant along z, is the
# most favorable case for FMMAX, a single layer, and FMMAX reaches a given accuracy faster
# than vFPSS-S, by a factor of 1.5 to 2 in the paper.

@printf("%-22s %16s %10s\n", "19 angles", "error (0, 45°)", "time (s)")
@printf("%-22s %16.1e %10.1f\n", "FMMAX, 401 terms",
        jones_error(jones(ref401)[k045, :, :], T_paper), only(ref401["t_solve"]))
@printf("%-22s %16.1e %10.1f\n", "vFPSS-S, 40 pixels",
        jones_error(rotation.T[k045, :, :], T_paper), rotation.wall)

# ## Convergence with the pixel
#
# How fast does vFPSS-S converge as the pixels shrink, and does it need Kottke's smoothing?
# The straight pillar is solved on grids of 20 to 80 pixels per side, with Kottke's
# smoothing and with a plain staircase, which gives each pixel the material at its center.
# The errors are measured at θ = 0 and 45°, where the reference is known; the angle 22.5° is
# also solved, only so that the timing runs below keep all the cores busy. FMMAX with 401
# and 793 terms gives a point of comparison.

const ANGLES = [0.0, 45.0]                  # angles of the references
const TIMING_ANGLES = [0.0, 22.5, 45.0]     # 3 angles × 2 polarizations: 6 solves
const REF = [1, 3]                          # ANGLES in TIMING_ANGLES
const RTOL_CONVERGENCE = 1e-4
const GRIDS = vcat([(Nx, :kottke) for Nx in (20, 30, 40, 60, 80)],
                   [(Nx, :staircase) for Nx in (20, 30, 40, 60)])
fmmax_runs = Dict(n => fmmax_pillar(straight, TIMING_ANGLES, n) for n in (400, 800));

#-

convergence = cached("pillars_convergence",
                     (GRIDS, TIMING_ANGLES, RTOL_CONVERGENCE, CORES, :blas1)) do
    warm_up(straight; device)
    map(GRIDS) do (Nx, smoothing)
        num = pillar_numerics(straight; Nx, smoothing, rtol = RTOL_CONVERGENCE)
        (; Nx, smoothing, num,
         res = solve_angles(straight, num, deg2rad.(TIMING_ANGLES); device, ntasks))
    end
end
ref_error(T, j) = angle_error(T, T_paper, REF[j], j)       # j = 1: θ = 0, j = 2: 45°
rows = [(; c.Nx, c.smoothing, error0 = ref_error(c.res.T, 1),
         error45 = ref_error(c.res.T, 2)) for c in convergence]
fmmax_error(n, j) = ref_error(jones(fmmax_runs[n]), j)
fmmax_errors = Dict(n => max(fmmax_error(n, 1), fmmax_error(n, 2)) for n in (400, 800))
convergence_figure(rows, fmmax_errors, unc_straight)

# With Kottke's smoothing, vFPSS-S converges at about second order, and reaches a few 10⁻³
# with 80 pixels, close to the uncertainty of the reference. At 45° the convergence is
# regular. At θ = 0 it is not: the error hardly improves from 40 to 60 pixels, then drops
# again at 80. This comes from the grid rather than from the method. At θ = 0, the walls at
# the tips of the ellipse are parallel to the grid, and the error depends on where they fall
# relative to the pixels: on a pixel edge with 40 and 80 pixels, in the middle of a pixel
# with 20 and 60. Each family of grids converges at second order, but the first is more
# accurate than the second, and going from 40 to 60 pixels jumps from one family to the
# other. The number of slices is not the cause: it grows with the number of pixels, and the
# splitting error stays below that of the transverse grid.
#
# The staircase is far less accurate, with errors between 0.25 and 0.9 on the larger of the
# two angles, and shows no convergence on these grids: its error jumps from one grid to the
# next as whole pixels enter or leave the pillar. It does converge on finer grids: with the
# pillar moved by a fraction of a pixel, so that no wall falls exactly on a pixel center,
# the runs of the paper bring its error to about 10⁻² with 120 pixels, but erratically, and
# it needs about twice as many pixels per side as Kottke's smoothing for the same accuracy,
# that is about ten times the cost. Near the wall, a staircase cannot represent the field
# normal to it, which is singular at this contrast; the effective permittivity of the cut
# pixels is what makes grids of a few tens of pixels accurate.

run_table([("vFPSS-S, $(c.Nx) px, $(c.smoothing)", c.num, c.res) for c in convergence])

# The same runs, now as error against the computing time per angle, the two codes using the
# same cores. As in the rotation, FMMAX reaches the highest accuracies much faster on this
# pillar.

per_angle(t) = t / length(TIMING_ANGLES)
cost_figure(vcat([(; code = "FMMAX", angle = ANGLES[j],
                   label = "$(Int(only(fmmax_runs[n]["num_terms"]))) terms",
                   time = per_angle(only(fmmax_runs[n]["t_solve"])),
                   error = fmmax_error(n, j))
                  for n in (400, 800) for j in 1:2],
                 [(; code = "vFPSS-S", label = "$(c.Nx) px", angle = ANGLES[j],
                   time = per_angle(c.res.wall), error = ref_error(c.res.T, j))
                  for c in filter(c -> c.smoothing === :kottke, convergence) for j in 1:2]),
            unc_straight; title = "straight pillar", legend = :rt)

# ## The scalloped pillar
#
# On this pillar the comparison changes. FMMAX must use its staircase of layers, and is here
# at its best: the scallops repeat, so that it only solves the distinct layers of one
# scallop and chains the six scallops. vFPSS-S follows the continuous profile, with one
# cross-section per slice, at no extra cost. FMMAX uses 401 terms with 24, 48 and 96 layers,
# and vFPSS-S 30, 40 and 60 pixels per side; the timing follows the protocol of the straight
# pillar.
#
# The straight pillar showed that the position of the walls in the pixels matters at θ = 0.
# On the scalloped pillar the walls move across the pixels along the height, and the two
# angles check whether this smooths out the effect.

const LAYERS = [24, 48, 96]
fmmax_scallop = Dict(L => fmmax_pillar(scalloped, TIMING_ANGLES, 400; layers = L,
                                       batch = 1) for L in LAYERS);

#-

scallop_runs = cached("pillars_scalloped", (30, 40, 60, TIMING_ANGLES, CORES, :blas1)) do
    warm_up(scalloped; device)
    map([30, 40, 60]) do Nx
        num = pillar_numerics(scalloped; Nx)
        Nx => (; num, res = solve_angles(scalloped, num, deg2rad.(TIMING_ANGLES); device,
                                         ntasks))
    end
end
T_scallop, unc_scallop = scalloped_reference(scalloped; compute = COMPUTE_REFERENCES)
scallop_error(T, j) = angle_error(T, T_scallop, REF[j], j)
points = vcat([(; code = "FMMAX, 401 terms", label = "L = $L", angle = ANGLES[j],
                time = per_angle(only(fmmax_scallop[L]["t_solve"])),
                error = scallop_error(jones(fmmax_scallop[L]), j))
               for L in LAYERS for j in 1:2],
              [(; code = "vFPSS-S", label = "$Nx px", angle = ANGLES[j],
                time = per_angle(s.res.wall), error = scallop_error(s.res.T, j))
               for (Nx, s) in scallop_runs for j in 1:2])
cost_figure(points, unc_scallop; title = "scalloped pillar", legend = :rt)

# Here vFPSS-S reaches a given accuracy several times faster than FMMAX, six to twelve times
# in the paper, and with 60 pixels its error already falls within the uncertainty of the
# reference. FMMAX converges slowly with the number of layers, because of the cusps of the
# profile, and remains limited by its 401 Fourier terms. Its best case also flatters it:
# with a profile that does not repeat, such as a tapered wall, it would have to solve every
# layer, about five times slower with 96 layers. The table gives the errors at both angles.

@printf("%-26s %14s %14s\n", "", "error, θ = 0", "error, θ = 45°")
for (code, label) in unique((q.code, q.label) for q in points)
    e = [only(q.error for q in points if (q.code, q.label, q.angle) == (code, label, θ))
         for θ in ANGLES]
    @printf("%-26s %14.1e %14.1e\n", "$code, $label", e...)
end

jones_table(vcat(["reference of the paper" => T_scallop[1, :, :]],
                 ["FMMAX, 401 terms, L = $L" => jones(fmmax_scallop[L])[1, :, :]
                  for L in LAYERS],
                 ["vFPSS-S, $Nx pixels" => s.res.T[1, :, :] for (Nx, s) in scallop_runs]))

# ### The scalloped pillar as it rotates
#
# The same curves as for the straight pillar. With 40 pixels and 48 layers, each code is off
# by about 2×10⁻² and the curves visibly differ, so that both are run finer here: vFPSS-S
# with 60 pixels and FMMAX with 96 layers. FMMAX then needs about 13 minutes for the 19
# angles; its results are stored in `pillars/scalloped_rotation_fmmax.toml` and read back,
# unless the file is missing or COMPUTE_SCALLOP_ROTATION is set to true.

const COMPUTE_SCALLOP_ROTATION = false
const LAYERS_ROTATION = 96
ref_scallop = stored_fmmax_pillar(scalloped, THETAS, 400; layers = LAYERS_ROTATION,
                                  file = "scalloped_rotation_fmmax.toml",
                                  compute = COMPUTE_SCALLOP_ROTATION);

#-

num_scallop_rot = pillar_numerics(scalloped; Nx = 60)
scallop_rotation = cached("pillars_scalloped_rotation",
                          (num_scallop_rot, THETAS, CORES, :blas1)) do
    warm_up(scalloped; device)
    solve_angles(scalloped, num_scallop_rot, deg2rad.(THETAS); device, ntasks)
end
rotation_figure(scallop_rotation, ref_scallop;
                label_ref = "FMMAX ($LAYERS_ROTATION layers)")

# The two codes now agree to about 10⁻², and at θ = 0, where the reference is known, vFPSS-S
# is the more accurate of the two.

@printf("vFPSS-S (60 pixels) against FMMAX (401 terms, 96 layers), %d angles: %.1e\n",
        length(THETAS), jones_error(scallop_rotation.T, jones(ref_scallop)))
@printf("against the reference of the paper at θ = 0: vFPSS-S %.1e, FMMAX %.1e\n",
        jones_error(scallop_rotation.T[1:1, :, :], T_scallop[1:1, :, :]),
        jones_error(jones(ref_scallop)[1:1, :, :], T_scallop[1:1, :, :]))
@printf("%-26s %10s\n", "", "time (s)")
@printf("%-26s %10.1f\n", "FMMAX, $(length(THETAS)) angles", only(ref_scallop["t_solve"]))
@printf("%-26s %10.1f\n", "vFPSS-S, $(length(THETAS)) angles", scallop_rotation.wall)

# ## FDTDX on the straight pillar
#
# Notebook 05 uses FDTDX as the reference for supercells of 100 pillars, which no modal
# method can handle. It is first checked here against the reference of the straight pillar,
# with pixels from 20 down to 7.5 nm. FDTDX has its own subpixel smoothing, which gives each
# voxel a single fill fraction for all the components of the field; the script of the paper
# instead writes Kottke's tensor into FDTDX at the position of each component on the Yee
# grid. The runs at 10 and 7.5 nm take about half an hour on the GPU of the paper; their
# results are stored in `pillars/straight_fdtdx_*.toml` and read back, unless a file is
# missing or COMPUTE_FDTDX_FINE is set to true.

const COMPUTE_FDTDX_FINE = false
if RUN_FDTDX
    fdtdx_device = DEVICE === :gpu ? "gpu" : "cpu"
    fdtdx_runs = [(Nx, eps) => fdtdx_pillar(straight, ANGLES, Nx; eps, device = fdtdx_device)
                  for Nx in (30, 40) for eps in ("custom", "fdtdx")]
    for (Nx, eps, minutes) in ((60, "custom", 5), (60, "fdtdx", 2), (80, "custom", 19))
        f = stored_fdtdx_pillar(straight, ANGLES, Nx; eps, device = fdtdx_device, minutes,
                                file = "straight_fdtdx_$(eps)_Nx$Nx.toml",
                                compute = COMPUTE_FDTDX_FINE)
        push!(fdtdx_runs, (Nx, eps) => f)
    end
    pixel(Nx) = 1e3 * straight.a / Nx
    fdtdx_name(eps) = eps == "custom" ? "FDTDX, Kottke at the Yee positions" :
                      "FDTDX, its own smoothing"
    fdtdx_points = vcat([(; code = fdtdx_name(eps), pixel = pixel(Nx), angle = θ,
                          error = angle_error(jones(f), T_paper, k))
                         for ((Nx, eps), f) in fdtdx_runs for (k, θ) in enumerate(ANGLES)],
                        [(; code = "vFPSS-S", pixel = pixel(c.Nx), angle = ANGLES[j],
                          error = ref_error(c.res.T, j))
                         for c in filter(c -> c.smoothing === :kottke, convergence)
                         for j in 1:2])
    fdtdx_figure(fdtdx_points, unc_straight)
end

# With Kottke's tensor, FDTDX converges toward the reference as vFPSS-S does, and at the
# same pixel the two codes reach similar accuracies, vFPSS-S being slightly better from
# 15 nm down. The built-in smoothing of FDTDX is two to three times less accurate at 45°,
# and irregular at θ = 0, where the walls parallel to the grid produce the same alignment
# effect as for vFPSS-S. FDTDX with Kottke's tensor is therefore a sound reference for the
# supercells, at pixels of 20 nm or less.

if RUN_FDTDX
    @printf("%-28s %14s %14s %10s\n", "", "error, θ = 0", "error, θ = 45°",
            "time (s)")
    for ((Nx, eps), f) in fdtdx_runs
        @printf("%-28s %14.1e %14.1e %10.0f\n", "FDTDX, $Nx pixels, $eps",
                angle_error(jones(f), T_paper, 1), angle_error(jones(f), T_paper, 2),
                only(f["t_solve"]))
    end
end

# ## Summary
#
# On both unit cells, vFPSS-S converges toward the references as the pixels shrink,
# provided that the cut pixels take Kottke's effective permittivity; a staircase is one or
# two orders of magnitude less accurate on the same grids, and erratic. Which code is faster depends on the structure. On the straight pillar,
# a single layer for FMMAX, FMMAX reaches a given accuracy faster. On the scalloped pillar,
# FMMAX converges slowly with the number of layers of its staircase, whereas vFPSS-S
# follows the continuous profile at a cost that does not depend on it, and becomes several
# times faster. FDTDX with Kottke's tensor converges toward the same reference, which
# validates it for the supercells of notebook 05.
