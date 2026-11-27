# # Nanopillar unit cells: a straight and a scalloped pillar against FMMAX and FDTDX
#
# The unit cells of the paper: a square cell of side 0.6 µm holding an elliptical pillar
# of amorphous silicon (n = 3.56), 0.72 µm high, on glass (n = 1.452), lit from the
# substrate at λ = 915 nm, the pillar turning by θ in the fixed cell. Only the order 0
# propagates, and the output is its Jones matrix in transmission. The field is singular at
# the walls of the pillar in p polarization, which makes these cells a stress test of
# the vectorial split step.
#
# The first pillar is straight, an ellipse of 150 × 300 nm. The second has the scalloped
# sidewall of a Bosch etching: its diameters, 160 and 340 nm at the mask, shrink by twice
# an indentation made of six circular arcs, 30 nm deep over a period of 120 nm.
#
# **References.** The errors are measured against Jones matrices computed by FMMAX, a
# rigorous coupled-wave analysis, in double precision, and stored in
# `pillars/pillars.toml` at θ = 0 and 45° for both pillars.
#
# - Straight pillar: a single layer, exact along z, with 1605 Fourier terms (31 min for
#   19 angles on 6 cores). With 3209 terms, the result changes by 1.1×10⁻³: the reference
#   is within about 10⁻³ of the exact solution.
# - Scalloped pillar: FMMAX replaces the profile by a staircase of L layers, each at the
#   profile of its mid-height, and the error of the staircase decreases only as about
#   1/L^1.6, because of the cusps between scallops. The reference removes it by a
#   Richardson extrapolation done with 401 terms: from T₄₀₁(96) and T₄₀₁(192), assuming an
#   error in 1/L², the limit is T₄₀₁(∞) = (4·T₄₀₁(192) − T₄₀₁(96))/3. The correction
#   T₄₀₁(∞) − T₄₀₁(96), about 4.6×10⁻³ at θ = 0, is then added to the result with 793
#   terms and 96 layers: T_ref = T₇₉₃(96) + T₄₀₁(∞) − T₄₀₁(96). The uncertainty, about
#   5×10⁻³, comes from the terms (401 → 793 changes T by 4.8×10⁻³ at 96 layers) and from
#   the order assumed in the extrapolation (2, against 1.6 observed).
#
# An error below that of the reference cannot be measured: the figures show this level as
# a gray band. A reference missing from the file is computed on the first run (about 6 min
# per angle for the scalloped pillar) and added to it; with COMPUTE_REFERENCES = true, all
# are computed again and compared with the stored values. FMMAX also runs below with
# fewer terms, as a code compared with FPSS. FDTDX, a finite-difference time-domain
# solver, is checked on the straight pillar at the end, since notebook 05 uses it as the
# reference of the supercells.
#
# **Model.** vFPSS-S, the converged vectorial fixed point, solved by GMRES with deflated
# restarting (GMRES-DR), in single precision. The cut pixels take Kottke's effective
# permittivity tensor, with the curvature correction of the paper. The number of slices
# follows from the stiffness condition of the paper (stiffness 0.6). The reference index
# is 1.5 + 0.01i, which puts the Rayleigh wavelength of the cell in the reference,
# a·Re(n0) = 0.9 µm, 1.7 % below λ.
#
# **Times.** FMMAX and vFPSS-S run on the CPU, each on CORES physical cores (set below to
# 6, as in the paper; not the number of hardware threads). FMMAX is pinned to them;
# vFPSS-S solves CORES problems (angle and input polarization) at a time, with FFTW and
# BLAS on one thread each. The compilation of FPSS is done once beforehand and excluded.
# The GPU (`--gpu`) serves FDTDX only, which does not run without it unless RUN_FDTDX is
# set to true. The times depend on the machine; the paper compares the codes in
# controlled conditions.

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
# The pillars at θ = 0, drawn on a grid of 2.5 nm: cross-sections on the left (the
# scalloped pillar at its narrowest), sections in the plane xz through the center on the
# right. The computations use pixels of 7.5 to 30 nm, so that a scallop spans one to four
# pixels.

straight, scalloped = pillar(:straight), pillar(:scalloped)
structure_figure(straight, scalloped)

# ## The straight pillar as it rotates
#
# The rotation from 0 to 90° in steps of 5°, by FMMAX with 401 Fourier terms and by
# vFPSS-S with 40 pixels per side (15 nm) and a tolerance of 10⁻⁴, the settings of use of
# the paper: power and phase of Txx and Tyx, for an input polarized along x.

const THETAS = collect(0.0:5.0:90.0)
ref401 = fmmax_pillar(straight, THETAS, 400);

#-

num_rot = pillar_numerics(straight; Nx = 40)
rotation = cached("pillars_rotation", (num_rot, THETAS, CORES, :blas1)) do
    warm_up(straight; device)
    solve_angles(straight, num_rot, deg2rad.(THETAS); device, ntasks)
end
rotation_figure(rotation, ref401)

# The pillar acts as a wave plate whose axes follow it, with a retardance arg(Txx/Tyy) of
# about π/2 at θ = 0; the power converted to the cross polarization, about
# sin²(2θ)·sin²(Δ/2), peaks at 45°. It is not exactly the rotated plate
# Rot(θ)·T(0)·Rot(−θ), since the cell does not turn with the pillar and the coupling
# between neighbors changes with θ: the last line measures this departure. Expected from
# the runs of the paper: 2.0×10⁻² between the two codes over the 19 angles, errors at 0
# and 45° of 1.5×10⁻² for vFPSS-S and 9.3×10⁻³ for FMMAX, and a departure of about 10⁻²
# in both.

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

# Time of the whole rotation: FMMAX solves the 19 angles one after the other, each on the
# CORES cores, and vFPSS-S the 38 problems CORES at a time. In the paper: 33 s for FMMAX
# and 27 s for vFPSS-S. On this pillar, invariant along z, FMMAX reaches a given accuracy
# 1.5 to 2 times faster.

@printf("%-22s %16s %10s\n", "19 angles", "error (0, 45°)", "time (s)")
@printf("%-22s %16.1e %10.1f\n", "FMMAX, 401 terms",
        jones_error(jones(ref401)[k045, :, :], T_paper), only(ref401["t_solve"]))
@printf("%-22s %16.1e %10.1f\n", "vFPSS-S, 40 pixels",
        jones_error(rotation.T[k045, :, :], T_paper), rotation.wall)

# ## Convergence with the pixel
#
# vFPSS-S with Kottke's smoothing on 20 to 80 pixels per side (30 to 7.5 nm), and with
# the staircase, which gives each pixel the material at its center, on 20 to 60 pixels;
# FMMAX with 401 and 793 terms. Both codes solve the angles 0, 22.5 and 45°: the errors
# are taken at 0 and 45°, where the reference is known, and the three angles give
# vFPSS-S six problems, one per core, for the times below.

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

# Expected from the runs of the paper, with Kottke's smoothing, for 20, 30, 40, 60 and 80
# pixels: 6.4×10⁻², 2.8×10⁻², 1.5×10⁻², 6.7×10⁻³ and 3.4×10⁻³ at 45°, an order close to
# 2; 1.3×10⁻¹, 6.8×10⁻², 1.4×10⁻², 1.2×10⁻² and 3.9×10⁻³ at θ = 0, with almost no gain
# from 40 to 60 pixels.
#
# At θ = 0, the walls at the ends of the axes of the ellipse are parallel to the grid,
# and the error depends on where they fall in the pixels. The center of the pillar is on
# a pixel edge. For Txx, the wall normal to the field, 75 nm from the center, falls on a
# pixel edge with 40 and 80 pixels and in the middle of a pixel with 20 and 60. The error
# of Txx thus forms two offset series, each converging at an order of 2 or more:
# 8.4×10⁻³ and 1.3×10⁻³ with 40 and 80 pixels, 1.3×10⁻¹ and 1.2×10⁻² with 20 and 60. Tyy,
# whose wall normal to the field (150 nm from the center) falls on a pixel edge on all
# these grids but 30 pixels, converges regularly. The slices are not in question: their
# number grows with the pixels, and the error of the splitting, about 4×10⁻³ at 40 pixels
# in the paper, decreases as the square of their thickness. With 120 pixels, the paper
# reaches 2.1×10⁻³, close to the uncertainty of the reference.
#
# FMMAX gives 9.3×10⁻³ and 4.4×10⁻³ at 0 and 45° with 401 terms, 2.3×10⁻³ and 1.1×10⁻³
# with 793; its lines show the larger of the two. The staircase does not converge (the
# larger of the two angles: 6.5×10⁻¹, 9.1×10⁻¹, 2.5×10⁻¹ and 2.6×10⁻¹ with 20 to 60
# pixels): a wall that moves by whole pixels cannot represent the singular field at the
# wall, and the effective permittivity of the cut pixels is indispensable at this
# contrast.

run_table([("vFPSS-S, $(c.Nx) px, $(c.smoothing)", c.num, c.res) for c in convergence])

# The same runs as error against time. The time per angle is a third of the measured time
# of a run of the three angles, both codes on the same CORES cores; the points at 0 and
# 45° of a run share it.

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
# FMMAX uses its staircase of L layers. The layers repeat from one scallop to the next, so
# that it solves the eigenvalue problem of the distinct layers of one scallop only and
# chains the six scallops by Redheffer star products, its best case. vFPSS-S follows the
# continuous profile, one cross-section per slice, at no extra cost. FMMAX with 401 terms
# and 24, 48 and 96 layers, vFPSS-S with 30, 40 and 60 pixels, both on the three angles,
# as for the straight pillar. The reference is uncertain to about 5×10⁻³.
#
# On this pillar, the half-width along x goes from 80 to 50 nm through each scallop: the
# position of the walls in the pixels changes from one slice to the next, which should
# average out the effect seen on the straight pillar at θ = 0. The two angles check it.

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

# Expected at θ = 0 from the runs of the paper: 4.9×10⁻², 1.6×10⁻² and 8.0×10⁻³ for
# FMMAX with 24, 48 and 96 layers, an order of only 1.6 in 1/L, set by the cusps of the
# profile; 4.1×10⁻², 2.0×10⁻² and 3.0×10⁻³ for vFPSS-S with 30, 40 and 60 pixels. The cost
# of vFPSS-S does not depend on the profile, whereas that of FMMAX grows with the number
# of layers; for a profile that does not repeat, FMMAX would solve every layer, five times
# slower with 96 layers in the paper. The errors at both angles:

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
# The curves of the straight pillar, for this one. With 40 pixels and 48 layers, both
# codes are off by about 2×10⁻² at θ = 0 and their curves visibly differ; they are run
# finer here: vFPSS-S with 60 pixels (3.0×10⁻³ at θ = 0), FMMAX with 401 terms and 96
# layers (8.0×10⁻³). FMMAX takes about 13 min for the 19 angles: its results are stored
# in `pillars/scalloped_rotation_fmmax.toml` and read back, unless the file is missing or
# COMPUTE_SCALLOP_ROTATION = true.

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

# Expected from the runs of the paper: at most 1.1×10⁻² between the two codes at 0, 22.5
# and 45°; errors at θ = 0 of 3.0×10⁻³ and 8.0×10⁻³.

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
# Notebook 05 uses FDTDX as the reference of supercells of 100 pillars, where no modal
# method applies; it is checked here on the straight pillar, with pixels of 20 to 7.5 nm.
# Its own subpixel smoothing gives each voxel one fill fraction for the three components
# of the field. The script of the paper instead writes Kottke's tensor at the position of
# each component on the Yee grid, symmetrized. Each angle and polarization is one run,
# stopped when the zero orders have converged to 10⁻⁶ and normalized by a run in the bare
# substrate. The runs at 10 and 7.5 nm (about 26 min on the GPU of the paper) are stored
# in `pillars/straight_fdtdx_*.toml` from the runs of the paper and read back, unless a
# file is missing or COMPUTE_FDTDX_FINE = true; the smoothing of FDTDX is not run at
# 7.5 nm.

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

# Expected from the runs of the paper, at 20, 15, 10 and 7.5 nm: with Kottke's tensor,
# 4.8×10⁻², 3.8×10⁻², 1.6×10⁻² and 9.6×10⁻³ at θ = 0, 2.3×10⁻², 1.6×10⁻², 9.9×10⁻³ and
# 6.8×10⁻³ at 45°; with the smoothing of FDTDX, 3.8×10⁻², 6.9×10⁻² and 2.7×10⁻² at θ = 0,
# irregular for the same reason as vFPSS-S, and 7.4×10⁻², 5.2×10⁻² and 3.3×10⁻² at 45°,
# 2 to 3 times larger. At equal pixel, vFPSS-S is less accurate than FDTDX at 20 nm and
# as accurate or more from 15 nm down. FDTDX with Kottke's tensor is a sound reference for
# the supercells at pixels of 20 nm or less.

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
# On both unit cells, vFPSS-S converges toward the references of the paper as the pixel
# is refined, provided that the cut pixels take Kottke's anisotropic effective
# permittivity; the staircase does not converge. On the straight pillar, invariant along
# z, FMMAX treats the pillar exactly along z with a single layer, and reaches a given
# accuracy faster. On the scalloped pillar, FMMAX converges slowly with the number of
# layers of its staircase, whereas vFPSS-S follows the continuous profile at a cost that
# does not depend on it. FDTDX with Kottke's tensor at the Yee positions converges toward
# the same reference, which validates it for the supercells of notebook 05.
