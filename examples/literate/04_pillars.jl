# # Nanopillar unit cells: a straight and a scalloped pillar against FMMAX and FDTDX
#
# Metasurfaces are made of high-contrast dielectric pillars, each of which shapes the
# polarization and the phase of the light that crosses it. This notebook computes the
# zero-order Jones matrix of the transmission of two unit cells of the paper, a square
# cell of side 0.6 µm holding an elliptical pillar of amorphous silicon (n = 3.56), 0.72 µm
# high, on a glass substrate (n = 1.452), illuminated from the substrate at λ = 915 nm. The
# pillar turns by θ in the fixed cell. The cell is subwavelength in both outer media, so
# that only the order 0 propagates, and the field is singular at the walls of the pillar
# in p polarization, which makes these cells a stress test of the vectorial split step.
#
# The first pillar is straight, an ellipse of 150 × 300 nm invariant along z. The second
# has the scalloped sidewall left by a Bosch etching process: its two diameters, 160 and
# 340 nm at the mask, shrink with height by twice an indentation made of six circular
# arcs, of sagitta 30 nm over a period of 120 nm.
#
# **References.** FMMAX, a rigorous coupled-wave analysis, treats the straight pillar as a
# single layer, exactly along z, which is the ideal case of a modal method. It must
# approximate the scalloped profile by a staircase of layers, and converges slowly with
# their number because of the cusps of the profile. Converged references are expensive:
# the paper uses 1605 Fourier terms for the straight pillar (31 min for 19 angles), and
# 793 terms with 96 layers, corrected by an extrapolation in the number of layers, for the
# scalloped one. The notebook does not recompute them by default: the Jones matrices that
# it needs, at θ = 0 and 45° for both pillars, are stored in `pillars/pillars.toml`, and
# the errors below are measured against them. A reference missing from the file is
# computed by FMMAX on the first run, with a warning (about 17 min per angle of the
# scalloped pillar), and added to the file, which later runs read.
#
# A reference is itself an approximation, and its own error, which we call its
# uncertainty, is estimated from its convergence. For the straight pillar, 1605 and 3209
# terms differ by 1.1×10⁻³, so that the reference with 1605 terms is within about 10⁻³ of
# the exact solution. For the scalloped pillar, going from 401 to 793 terms changes the
# result by about 5×10⁻³, and the extrapolation in the number of layers carries a
# similar uncertainty: about 5×10⁻³. An error of FPSS or FDTDX smaller than this cannot be
# measured against the reference, which only tells that the two agree to within its own
# error. The figures show this level as a gray band.
#
# With COMPUTE_REFERENCES = true below, the notebook computes them again
# with FMMAX (about a quarter of an hour on 6 cores) and prints their difference with the
# stored values. FMMAX also runs in the notebook with fewer terms, as a code compared
# with FPSS. FDTDX, a finite-difference time-domain solver,
# is checked on the straight pillar at the end, since notebook 05 uses it as the
# reference of the supercells.
#
# **Model.** vFPSS-S, the converged vectorial fixed point, solved by GMRES with deflated
# restarting (GMRES-DR). The cut pixels take Kottke's anisotropic effective permittivity,
# with the curvature correction of the paper. The number of slices follows from the
# stiffness condition of the paper (stiffness value 0.6), and one plane in five is
# stored. The reference index is 1.5 + 0.01i: the Rayleigh wavelength of the first orders
# of the cell in the reference, a·Re(n0) = 0.9 µm, then lies 1.7 % below λ.
#
# **Times.** The times of vFPSS-S exclude the compilation of the code, done once by a
# small solve before the first computation. FMMAX runs on the CPU, pinned to as many
# logical cores as Julia has threads, and FPSS solves one angle and polarization per
# thread, on the CPU even when the notebook is run with the GPU (`--gpu`), which then
# serves FDTDX only. The
# times printed here depend on the machine and on these choices, and only indicate
# orders of magnitude; the paper compares the codes in controlled conditions. On a CPU
# with 6 to 12 threads, the notebook takes a few minutes, mostly in FMMAX. FDTDX runs on
# the GPU only (`--gpu`), unless RUN_FDTDX is set to true below.

const DEVICE = Symbol(get(ENV, "FPSS_DEVICE", "cpu"))   # :gpu: FPSS_DEVICE=gpu, see make_notebooks.jl
const RUN_FDTDX = DEVICE === :gpu    # FDTDX on the CPU takes much longer
const COMPUTE_REFERENCES = false     # true: FMMAX recomputes the references of the paper
# FPSS stays on the CPU even with the GPU: the unit cells are small (20 to 60 pixels per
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
ntasks = FPSS_DEVICE === :gpu ? 1 : Threads.nthreads()
FFTW.set_num_threads(FPSS_DEVICE === :gpu ? Threads.nthreads() : 1)
set_theme!(fontsize = 15, Axis = (; titlefont = :regular))
println("$(Threads.nthreads()) Julia threads, FPSS on $FPSS_DEVICE, FDTDX ",
        RUN_FDTDX ? "on the GPU" : "not run")

# ## The two pillars
#
# The figure shows the two pillars at θ = 0 on a fine grid of 2.5 nm, for the picture
# only. The two left panels are cross-sections, the scalloped pillar at its narrowest, in
# the middle of a scallop. The two right panels are sections in the plane xz through the
# center of the pillars, with the substrate below z = 0 and the air above. The
# computations use pixels of 10 to 30 nm: the scallops, 30 nm deep, then span one to three
# pixels, and Kottke's smoothing gives the pixels that the wall crosses an effective
# permittivity between those of the two materials.

straight, scalloped = pillar(:straight), pillar(:scalloped)
structure_figure(straight, scalloped)

# ## The straight pillar as it rotates
#
# The rotation of the pillar from 0 to 90°, in steps of 5°, computed by FMMAX with 401
# Fourier terms and by vFPSS-S with 40 pixels per side (15 nm), in single precision and
# with a tolerance of 10⁻⁴, the settings of use in the paper. The figure shows the power
# and the phase of the co-polarized element Txx and of the cross-polarized element Tyx,
# for an input polarized along x.

const THETAS = collect(0.0:5.0:90.0)
ref401 = fmmax_pillar(straight, THETAS, 400);

#-

num_rot = pillar_numerics(straight; Nx = 40)
rotation = cached("pillars_rotation", (num_rot, THETAS)) do
    warm_up(straight; device)
    solve_angles(straight, num_rot, deg2rad.(THETAS); device, ntasks)
end
rotation_figure(rotation, ref401)

# The pillar behaves as a wave plate whose axes follow it, with a retardance
# arg(Txx/Tyy) of about π/2 at θ = 0: a quarter-wave plate. The power converted to the
# cross polarization is then about sin²(2θ)·sin²(Δ/2), at most one half at 45°. The two
# codes agree on the curves. Over the 19 angles, the runs of the paper give
# a largest difference of 2.0×10⁻² between vFPSS-S at 40 pixels and FMMAX at 401 terms, and
# errors against the converged reference of 2.2×10⁻² for vFPSS-S and 9.3×10⁻³ for FMMAX.
#
# The rotated pillar is not exactly the rotated plate. If the cell turned with the pillar,
# the Jones matrix would be Rot(θ)·T(0)·Rot(−θ); the cell stays fixed, however, and the
# coupling between neighboring pillars changes with θ. The last line below measures this
# departure, about 10⁻² in both codes.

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

# The two codes on the 19 angles, with the accuracy of each against the reference of the
# paper at 0 and 45°. In the paper, with 6 cores for each code, FMMAX takes 33 s with 401
# terms (error 9.3×10⁻³) and vFPSS-S 27 s with 40 pixels (2.2×10⁻²): on this pillar,
# invariant along z, FMMAX reaches a given accuracy 1.5 to 2 times faster.

@printf("%-22s %16s %10s\n", "19 angles", "error (0, 45°)", "time (s)")
@printf("%-22s %16.1e %10.1f\n", "FMMAX, 401 terms",
        jones_error(jones(ref401)[k045, :, :], T_paper), only(ref401["t_solve"]))
@printf("%-22s %16.1e %10.1f\n", "vFPSS-S, 40 pixels",
        jones_error(rotation.T[k045, :, :], T_paper), rotation.wall)

# ## Convergence with the pixel
#
# At θ = 0 and 45°, vFPSS-S is computed with 20, 30, 40 and 60 pixels per side (30, 20,
# 15 and 10 nm), with Kottke's smoothing and with the staircase, which gives each pixel
# the material at its center. The tolerance is 10⁻⁴, the setting of use, in single
# precision: well below the error floor set by the discretization at these grids, as the
# two angles are solved to the reference's own level with room to spare. FMMAX is
# computed with 401 and 793 terms. The errors are taken against the reference of the
# paper, whose own error, about 10⁻³, is the gray band.

const ANGLES = [0.0, 45.0]
const RTOL_CONVERGENCE = 1e-4
const GRIDS = [(Nx, smoothing) for smoothing in (:kottke, :staircase)
               for Nx in (20, 30, 40, 60)]
fmmax_runs = Dict(n => fmmax_pillar(straight, ANGLES, n) for n in (400, 800));

#-

convergence = cached("pillars_convergence", (GRIDS, ANGLES, RTOL_CONVERGENCE, :warm)) do
    warm_up(straight; device)
    map(GRIDS) do (Nx, smoothing)
        num = pillar_numerics(straight; Nx, smoothing, rtol = RTOL_CONVERGENCE)
        (; Nx, smoothing, num,
         res = solve_angles(straight, num, deg2rad.(ANGLES); device, ntasks))
    end
end
rows = [(; c.Nx, c.smoothing,
          error0 = jones_error(c.res.T[1:1, :, :], T_paper[1:1, :, :]),
          error45 = jones_error(c.res.T[2:2, :, :], T_paper[2:2, :, :]))
        for c in convergence]
fmmax_errors = Dict(Int(only(f["num_terms"])) => jones_error(jones(f), T_paper)
                    for f in values(fmmax_runs))
convergence_figure(rows, fmmax_errors, unc_straight)

# With Kottke's smoothing, the runs of the paper give, at θ = 0 and 45° respectively,
# errors of 1.3×10⁻¹ and 6.4×10⁻², 6.8×10⁻² and 2.8×10⁻², 1.4×10⁻² and 1.5×10⁻², 1.2×10⁻²
# and 6.7×10⁻³ for 20, 30, 40 and 60 pixels. At θ = 0, the semi-axes of the ellipse (75 and
# 150 nm) fall on a whole number of pixels at 40 per side (15 nm pixels: 5 and 10), an
# alignment that cancels part of the cut-pixel error; it is absent at 60 pixels (10 nm: 7.5
# and 15), where the error at this angle barely moves. At 45°, no alignment of this kind
# is privileged at any grid, and the error decreases smoothly instead. The paper reaches
# 3.9×10⁻³ with 80 pixels and 2.1×10⁻³ with 120, close to the uncertainty of the
# reference. FMMAX gives 9.3×10⁻³ with 401 terms and 2.3×10⁻³ with 793.
#
# The staircase does not converge: its errors (the larger of the two angles) are 6.5×10⁻¹,
# 9.1×10⁻¹, 2.5×10⁻¹ and 2.6×10⁻¹ with 20, 30, 40 and 60 pixels. A wall that moves by whole
# pixels as the pillar turns cannot represent the singular field at the wall, and the
# effective permittivity of the cut pixels is indispensable at this contrast.

run_table([("vFPSS-S, $(c.Nx) px, $(c.smoothing)", c.num, c.res) for c in convergence])

# The same runs as error against time, for FMMAX and vFPSS-S with Kottke's smoothing, both
# on the CPU. Two angles give vFPSS-S only four solves, so it then uses at most four
# threads, whereas FMMAX uses all the cores given to it in each eigensolve: the comparison
# of the 19 angles above, which gives both codes as many solves as there are threads, is
# fairer.

cost_figure(vcat([(; code = "FMMAX", label = "$(Int(only(f["num_terms"]))) terms",
                   time = only(f["t_solve"]), error = jones_error(jones(f), T_paper))
                  for f in values(fmmax_runs)],
                 [(; code = "vFPSS-S", label = "$(c.Nx) px", time = c.res.wall,
                   error = max(r.error0, r.error45))
                  for (c, r) in zip(convergence, rows) if c.smoothing === :kottke]),
            unc_straight; title = "straight pillar, θ = 0 and 45°, both on the CPU")

# ## The scalloped pillar
#
# For this pillar, FMMAX needs a staircase of L layers, each at the profile of its
# mid-height. The scallops being periodic, the layers repeat from one scallop to the
# next: FMMAX solves the eigenvalue problem of the distinct layers of one scallop only,
# builds its scattering matrix and chains the six scallops by Redheffer star products,
# which is its best case. vFPSS-S follows the continuous profile, with one cross-section
# per slice, at no extra cost. Both codes are run at θ = 0 and 45°, FMMAX with 401 terms
# and 24, 48 and 96 layers, and vFPSS-S with 30, 40 and 60 pixels per side, with the
# settings of use (single precision, tolerance 10⁻⁴). The reference of the paper is
# uncertain to about 5×10⁻³.
#
# θ = 45° is new here: the straight pillar showed that its θ = 0 case alone can stall with
# the pixel, for reasons tied to the alignment of the ellipse with the grid rather than to
# the profile, and this scalloped profile is just as elliptical (160 × 340 nm against
# 150 × 300 nm). The table below checks whether the same stall appears here; the cost
# figure below it still compares the codes at θ = 0 only, as before. The reference at 45°
# is computed by the method of the paper used at θ = 0.

const LAYERS = [24, 48, 96]
fmmax_scallop = [L => fmmax_pillar(scalloped, ANGLES, 400; layers = L, batch = 1)
                 for L in LAYERS];

#-

scallop_runs = cached("pillars_scalloped", (30, 40, 60, ANGLES)) do
    warm_up(scalloped; device)
    [Nx => (num = pillar_numerics(scalloped; Nx),
            res = solve_angles(scalloped, pillar_numerics(scalloped; Nx), deg2rad.(ANGLES);
                               device, ntasks)) for Nx in (30, 40, 60)]
end
T_scallop, unc_scallop = scalloped_reference(scalloped; compute = COMPUTE_REFERENCES)
points = vcat([(; code = "FMMAX, 401 terms", label = "L = $L", time = only(f["t_solve"]),
                error = jones_error(jones(f)[1:1, :, :], T_scallop[1:1, :, :]))
               for (L, f) in fmmax_scallop],
              [(; code = "vFPSS-S", label = "$Nx px", time = s.res.wall,
                error = jones_error(s.res.T[1:1, :, :], T_scallop[1:1, :, :]))
               for (Nx, s) in scallop_runs])
cost_figure(points, unc_scallop; title = "scalloped pillar, θ = 0, both on the CPU")

# In the runs of the paper, FMMAX with 401 terms gives errors of 4.9×10⁻², 1.6×10⁻² and
# 8.0×10⁻³ with 24, 48 and 96 layers at θ = 0: its result changes by 3.2×10⁻², 1.0×10⁻² and
# 3.4×10⁻³ each time the number of layers doubles, an order of only 1.6 in 1/L, set by the
# cusps of the profile. vFPSS-S gives 4.1×10⁻², 2.0×10⁻² and 3.0×10⁻³ with 30, 40 and 60
# pixels. Its cost does not depend on the profile, whereas that of FMMAX grows with the
# number of layers; with a profile that does not repeat, such as a tapered wall, FMMAX
# would also have to solve every layer, five times slower for 96 layers in the paper.
# On the straight pillar, the comparison goes the other way, FMMAX being 1.5 to 2 times
# faster at equal accuracy in the paper.

@printf("%-26s %12s %12s\n", "", "error (θ=0)", "error (θ=45°)")
for (L, f) in fmmax_scallop
    @printf("%-26s %12.1e %12.1e\n", "FMMAX, L = $L",
            jones_error(jones(f)[1:1, :, :], T_scallop[1:1, :, :]),
            jones_error(jones(f)[2:2, :, :], T_scallop[2:2, :, :]))
end
for (Nx, s) in scallop_runs
    @printf("%-26s %12.1e %12.1e\n", "vFPSS-S, $Nx px",
            jones_error(s.res.T[1:1, :, :], T_scallop[1:1, :, :]),
            jones_error(s.res.T[2:2, :, :], T_scallop[2:2, :, :]))
end

jones_table(vcat(["reference of the paper" => T_scallop[1, :, :]],
                 ["FMMAX, 401 terms, L = $L" => jones(f)[1, :, :]
                  for (L, f) in fmmax_scallop],
                 ["vFPSS-S, $Nx pixels" => s.res.T[1, :, :] for (Nx, s) in scallop_runs]))

# ### The scalloped pillar as it rotates
#
# The same comparison of the curves as for the straight pillar. Both codes must be run
# finer than above for their curves to coincide: at θ = 0, vFPSS-S with 40 pixels and
# FMMAX with 48 layers are each wrong by about 2×10⁻², and refining FMMAX alone leaves the
# difference at this level. vFPSS-S is computed with 60 pixels per side, an error of
# 3.0×10⁻³ at θ = 0, and FMMAX with 401 terms and 96 layers, an error of 8.0×10⁻³, both
# over the 19 angles.
#
# **Long computation.** FMMAX costs about 40 s per angle on 6 cores here, about 13 minutes
# for the 19 angles. Its results are therefore stored with the notebook, in
# `pillars/scalloped_rotation_fmmax.toml`, and read back by default. With
# COMPUTE_SCALLOP_ROTATION = true, or if the file is missing, FMMAX runs again and
# rewrites the file.

const COMPUTE_SCALLOP_ROTATION = false
const LAYERS_ROTATION = 96
ref_scallop = stored_fmmax_pillar(scalloped, THETAS, 400; layers = LAYERS_ROTATION,
                                  file = "scalloped_rotation_fmmax.toml",
                                  compute = COMPUTE_SCALLOP_ROTATION);

#-

num_scallop_rot = pillar_numerics(scalloped; Nx = 60)
scallop_rotation = cached("pillars_scalloped_rotation", (num_scallop_rot, THETAS)) do
    warm_up(scalloped; device)
    solve_angles(scalloped, num_scallop_rot, deg2rad.(THETAS); device, ntasks)
end
rotation_figure(scallop_rotation, ref_scallop;
                label_ref = "FMMAX ($LAYERS_ROTATION layers)")

# In the runs of the paper, vFPSS-S with 60 pixels and FMMAX with 401 terms and 96 layers
# differ by at most 1.1×10⁻² at 0, 22.5 and 45°, and their errors against the reference
# at θ = 0 are 3.0×10⁻³ and 8.0×10⁻³.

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
# Notebook 05 compares FPSS with FDTDX on supercells of 100 pillars, where no modal method
# gives a reference. FDTDX is therefore checked first on the straight pillar, at θ = 0 and
# 45°, with pixels of 20, 15, 10 and 7.5 nm. Its own subpixel smoothing gives each voxel a
# single fill fraction for the three components of the field. The script of the paper
# instead computes Kottke's tensor at the position of each component on the staggered Yee
# grid, and writes it into the arrays of FDTDX with a symmetrized update of the
# off-diagonal terms. Each angle and polarization is one time-domain run, stopped when the
# zero orders have converged to 10⁻⁶, and normalized by a run in the bare substrate.
#
# **Long computation.** The pixels of 20 and 15 nm take about two minutes in all on the
# GPU of the paper (an RTX 4070). The finer pixels take much longer: about 5 min at 10 nm
# with Kottke's tensor, 2 min with the smoothing of FDTDX, and 19 min at 7.5 nm with
# Kottke's tensor only, the smoothing of FDTDX being clearly less accurate. Their results
# are therefore stored with the notebook, in `pillars/straight_fdtdx_*.toml`, and read
# back by default; the stored files come from the runs of the paper. With
# COMPUTE_FDTDX_FINE = true, or if a file is missing, FDTDX runs again and rewrites it.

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
    fdtdx_points = vcat([(; code = eps == "custom" ? "FDTDX, Kottke at the Yee positions" :
                                   "FDTDX, its own smoothing", pixel = pixel(Nx),
                          error = jones_error(jones(f), T_paper))
                         for ((Nx, eps), f) in fdtdx_runs],
                        [(; code = "vFPSS-S", pixel = pixel(c.Nx),
                          error = max(r.error0, r.error45))
                         for (c, r) in zip(convergence, rows) if c.smoothing === :kottke])
    fdtdx_figure(fdtdx_points, unc_straight)
end

# In the runs of the paper, FDTDX with Kottke's tensor at the Yee positions gives errors
# of 4.8×10⁻², 3.8×10⁻², 1.6×10⁻² and 9.6×10⁻³ at 20, 15, 10 and 7.5 nm. With its own
# smoothing, the errors are 7.4×10⁻², 6.9×10⁻² and 3.3×10⁻² at 20, 15 and 10 nm, 1.5 to 2
# times larger. At the same pixel, vFPSS-S is less accurate than FDTDX at 20 nm and more
# accurate from 15 nm down. FDTDX with Kottke's tensor is thus a sound reference for the
# supercells, at pixels of 20 nm or less.

if RUN_FDTDX
    for ((Nx, eps), f) in fdtdx_runs
        @printf("FDTDX, %2d pixels, %-6s: max |ΔT| = %.1e, %.0f s for 4 runs\n", Nx, eps,
                jones_error(jones(f), T_paper), only(f["t_solve"]))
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
