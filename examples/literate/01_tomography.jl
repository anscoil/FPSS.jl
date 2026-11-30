# # Spheres in water: transmitted and reflected fields against an exact solution
#
# Optical diffraction tomography reconstructs a sample from the fields that it transmits
# or reflects, and the reconstruction can only be as good as the model that predicts
# these fields. This notebook compares several models with an exact solution, on spheres
# in water (n = 1.33) illuminated by a plane wave of wavelength λ0 = 532 nm. There are
# three samples:
#
# - a weak sphere, 4 µm in diameter, of index 1.37 (Δn = 0.04), a contrast typical of
#   most cells;
# - the same sphere 0.25 µm below a perfect mirror, the geometry of reflection-mode
#   tomography on a reflective substrate, where the light crosses the sample twice;
# - a polystyrene bead, 3 µm in diameter, of index 1.59 (Δn = 0.26), the usual
#   calibration object, whose phase delay of about 9 rad defeats the forward models.
#
# **Reference.** For spheres, the scattered field is known exactly. The multiple-sphere
# T-matrix code MSTM computes it as a series of vector spherical harmonics, converged to
# 10⁻¹². It is computed once by `references/tomo_mstm.py` and kept in `data/`.
#
# **Models.** All the models work on the same voxel map of the sample, in a periodic
# window with absorbing bands at its edges, so that they see a single isolated sphere as
# the reference does.
#
# | model | what it computes |
# | --- | --- |
# | BPM | beam propagation method: angular-spectrum propagation and phase screens, scalar, forward only |
# | SSNP | split-step non-paraxial method: scalar wave equation, second order in z, propagated forward from the incident field |
# | sFPSS-S | scalar split step of FPSS, converged fixed point: the best that a scalar model gives |
# | vFPSS-S1 | vectorial split step of FPSS, one round trip |
# | vFPSS-S2 | the same, two round trips |
# | vFPSS-S | the converged fixed point, with all the multiple reflections |
#
# SSNP is the published method, the usual forward model of diffraction tomography.
# sFPSS-S is the best scalar solution, with all the reflections. Comparing the two
# separates what the reflections bring from what the polarization brings.
#
# **The truncations.** FPSS computes the backward amplitudes on the planes of the volume
# as the fixed point of a round trip, which consists of a forward pass from the incident
# field followed by a backward pass. A truncation stops after n round trips started from
# zero amplitudes, so that its cost is n round trips, and the last round trip gives the
# outputs. The two outputs do not come from the same state. The forward pass computes the
# transmitted field with the backward amplitudes of the previous round trips, whereas the
# backward pass computes the reflected field with the new ones.
#
# With one round trip (vFPSS-S1), the forward pass starts from zero backward amplitudes.
# Its transmitted field therefore contains the forward scattering only, as a multislice
# scheme with the exact propagator would give. The backward pass then brings back the
# reflections generated during this forward pass, so that the reflected field contains
# the single reflections; this is the one-return approximation of seismic imaging. With
# two round trips (vFPSS-S2), the transmitted field gains the double reflections, and the
# reflected field the reflections up to the third order.
#
# **SSNP.** The SSNP propagates the field and its derivative along z from the incident
# field alone, as an initial-value problem. In the terms of FPSS, this is the forward pass
# of one round trip of the transfer form, which we call sFPSS-T1, and its transmitted
# field is that of the SSNP. The SSNP assumes that there is no reflected field at the
# input and does not compute one. The backward pass of sFPSS-T1 would give one, by running
# the same scheme back from the output after imposing the condition on the backward part
# there. This is not an output of the SSNP, and it is not shown here. The time reported
# for SSNP is that of sFPSS-T1, which includes the backward pass; the SSNP alone, which is
# the forward pass, costs about half of it.
#
# The BPM and the SSNP therefore give no reflected field. In front of the mirror, they
# propagate down to the mirror and back up (a double pass, as in rMSBP), and ignore the
# reflections by the sphere itself. In that case, the backward pass of sFPSS-T1 is the
# second traversal, and the time reported is that of the double pass.
#
# **What is compared.** The comparison uses the x component of the field, for an
# incident wave polarized along x, on two planes 1 µm away from the object. The
# transmitted field T is taken on the plane behind the object. The reflected field R,
# the light sent back toward the source, is taken on the plane in front of it; in front
# of the mirror, R is what returns minus what the mirror alone would return, that is the
# part due to the sphere. Both fields are filtered by a microscope objective of numerical
# aperture 1.2, which keeps the plane waves that it collects.
#
# The error of a model is the norm of its difference with MSTM. For T, it is relative to
# the scattered field, ‖T − T_MSTM‖ / ‖T_MSTM − E_inc‖, so that a model that ignored the
# sphere would score 100 %. For R, it is relative to the reflected field,
# ‖R − R_MSTM‖ / ‖R_MSTM‖, so that a model without reflection scores 100 %. The tables
# give the root mean square of the errors over the two incident polarizations, and the
# maps show the polarization x.
#
# The first run computes the MSTM references and the models. It takes a few minutes on a
# CPU for the spheres and longer for the bead. The results are kept in `data/` with their
# settings, and a later run reads them back.

const DEVICE = Symbol(get(ENV, "FPSS_DEVICE", "cpu"))   # :gpu: FPSS_DEVICE=gpu, see make_notebooks.jl
const BEAD_MIRROR = DEVICE === :gpu   # the bead below the mirror: by default on GPU only
const PIXEL_BEAD = false   # the bead with a pixel of 36 nm: about 15 GB, see below
# On the GPU, the products of the Krylov solvers (vFPSS-S, sFPSS-S) replay a CUDA graph of
# the round trip, recorded at the first product (option graph = true of propagate). The
# result is the same, without the cost of launching the many small kernels of a round
# trip.

using FPSS
using CairoMakie
using LinearAlgebra
include("common.jl")
include(joinpath("tomography", "tomography.jl"))
include(joinpath("tomography", "notebook.jl"))
if DEVICE === :gpu
    using CUDA
end
device = DEVICE === :gpu ? CUDA.cu : identity
set_theme!(fontsize = 15, Axis = (; titlefont = :regular));

# ## Cases
#
# Each case sets the window (its side W and its number of pixels N, taken from
# `tomography/phantoms.toml`), the width of the absorbing bands in µm, and the models.
# The defaults of `numerics` (in tomography/tomography.jl) give slices of 20 nm and a
# reference index of the split-step models equal to that of the water.
#
# The bead needs finer slices, of 10 nm. Its converged solutions (vFPSS-S and sFPSS-S)
# also need a complex reference index for the Krylov solver to converge despite the
# contrast. We use 1.40 + 0.1i, between the indices of water and polystyrene, with which
# BiCGStab converges quickly for both. The paper uses 1.33 + 0.1i, which gives the same
# errors with more iterations, many more for sFPSS-S. Below the mirror, the reference index
# is 1.33 + 0.1i and the solver GMRES-DR. The truncations vFPSS-S1 and vFPSS-S2 always use
# the real reference of the water; on the bead, they also use the filter kcut = 1
# (`overrides`), for the reason given in the section on the bead.

const BEAD = (; n0_re = 1.33, gauge_im = 0.1, dz = 0.01, step = 2, solver = "bicgstab",
              itmax = 1500)
const FILTERED = Dict(:S1 => (; kcut = 1.0), :S2 => (; kcut = 1.0))   # truncations
const CASES = Dict(
    :sphere => (; phantom = "sphere", window = 2, absorber = 2.0,
                models = [:BPM, :T1, :sSN, :S1, :S2, :SN]),
    :sphere_mirror => (; phantom = "sphere", window = 2, absorber = 2.0, mirror_gap = 0.25,
                       models = [:BPM, :T1, :sSN, :S1, :S2, :SN]),
    :bead => (; phantom = "bead", window = 4, absorber = 2.0, BEAD..., n0_re = 1.40,
              models = [:BPM, :T1, :sS, :S1, :S2, :S], overrides = FILTERED),
    :bead_mirror => (; phantom = "bead", window = 4, absorber = 2.0, mirror_gap = 0.25,
                     BEAD..., solver = "gmresdr40_f16",
                     models = [:BPM, :T1, :sS, :S1, :S2, :S], overrides = FILTERED),
    :sphere_fine => (; phantom = "sphere", window = 5, absorber = 2.0, models = [:SN]),
    :bead_fine => (; phantom = "bead", window = 5, absorber = 2.0, BEAD..., n0_re = 1.40,
                   models = [:S]),
)

# Each case is computed once by `compute` (in tomography/notebook.jl), which computes the
# MSTM reference and the voxels, then runs each model, first on a coarse grid for the
# compilation. The results are kept in `data/`.
#
# ## Figures and tables
#
# The functions of tomography/notebook.jl give four outputs for each case. The first is a
# section of the sample. The second shows the field of MSTM next to the error of each
# model, |E − E_MSTM|, on a logarithmic scale common to all the models and relative to the
# largest value of the MSTM field shown. The third shows the same quantities along the line
# y = 0, and the last is a table of the errors, iterations and times. The maps cover the
# object and its surroundings, inside the absorbing bands.

# ## The weak sphere
#
# The sphere is 4 µm in diameter, with Δn = 0.04, and is illuminated at normal incidence.
# The phase delay through its center is about 1.9 rad, so that all the models should
# transmit it well. They differ on the fine structure of the scattered field, and above
# all on the reflected field, which only the split-step models with reflections compute.

case_sphere = compute(:sphere);
sample_section(case_sphere)

# The transmitted field comes first. The top left map is the field scattered by the sphere
# according to MSTM, and the other maps show the error of each model with respect to it, all
# on the same scale. The BPM, SSNP, the converged scalar solution and the vectorial model
# with a single round trip all stay at errors of the same level. The vectorial model with
# two round trips or more is much closer to MSTM, as the table at the end of this section
# shows. The gain on T therefore needs both the
# polarization and the double reflections inside the sphere: the scalar model gets nothing
# from the reflections, and the vectorial one nothing without them.

field_maps(case_sphere; which = :T)

#-

profiles(case_sphere; which = :T)

# The reflected field is the light that the sphere sends back toward the source. Only the
# split-step models of FPSS compute it, since the BPM and SSNP propagate forward only. The
# vectorial models reach about the same error whatever the number of round trips: the
# backscattering of this weak sphere is mostly single reflection. The scalar solution stays
# far from MSTM, even converged. For an incident wave polarized along x, the backscattered x
# component mixes two scattering amplitudes of the sphere, one for the scattering in the
# plane of the polarization and one for the scattering perpendicular to it. These two
# amplitudes differ in the backward directions, and a scalar model has only one.
#
# Why is R less accurate than T? The models do not compute it worse in absolute terms, but
# it is a much smaller quantity, and its error is measured relative to itself. The
# backscattered field is much weaker than the field scattered forward, whereas the
# absolute errors on the two are comparable. Moreover, the forward field depends mostly
# on the phase accumulated through the object, which the voxels reproduce well. The backward
# field comes from the variations of the index along z at the period λ/2n ≈ 0.2 µm, the
# Bragg condition of backscattering, and therefore depends on the position of the surface of
# the sphere to a few tens of nanometers. A lateral pixel of 71 nm renders this position
# less well where the surface is inclined.
#
# Accordingly, the error on R decreases with the lateral pixel, as the section on the
# pixel shows below. In the runs of the paper, finer slices, more sub-samples or the
# anisotropic smoothing changed it little.

field_maps(case_sphere; which = :R, models = [:sSN, :S1, :S2, :SN])

#-

profiles(case_sphere; which = :R, models = [:sSN, :S1, :S2, :SN])

#-

error_table(case_sphere)

# ## The sphere below a mirror
#
# The same sphere is placed 0.25 µm below a perfect mirror. The light crosses it, reflects
# on the mirror, and crosses it again on its way back, so that all the models now give a
# returned field. This field is dominated by the light transmitted twice through the sphere,
# the backscattering of the sphere itself being a small part of it. Its error is therefore
# that of a double transmission, as small as on T, and the models rank as they did on T,
# the vectorial model with two round trips or more well ahead of the others.

case_mirror = compute(:sphere_mirror);
sample_section(case_mirror)

#-

field_maps(case_mirror; which = :R)

#-

profiles(case_mirror; which = :R)

#-

error_table(case_mirror)

# ## The polystyrene bead
#
# The bead is 3 µm in diameter, with Δn = 0.26, and the phase delay through its center is
# about 9 rad. sFPSS-S and vFPSS-S are the converged solutions, with the complex reference
# index.
#
# The truncations vFPSS-S1 and vFPSS-S2 need the real reference of the water. In this
# reference, the plane waves whose transverse wavevector lies between k_water and
# k_polystyrene are evanescent in the water but propagate in the bead, and every pass
# amplifies them: without a filter, one or two round trips give a result that has nothing
# to do with the field. With the filter kcut = 1, which removes these plane waves as for
# the lipid droplets of the cell in notebook 02, the truncations stay finite, but at this
# contrast they remain far from MSTM, on T as on R.
#
# At this contrast, the forward models fail on T. The reflections inside the bead matter
# even in the scalar model, whose converged solution reduces the error markedly, and the
# polarization brings the rest: only the converged vectorial solution is accurate. On R,
# the vectorial solution is about as accurate as for the weak sphere, whereas the scalar
# solution misses the reflected field entirely.

case_bead = compute(:bead);
sample_section(case_bead)

#-

field_maps(case_bead; which = :T)

#-

profiles(case_bead; which = :T)

#-

field_maps(case_bead; which = :R, models = [:sS, :S1, :S2, :S])

#-

profiles(case_bead; which = :R, models = [:sS, :S1, :S2, :S])

#-

error_table(case_bead)

# The bead below the mirror is computed by default on GPU only (`BEAD_MIRROR`). Its
# converged solutions use GMRES-DR, with a basis of 40 vectors stored in half precision.
# Counted in products, that is, in applications of the round trip to a vector (two per
# iteration of BiCGStab, one per iteration of GMRES-DR), BiCGStab is several times slower
# than GMRES-DR for vFPSS-S in this case and does not converge for sFPSS-S. Below the
# mirror, the light crosses the bead twice, and the forward models lose the field almost
# entirely. The converged scalar solution remains far from MSTM, and only the vectorial one
# stays accurate.

if BEAD_MIRROR
    case_bead_mirror = compute(:bead_mirror)
    field_maps(case_bead_mirror; which = :R)
end

#-

BEAD_MIRROR ? profiles(case_bead_mirror; which = :R) : nothing

#-

BEAD_MIRROR ? error_table(case_bead_mirror) : nothing

# ## The reflected field and the pixel
#
# The weak sphere and the bead are computed again in the same window with pixels of 36 nm
# instead of 71 nm, every other setting unchanged, for the converged vectorial solution
# only. The sphere needs about 8 GB of memory. The bead needs about 15 GB, more than a GPU
# of 12 GB, and is computed only if `PIXEL_BEAD` is set at the top of the notebook.

case_sphere_fine = compute(:sphere_fine);
PIXEL_BEAD && (case_bead_fine = compute(:bead_fine));
pixel_table([:sphere, :sphere_fine, :bead, :bead_fine])

# Halving the pixel lowers the error on R only modestly, as the table shows: at this
# resolution, the reflected field converges slowly with the lateral pixel, whereas a pixel
# twice smaller multiplies the cost of a round trip by four.

# ## Summary
#
# The table gathers the errors against MSTM for every case: the transmitted field T relative
# to the scattered field, and the reflected field R relative to itself; "none" marks a model
# that gives no reflected field.
#
# For a weak contrast, the forward models transmit the field well, and the vectorial split
# step with two round trips or more is much more accurate. It is
# also the only model that gives the reflected field accurately, the single reflections
# dominating. For the bead, the forward models fail, and only the converged
# vectorial solution remains accurate, on T as on R, alone or below a mirror. A scalar
# model, even converged, misses the reflected field, because the backscattering of a sphere
# depends on the polarization.

summary_table([:sphere, :sphere_mirror, :bead, :bead_mirror])
