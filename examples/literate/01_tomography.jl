# # Spheres in water: transmitted and reflected fields against an exact solution
#
# Optical diffraction tomography reconstructs a sample from the fields that it transmits
# or reflects; the reconstruction is only as good as the model that predicts these fields.
# This notebook compares several such models with an exact solution, on spheres in water
# illuminated by a plane wave (λ0 = 532 nm, water n = 1.33):
#
# - a weak sphere, 4 µm in diameter, n = 1.37 (Δn = 0.04), the regime of most cells;
# - the same sphere 0.25 µm below a perfect mirror, the geometry of reflection-mode
#   tomography on a reflective substrate, where the light crosses the sample twice;
# - a polystyrene bead, 3 µm in diameter, n = 1.59 (Δn = 0.26), the usual calibration
#   object, whose phase delay of about 9 rad defeats the forward models.
#
# **Reference.** For spheres, the scattered field is known exactly: the multiple-sphere
# T-matrix code MSTM computes it as a series of vector spherical harmonics, converged to
# 10⁻¹². It is computed once by `references/tomo_mstm.py` and kept in `data/`.
#
# **Models.** All of them work on the same voxel map of the sample, on a periodic window
# with absorbing bands at its edges (the reference is a single isolated sphere):
#
# | model | what it computes |
# | --- | --- |
# | BPM | beam propagation method: angular-spectrum propagation and phase screens, scalar, forward only |
# | SSNP | split-step non-paraxial method: scalar wave equation, second order in z, propagated forward from the incident field |
# | sFPSS-S | scalar split-step of FPSS, converged fixed point: the best that a scalar model gives |
# | vFPSS-S1 | vectorial split-step of FPSS, one round trip |
# | vFPSS-S2 | the same, two round trips |
# | vFPSS-S | the converged fixed point: all the multiple reflections |
#
# SSNP is the published method, the usual forward model of diffraction tomography;
# sFPSS-S is the best scalar solution, with all the reflections, so that the comparison
# separates what the polarization brings from what the reflections bring.
#
# **The truncations.** FPSS solves for the backward amplitudes on the planes of the
# volume, as the fixed point of a round trip: a forward pass from the incident field,
# then a backward pass. A truncation stops after n round trips from zero amplitudes,
# which is its cost, and the last round trip gives the outputs. They do not come from
# the same state: the forward pass computes the transmitted field from the backward
# amplitudes of the previous round trips, and the backward pass the reflected field from
# the new ones. Hence:
#
# - vFPSS-S1, one round trip: its forward pass starts from zero amplitudes, so that its
#   transmitted field keeps the forward scattering only (a multislice scheme with the
#   exact propagator); its backward pass brings back the reflections that this forward
#   pass generated, so that its reflected field keeps the single reflections (the
#   one-return approximation of seismic imaging);
# - vFPSS-S2, two round trips: the double reflections in the transmitted field, up to
#   the triple ones in the reflected field.
#
# **SSNP.** It propagates the field and its derivative along z from the incident field
# alone, as an initial-value problem: in FPSS terms, the forward pass of one round trip of
# the transfer form (sFPSS-T1), whose transmitted field is that of the SSNP. The SSNP
# assumes no reflected field at the input and does not compute one. The backward pass of
# sFPSS-T1 would give one, by running the same scheme back from the output once the
# condition on the backward part is imposed there; that is not an output of the SSNP, and
# it is not shown here. The model computed here is sFPSS-T1, a whole round trip, of which
# only the transmitted field is that of the SSNP: its time counts the backward pass, and
# the SSNP alone, the forward pass, costs about half of it. The BPM and SSNP thus have no
# reflected field. In front of the mirror, they go down to the mirror and back up (double
# pass, as rMSBP), with no reflection by the sphere itself; there the backward pass of
# sFPSS-T1 is the second traversal, and its time that of the double pass.
#
# **What is compared.** The x component of the field, for an incident wave polarized
# along x, on two planes 1 µm away from the object:
#
# - the transmitted field T, on the plane behind the object;
# - the reflected field R, on the plane in front of it: the light sent back toward the
#   source. In front of the mirror, R is what returns minus what the mirror alone would
#   return, i.e. the part due to the sphere.
#
# Both are seen through a microscope objective of numerical aperture 1.2 (the plane waves
# that it collects). The error of a model is the norm of its difference with MSTM:
#
# - for T, relative to the scattered field, ‖T − T_MSTM‖ / ‖T_MSTM − E_inc‖: a model that
#   ignored the sphere would score 100 %;
# - for R, relative to the reflected field, ‖R − R_MSTM‖ / ‖R_MSTM‖: a model without
#   reflection scores 100 %.
#
# The tables give the root mean square of the errors for the two incident polarizations;
# the maps show the polarization x.
#
# The first run computes the MSTM references and the models, a few minutes on a CPU for
# the spheres, longer for the bead; the results are kept in `data/` with their settings,
# and a later run reads them back.

const DEVICE = Symbol(get(ENV, "FPSS_DEVICE", "cpu"))   # :gpu: FPSS_DEVICE=gpu, see make_notebooks.jl
const BEAD_MIRROR = DEVICE === :gpu   # the bead below the mirror: by default on GPU only
# On the GPU, the products of the Krylov solvers (vFPSS-S, sFPSS-S) replay a CUDA graph of
# the round trip, recorded at the first product (graph = true of propagate): the same
# result, without the cost of launching its many small kernels.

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
# The settings of each case: window (side W and number of pixels N, from
# `tomography/phantoms.toml`), width of the absorbing bands (µm), models. The defaults of
# `numerics` (tomography/tomography.jl) give slices of 20 nm and the reference index of
# the split-step models equal to that of the water. The bead needs finer slices (10 nm)
# and, for the converged solutions (vFPSS-S and sFPSS-S), a complex reference index, with
# which the Krylov solver converges despite the contrast: 1.40 + 0.1i, between the
# indices of water and polystyrene, where BiCGStab converges in 14 iterations for vFPSS-S
# and about 20 for sFPSS-S (the paper uses 1.33 + 0.1i: 41 iterations for vFPSS-S, a few
# hundred for sFPSS-S, for the same errors). Below the mirror, 1.33 + 0.1i with GMRES-DR.

const BEAD = (; n0_re = 1.33, gauge_im = 0.1, dz = 0.01, step = 2, solver = "bicgstab",
              itmax = 1500)
const CASES = Dict(
    :sphere => (; phantom = "sphere", window = 2, absorber = 2.0,
                models = [:BPM, :T1, :sSN, :S1, :S2, :SN]),
    :sphere_mirror => (; phantom = "sphere", window = 2, absorber = 2.0, mirror_gap = 0.25,
                       models = [:BPM, :T1, :sSN, :S1, :S2, :SN]),
    :bead => (; phantom = "bead", window = 4, absorber = 2.0, BEAD..., n0_re = 1.40,
              models = [:BPM, :T1, :sS, :S]),
    :bead_mirror => (; phantom = "bead", window = 4, absorber = 2.0, mirror_gap = 0.25,
                     BEAD..., solver = "gmresdr40_f16", models = [:BPM, :T1, :sS, :S]),
)

# Each case is computed once by `compute` (tomography/notebook.jl): the MSTM reference,
# the voxels, then each model, first run on a coarse grid for the compilation; the
# results are kept in `data/`.
#
# ## Figures and tables
#
# For each case (functions of tomography/notebook.jl): the section of the sample; the
# field of MSTM next to the error of each model, |E − E_MSTM|, on a logarithmic scale
# common to all models, relative to the largest value of the MSTM field shown; the same
# along the line y = 0; and the table of the errors, iterations and times. The maps cover
# the object and its surroundings, inside the absorbing bands.

# ## The weak sphere
#
# A sphere of 4 µm, Δn = 0.04, at normal incidence. The phase delay through its center is
# about 1.9 rad: all the models should transmit it well. They differ on the fine
# structure of the scattered field, and above all on the reflected field, which only the
# split-step models with reflections compute.

case_sphere = compute(:sphere);
sample_section(case_sphere)

# The transmitted field. Top left, the field scattered by the sphere according to MSTM;
# the other maps show the error of each model with respect to it, all on the same scale.
# Expected (runs of the paper): about 1.6 % for the BPM, 2 % for SSNP, sFPSS-S and
# vFPSS-S1, and 0.15 % for vFPSS-S2 and S, ten times closer to MSTM. The converged scalar
# solution does no better than SSNP: on T, the gain comes from the vectorial model.

field_maps(case_sphere; which = :T)

#-

profiles(case_sphere; which = :T)

# The reflected field: the light that the sphere sends back toward the source. Only the
# split-step models of FPSS compute it, the BPM and SSNP propagate forward only.
# Expected: about 9 % for vFPSS-S1, whose reflected field keeps the single reflections,
# 8.5 % for S2 and 7.4 % for the converged S: most of the backscattering of this weak
# sphere is single reflection. The scalar sFPSS-S, converged, stays at about 40 %: for
# an incident wave polarized along x, the backscattered x component mixes two amplitudes
# of the sphere, for the scattering in the plane of the polarization and perpendicular
# to it, which differ in the backward directions, and a scalar model has only one.
#
# Why is R less accurate than T? Not because the models compute it worse in absolute
# terms, but because it is a much smaller quantity, measured relative to itself:
#
# - the backscattered field is about 300 times weaker than the field scattered forward
#   (largest values about 0.008 against 2.3, for an incident amplitude 1), while the
#   absolute errors are comparable, about 0.01 on both (raw fields of the runs of the
#   paper, line y = 0);
# - the forward field depends mostly on the phase accumulated through the object, which
#   the voxels reproduce well; the backward one comes from the variation of the index
#   along z at the period λ/2n ≈ 0.2 µm (the Bragg condition of backscattering), so it
#   depends on the position of the surface of the sphere to a few tens of nm, which a
#   lateral pixel of 71 nm renders less well on its inclined parts.
#
# Accordingly, the error on R decreases with the lateral pixel: in the runs of the paper,
# halving it brings the error from 5.7 to 4.5 % for this sphere and from 8 to 4.7 % for
# the bead, while finer slices, more sub-samples or the anisotropic smoothing change it
# little.

field_maps(case_sphere; which = :R, models = [:sSN, :S1, :S2, :SN])

#-

profiles(case_sphere; which = :R, models = [:sSN, :S1, :S2, :SN])

#-

error_table(case_sphere)

# ## The sphere below a mirror
#
# The same sphere 0.25 µm below a perfect mirror: the light crosses it, reflects on the
# mirror, and crosses it again on its way back. All the models now give a returned field.
# It is dominated by the light transmitted twice through the sphere (largest value about
# 3.8), the backscattering of the sphere itself being a small part of it: the error is
# that of a double transmission, as small as on T.
# Expected: about 2.3 % for the BPM, 1.6 % for SSNP, 1.4 % for sFPSS-S, 2.5 % for
# vFPSS-S1, 0.15 % for vFPSS-S2 and 0.12 % for vFPSS-S.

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
# A bead of 3 µm, Δn = 0.26, with a phase delay of about 9 rad through its center. The
# truncations vFPSS-S1 and S2, in the real reference index, diverge on such a contrast
# and are not computed; sFPSS-S and vFPSS-S are the converged solutions, with the complex
# reference index. Expected on T: about 21 % for the BPM, 27 % for SSNP, 8.4 % for
# sFPSS-S and 1.2 % for vFPSS-S. Here the reflections inside the bead matter even in the
# scalar model (SSNP to sFPSS-S), and the polarization brings the rest (sFPSS-S to
# vFPSS-S). On R: about 8 % for vFPSS-S, which drops to 4.7 % with a pixel of 36 nm
# instead of 71 nm (runs of the paper), for a backscattered field about 34 times weaker
# than the field scattered forward; the scalar solution misses it completely (about
# 140 %).

case_bead = compute(:bead);
sample_section(case_bead)

#-

field_maps(case_bead; which = :T)

#-

profiles(case_bead; which = :T)

#-

field_maps(case_bead; which = :R, models = [:sS, :S])

#-

profiles(case_bead; which = :R, models = [:sS, :S])

#-

error_table(case_bead)

# The bead below the mirror, computed by default on GPU only (`BEAD_MIRROR`). Here the
# converged solutions use GMRES-DR (its basis of 40 vectors stored in half precision):
# BiCGStab needs 386 products for vFPSS-S and does not converge for sFPSS-S, GMRES-DR
# about 70 and 170, some 15 s each on a GPU. Expected: about 70 % for the BPM in double
# pass, 98 % for SSNP, 16 % for sFPSS-S and 1.8 % for vFPSS-S.

if BEAD_MIRROR
    case_bead_mirror = compute(:bead_mirror)
    field_maps(case_bead_mirror; which = :R)
end

#-

BEAD_MIRROR ? profiles(case_bead_mirror; which = :R) : nothing

#-

BEAD_MIRROR ? error_table(case_bead_mirror) : nothing

# ## Summary
#
# Errors in the pupil against MSTM, for every computed case: transmitted field T relative
# to the scattered field, reflected field R relative to itself ("none": the model has no
# reflected field).

summary_table([:sphere, :sphere_mirror, :bead, :bead_mirror])
