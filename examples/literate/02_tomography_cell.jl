# # A model cell and a cluster of beads: inclusions and multiple scattering
#
# This notebook studies the second set of tomography samples of the paper, after the
# spheres of notebook 01, with the same reference, the same models and the same
# comparison. There are two samples:
#
# - a model cell, 10 µm in diameter, made of a cytoplasm of index 1.36, an off-center
#   nucleus of index 1.37 holding a nucleolus of index 1.39, and three lipid droplets of
#   index 1.48. It is computed at normal incidence, below a perfect mirror, and at 30° of
#   incidence;
# - a cluster of seven polystyrene beads, 1 µm in diameter and of index 1.59, arranged in
#   two layers, so that the light scattered by one bead reaches the others. It is computed
#   alone and below the mirror.
#
# **Reference.** MSTM handles nested spheres (the nucleolus inside the nucleus, itself
# inside the cytoplasm) as well as separate ones, and therefore gives the exact field of
# both samples.
#
# **Models.** The models are those of notebook 01, whose sections on the truncations and
# on the SSNP explain what each one computes:
#
# | model | what it computes |
# | --- | --- |
# | BPM | beam propagation method: angular-spectrum propagation and phase screens, scalar |
# | BPM 1/cos θ | the same, with the phase screens divided by cos θ at oblique incidence |
# | SSNP | split-step non-paraxial method: scalar wave equation, second order in z, propagated forward from the incident field |
# | sFPSS-S | scalar split step of FPSS, converged fixed point: the best that a scalar model gives |
# | vFPSS-S1 | vectorial split step of FPSS, one round trip: transmitted field of a multislice scheme, single reflections |
# | vFPSS-S2 | the same, two round trips: double reflections in the transmitted field |
# | vFPSS-S | the converged fixed point, with all the multiple reflections |
#
# **The lipid droplets and the filter.** The truncations (vFPSS-S1, vFPSS-S2 and the SSNP)
# are physical approximations only when the reference index is that of the water. In this
# reference, the plane waves whose transverse wavevector lies between k_water and k_lipid
# are evanescent in the water but propagate in the droplets, and every pass of a
# truncation amplifies them. The truncations therefore diverge on the cell, although its
# contrast is only a few percent. A filter that keeps the transverse wavevectors
# |k⊥| ≤ k (kcut = 1) removes these plane waves and makes the truncations converge, at
# the price of the light that the droplets scatter in those directions. The converged
# solution vFPSS-S needs no filter. It uses the complex reference index 1.33 + 0.02i,
# with which BiCGStab converges in a few iterations.
#
# **What is compared.** As in notebook 01, the comparison uses the x component of the
# field for an incident wave polarized along x. The transmitted field T is taken on the
# plane 1 µm behind the object and the reflected field R on the plane 1 µm in front of it,
# both filtered by an objective of numerical aperture 1.2. The error on T is relative to
# the scattered field, the error on R relative to the reflected field, and the tables give
# their root mean square over the two incident polarizations.
#
# The cases are heavier than those of notebook 01, with windows of 20 to 30 µm. A GPU is
# recommended; on a CPU, the notebook takes a few tens of minutes. The results are kept in
# `data/` with their settings.

const DEVICE = Symbol(get(ENV, "FPSS_DEVICE", "cpu"))   # :gpu: FPSS_DEVICE=gpu, see make_notebooks.jl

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
# The windows (W, N) come from `tomography/phantoms.toml`. The absorbing bands are 3 µm
# wide for the cell and 2 µm for the beads, and the slices are 20 nm thick (40 nm at
# 30°). For the cell, the truncations use the filter kcut = 1 in the reference of the
# water, and the converged solutions have their own settings (`overrides`): the reference
# 1.33 + 0.02i, no filter, one stored plane every two slices, and BiCGStab. At 30°, they
# keep slices of 20 nm, since the splitting error of the complex reference grows with the
# slice thickness, and store one plane every four slices. For the beads,
# the slices are 10 nm thick and the converged solutions use the reference 1.33 + 0.1i,
# while the truncations use the filter kcut = 1 in the reference of the water, as for the
# bead of notebook 01.

const CELL_S = (; n0_re = 1.33, gauge_im = 0.02, kcut = 0.0, step = 2,
                solver = "bicgstab", itmax = 1500)
const CELL30_S = (; CELL_S..., dz = 0.02, step = 4)   # same stored planes as dz = 0.04
const BEADS = (; n0_re = 1.33, gauge_im = 0.1, dz = 0.01, step = 2, solver = "bicgstab",
               itmax = 1500)
const FILTERED = Dict(:S1 => (; kcut = 1.0), :S2 => (; kcut = 1.0))   # truncations
const CASES = Dict(
    :cell => (; phantom = "cell", window = 3, absorber = 3.0, kcut = 1.0,
              models = [:BPM, :T1, :S1, :S2, :S], overrides = Dict(:S => CELL_S)),
    :cell_mirror => (; phantom = "cell", window = 3, absorber = 3.0, kcut = 1.0,
                     mirror_gap = 0.25, models = [:BPM, :T1, :S1, :S2, :S],
                     overrides = Dict(:S => CELL_S)),
    :cell30 => (; phantom = "cell", window = 4, tilt_deg = 30, dz = 0.04, absorber = 3.0,
                kcut = 1.0, models = [:BPM, :BPMt, :T1, :sS, :S1, :S2, :S],
                overrides = Dict(:S => CELL30_S, :sS => CELL30_S)),
    :beads => (; phantom = "beads", window = 1, absorber = 2.0, BEADS...,
               models = [:BPM, :T1, :sS, :S1, :S2, :S], overrides = FILTERED),
    :beads_mirror => (; phantom = "beads", window = 1, absorber = 2.0, mirror_gap = 0.25,
                      BEADS..., models = [:BPM, :T1, :S1, :S2, :S], overrides = FILTERED),
);

# ## The cell at normal incidence
#
# The figure shows the largest index along y and along z. It reveals the inclusions, most
# of which lie off the plane y = 0: the nucleus and its nucleolus inside the cytoplasm,
# and the three lipid droplets, which are the strongest scatterers.

case_cell = compute(:cell);
sample_section(case_cell; projection = true)

# As for the weak sphere of notebook 01, the forward models and the single round trip stay
# at errors of the same level on the transmitted field, and the vectorial model becomes
# much more accurate with the second round trip, slightly more when converged.

field_maps(case_cell; which = :T)

#-

profiles(case_cell; which = :T)

# The reflected field is dominated by the lipid droplets. The filter removes the light
# that they reflect at grazing angles, so that the truncations vFPSS-S1 and vFPSS-S2,
# which need the filter, stay far from MSTM. Only the converged solution, which needs no
# filter, captures this light and gives the reflected field accurately.

field_maps(case_cell; which = :R, models = [:S1, :S2, :S])

#-

profiles(case_cell; which = :R, models = [:S1, :S2, :S])

#-

error_table(case_cell)

# ## The cell below a mirror
#
# The cell is placed 0.25 µm below a perfect mirror, so that the light crosses it twice. The
# second round trip, which adds the bounces between the cell and the mirror, makes the
# vectorial model much more accurate than the forward models in double pass and the single
# round trip, and the converged solution more accurate still. The runs of the paper
# modeled the mirror by a medium of permittivity −10⁸, whereas the notebook uses an exact
# mirror, a reflection coefficient of −1 on every mode.

case_cell_mirror = compute(:cell_mirror);
sample_section(case_cell_mirror; projection = true)

#-

field_maps(case_cell_mirror; which = :R)

#-

profiles(case_cell_mirror; which = :R)

#-

error_table(case_cell_mirror)

# ## The cell at 30°
#
# The incident wave is tilted by 30° in the plane xz, rounded to the nearest order of the
# periodic window. The window is wider, because the light drifts sideways over the depth
# of the cell, and the maps cover the whole compared region.
#
# Two effects appear that normal incidence hides. First, the BPM accumulates the phase of
# each screen over the slice thickness dz instead of the oblique path dz/cos θ. Without a
# correction of the screens, its error is much larger than when the screens are divided by
# cos θ, as the table shows. Second, the scalar models treat both polarizations alike,
# whereas the polarization in the plane of incidence (p) is scattered differently from the
# perpendicular one (s). A non-paraxial scalar model overestimates the scattering in p by
# about 1/cos θ, and its errors differ between p and s much more than those of the vectorial
# models.
#
# At this angle too, the vectorial model with two round trips is much more accurate on T
# than the scalar models and the single round trip. The converged solutions, scalar and
# vectorial, are computed by BiCGStab in the reference 1.33 + 0.02i without filter.

case_cell30 = compute(:cell30);
sample_section(case_cell30; projection = true)

#-

field_maps(case_cell30; which = :T)

#-

profiles(case_cell30; which = :T)

# The next table separates the two incident polarizations. The non-paraxial scalar models,
# SSNP and sFPSS-S, are less accurate in p than in s, as expected from their overestimate
# of the scattering in p, whereas the vectorial model treats both alike.

polarization_table(case_cell30; models = [:BPMt, :T1, :sS, :S2, :S])

#-

error_table(case_cell30)

# ## The cluster of beads
#
# Seven beads of 1 µm are arranged in two layers, so that the light scattered by one bead
# reaches the others. The converged solutions use the reference 1.33 + 0.1i, and the
# truncations the filter kcut = 1 in the reference of the water, as for the polystyrene
# bead of notebook 01. The forward models and the converged scalar solution stay far from
# MSTM on T. The second round trip improves markedly on the first, the light scattered from
# bead to bead being partly captured by the double reflections, but only the converged
# vectorial solution is accurate. It also gives the reflected field, which the scalar
# solution and the filtered truncations miss.

case_beads = compute(:beads);
sample_section(case_beads; projection = true)

#-

field_maps(case_beads; which = :T)

#-

profiles(case_beads; which = :T)

#-

field_maps(case_beads; which = :R, models = [:sS, :S1, :S2, :S])

#-

profiles(case_beads; which = :R, models = [:sS, :S1, :S2, :S])

#-

error_table(case_beads)

# ## The cluster below a mirror
#
# The cluster is placed 0.25 µm below the mirror. The forward models in double pass remain
# far from MSTM. The second round trip of the filtered truncations, which adds the bounces
# between the beads and the mirror, comes much closer than the first, whereas the converged
# vectorial solution stays as accurate as without the mirror.

case_beads_mirror = compute(:beads_mirror);
sample_section(case_beads_mirror; projection = true)

#-

field_maps(case_beads_mirror; which = :R)

#-

profiles(case_beads_mirror; which = :R)

#-

error_table(case_beads_mirror)

# ## Summary
#
# The table gathers the errors against MSTM: the transmitted field T relative to the
# scattered field, and the reflected field R relative to itself. "none" marks a model that
# gives no reflected field, and "—" a model that was not computed. The BPM corrected by
# 1/cos θ is computed at 30° only.
#
# The conclusions of notebook 01 hold for these samples, which are closer to real ones. On
# the cell, of weak contrast, the vectorial model with two round trips is much more
# accurate than the forward models on the transmitted field, at normal and oblique
# incidence and below a mirror; at 30°, the scalar models also treat the two polarizations
# wrongly. The lipid droplets make the truncations diverge in the reference of the water,
# unless the plane waves at grazing angles are filtered, which costs the reflected field its
# accuracy; the converged solution needs no filter. On the cluster of beads, where the light
# is scattered from bead to bead, the filtered truncations improve with the second round
# trip, but only the converged vectorial solution is accurate, on T as on R.

summary_table([:cell, :cell_mirror, :cell30, :beads, :beads_mirror];
              columns = (:BPM, :BPMt, :T1, :sSN, :S1, :S2, :SN))
