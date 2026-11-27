# # A model cell and a cluster of beads: inclusions and multiple scattering
#
# The second set of tomography samples of the paper, after the spheres of notebook 01,
# with the same reference, models and comparison:
#
# - a model cell, 10 µm in diameter: a cytoplasm of index 1.36, an off-center nucleus
#   (1.37) holding a nucleolus (1.39), and three lipid droplets (1.48), at normal
#   incidence, below a perfect mirror, and at 30° of incidence;
# - a cluster of seven polystyrene beads, 1 µm in diameter (n = 1.59), in two layers,
#   where the light is scattered from bead to bead, alone and below the mirror.
#
# **Reference.** MSTM handles nested spheres (the nucleolus inside the nucleus inside the
# cytoplasm) as well as separate ones: it gives the exact field of both samples.
#
# **Models**, as in notebook 01 (see its sections on the truncations and on the SSNP):
#
# | model | what it computes |
# | --- | --- |
# | BPM | beam propagation method: angular-spectrum propagation and phase screens, scalar |
# | BPM 1/cos θ | the same, with the phase screens divided by cos θ at oblique incidence |
# | SSNP | split-step non-paraxial method: scalar wave equation, second order in z, propagated forward from the incident field |
# | sFPSS-S | scalar split-step of FPSS, converged fixed point: the best that a scalar model gives |
# | vFPSS-S1 | vectorial split-step of FPSS, one round trip: transmitted field of a multislice scheme, single reflections |
# | vFPSS-S2 | the same, two round trips: double reflections in the transmitted field |
# | vFPSS-S | the converged fixed point: all the multiple reflections |
#
# **The lipid droplets and the filter.** The truncations (S1, S2, and the SSNP) are
# physical approximations only with the reference index of the water. In that reference,
# the plane waves of transverse wavevector between k_water and k_lipid are evanescent in
# the water but propagate in the droplets, and every pass of a truncation amplifies them:
# the truncations diverge on the cell, although its contrast is a few percent. A filter
# of the transverse wavevectors |k⊥| ≤ k (kcut = 1) removes these orders and makes them
# converge, at the price of the light that the droplets send there. The converged
# solution vFPSS-S needs no filter: it uses the complex reference index 1.33 + 0.02i, with
# which BiCGStab converges in a few iterations.
#
# **What is compared**, as in notebook 01: the x component of the field for an incident
# wave polarized along x, transmitted (T) on the plane 1 µm behind the object and
# reflected (R) on the plane 1 µm in front of it, seen through an objective of numerical
# aperture 1.2; errors relative to the scattered field for T and to the reflected field
# for R, root mean square over the two incident polarizations in the tables.
#
# The cases are heavier than those of notebook 01 (windows of 20 to 30 µm): a GPU is
# recommended, a CPU takes a few tens of minutes. The results are kept in `data/` with
# their settings.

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
# Window (W, N) from `tomography/phantoms.toml`, absorbing bands of 3 µm for the cell and
# 2 µm for the beads, slices of 20 nm (40 nm at 30°). For the cell, the truncations use
# the filter kcut = 1 in the reference of the water, and the converged solution its own
# settings (`overrides`): reference 1.33 + 0.02i, no filter, one stored plane every two
# slices, BiCGStab. For the beads, slices of 10 nm and the reference 1.33 + 0.1i for the
# converged solutions; the truncations diverge there and are not computed.

const CELL_S = (; n0_re = 1.33, gauge_im = 0.02, kcut = 0.0, step = 2,
                solver = "bicgstab", itmax = 1500)
const BEADS = (; n0_re = 1.33, gauge_im = 0.1, dz = 0.01, step = 2, solver = "bicgstab",
               itmax = 1500)
const CASES = Dict(
    :cell => (; phantom = "cell", window = 3, absorber = 3.0, kcut = 1.0,
              models = [:BPM, :T1, :S1, :S2, :S], overrides = Dict(:S => CELL_S)),
    :cell_mirror => (; phantom = "cell", window = 3, absorber = 3.0, kcut = 1.0,
                     mirror_gap = 0.25, models = [:BPM, :T1, :S1, :S2, :S],
                     overrides = Dict(:S => CELL_S)),
    :cell30 => (; phantom = "cell", window = 4, tilt_deg = 30, dz = 0.04, absorber = 3.0,
                kcut = 1.0, models = [:BPM, :BPMt, :T1, :sSN, :S1, :S2]),
    :beads => (; phantom = "beads", window = 1, absorber = 2.0, BEADS...,
               models = [:BPM, :T1, :sS, :S]),
    :beads_mirror => (; phantom = "beads", window = 1, absorber = 2.0, mirror_gap = 0.25,
                      BEADS..., models = [:BPM, :T1, :S]),
);

# ## The cell at normal incidence
#
# The largest index along y and along z shows the inclusions, most of them off the plane
# y = 0: the nucleus and its nucleolus inside the cytoplasm, and the three lipid
# droplets, the strongest scatterers.

case_cell = compute(:cell);
sample_section(case_cell; projection = true)

# The transmitted field. Expected (runs of the paper): about 1.7 % for the BPM, 1.4 % for
# SSNP, 2.3 % for vFPSS-S1, 0.31 % for vFPSS-S2 and 0.14 % for the converged vFPSS-S.
# As for the weak sphere, the forward pass alone (S1) does no better than the BPM, and
# the second round trip brings the gain.

field_maps(case_cell; which = :T)

#-

profiles(case_cell; which = :T)

# The reflected field, which the lipid droplets dominate. The filter removes the light
# that they send at grazing angles, and the truncations, which need it, keep errors of
# about 20 % (S1 and S2); only the converged solution without filter gets it, at about
# 6 %.

field_maps(case_cell; which = :R, models = [:S1, :S2, :S])

#-

profiles(case_cell; which = :R, models = [:S1, :S2, :S])

#-

error_table(case_cell)

# ## The cell below a mirror
#
# The cell 0.25 µm below a perfect mirror: the light crosses it twice. Expected: about
# 5 % for the BPM in double pass (rMSBP), 1.9 % for SSNP in double pass, 6 % for
# vFPSS-S1, 0.8 % for vFPSS-S2, which adds the bounces between the cell and the mirror,
# and 0.3 % for the converged solution (runs of the paper, with a mirror of permittivity
# -10⁸ instead of the exact mirror used here).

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
# The incident wave is tilted by 30° in the plane xz (to the nearest order of the
# periodic window), in a wider window, since the light drifts sideways over the depth of
# the cell. The maps cover the whole compared region.
#
# Two effects appear that normal incidence hides. The BPM accumulates the phase of each
# screen over the slice thickness dz instead of the oblique path dz/cos θ: without the
# correction of the screens, its error rises to about 22 %, against 3.8 % with it. And
# the scalar models treat both polarizations alike, whereas the scattering of the
# polarization in the plane of incidence (p) differs from that of the perpendicular one
# (s): a non-paraxial scalar model overestimates the p scattering by about 1/cos θ, and
# its errors differ between p and s, those of the vectorial models much less. Expected
# on T: about 3.8 % for the corrected BPM, 2.3 % for SSNP, 2.7 % for vFPSS-S1 and 0.30 %
# for vFPSS-S2; the scalar fixed point sFPSS-S (Neumann iterations, stopped at 50 here)
# does no better than SSNP. No converged vectorial solution is computed at this angle.

case_cell30 = compute(:cell30);
sample_section(case_cell30; projection = true)

#-

field_maps(case_cell30; which = :T)

#-

profiles(case_cell30; which = :T)

# Errors on the transmitted field for each incident polarization. Expected (paper):
# corrected BPM 3.2 % (p) and 4.2 % (s), SSNP 2.9 % and 1.6 %, sFPSS-S 2.8 % and 1.5 %,
# vFPSS-S2 0.23 % and 0.35 %.

polarization_table(case_cell30; models = [:BPMt, :T1, :sSN, :S2])

#-

error_table(case_cell30)

# ## The cluster of beads
#
# Seven beads of 1 µm in two layers: the light scattered by one bead reaches the others.
# The truncations diverge on such a contrast in the reference of the water; the converged
# solutions use the reference 1.33 + 0.1i. Expected on T: about 9 % for the BPM, 12 % for
# SSNP, 7 % for the converged scalar sFPSS-S and 1.1 % for vFPSS-S; on R, 5.5 % for
# vFPSS-S, whereas the scalar solution misses it (about 100 %).

case_beads = compute(:beads);
sample_section(case_beads; projection = true)

#-

field_maps(case_beads; which = :T)

#-

profiles(case_beads; which = :T)

#-

field_maps(case_beads; which = :R, models = [:sS, :S])

#-

profiles(case_beads; which = :R, models = [:sS, :S])

#-

error_table(case_beads)

# ## The cluster below a mirror
#
# Expected: about 13 % for the BPM in double pass, 11 % for SSNP in double pass, 1.2 % for
# vFPSS-S.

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
# Errors in the pupil against MSTM: transmitted field T relative to the scattered field,
# reflected field R relative to itself ("none": the model has no reflected field; "—":
# not computed). The corrected BPM (1/cos θ) is computed at 30° only.

summary_table([:cell, :cell_mirror, :cell30, :beads, :beads_mirror];
              columns = (:BPM, :BPMt, :T1, :sSN, :S1, :S2, :SN))
