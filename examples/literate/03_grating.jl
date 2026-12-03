# # A resonant grating: resonances, discretization and convergence of the solver
#
# This notebook studies the resonant grating of the paper. Its lines, of index 3.8 (close to
# that of silicon), are 0.1 µm thick and fill 85 % of a period of 0.9 µm; they stand on a
# glass substrate of index 1.5 and are illuminated from the air at normal incidence. The
# thin layer of high index is a waveguide. At some wavelengths, a diffraction order of the
# grating couples to one of its guided modes, which leaks back into the order 0: these
# guided-mode resonances appear in the reflectance as sharp asymmetric peaks, of Fano shape.
# The structure is a demanding test of the vectorial split step, for three reasons: the
# contrast is strong (ε goes from 1 to 14.4), the walls are vertical, and in TM polarization
# the electric field crosses them.
#
# The spectra are computed from 0.75 to 2.0 µm. The paper stops at 1.80 µm, which cuts the
# resonance at 1.76 µm in its decreasing tail; beyond 1.9 µm the reflectance only
# decreases slowly, with no other resonance. The indices are taken constant over the whole
# range.
#
# **Reference.** The reference is FMMAX, a rigorous coupled-wave analysis. It is exact
# along z for a layer invariant in z, and it uses Li's factorization rules for the field
# normal to the walls, so that it converges quickly with the number of orders.
#
# **Models.** Two models of FPSS are compared with it, both solved to convergence by GMRES
# with the symmetric (Strang) splitting:
#
# | model | what it computes |
# | --- | --- |
# | sFPSS-S | scalar split step, TE polarization only |
# | vFPSS-S | vectorial split step, TE and TM polarizations |
#
# The grating is invariant along y, so that one row of pixels describes it. In TE, the
# electric field is along the lines and has no component along z. The scalar wave
# equation is then exact, and sFPSS-S solves the same discrete problem as vFPSS-S, at a
# lower cost. In TM, the field crosses the walls and only the vectorial model applies.
# The sections on the convergence of the solver use the vectorial model in both
# polarizations, so that they can be compared.
#
# **Content.** The notebook first compares the spectra with FMMAX and looks at a resonance
# more closely, then shows the near field at and off resonance. It then measures the
# convergence with the pixel size, and studies the convergence of the solver: the
# condition on the slice thickness in TM, the choice of the reference index, and a case
# where the solver reports convergence on a wrong result. The last section moves the walls
# so that they cut pixels, and compares three ways of filling those pixels.
#
# The problems are one-dimensional and small. They run on the CPU, even with the `--gpu`
# option, one wavelength per Julia thread, so that Julia should be started with several
# threads. The notebook takes a minute or two, most of it spent in FMMAX and in the
# compilation, and the results are kept in `data/` with their settings. The paper uses the
# same structure with scans of 1 nm and more grids.

using FPSS
using CairoMakie
using FFTW
using LinearAlgebra
include("common.jl")
include(joinpath("grating", "grating.jl"))
include(joinpath("grating", "notebook.jl"))
FFTW.set_num_threads(1)     # one problem per Julia thread
BLAS.set_num_threads(1)
set_theme!(fontsize = 15, Axis = (; titlefont = :regular))
println("$(Threads.nthreads()) Julia threads")

# ## The structure

structure_figure()

# ## The spectrum
#
# FMMAX uses the orders −40 to 40, every 4 nm. Its own error, measured in the paper against
# 161 orders, is well below that of FPSS. FPSS is computed every 8 nm, with 80 pixels per
# period (Δx = 11 nm) and 120 slices (Δz = 0.8 nm). The reference index is 1.9494 + 0.05i,
# whose real part is close to √(n1·n2), the value that the section on the gauge finds best
# for this grating. GMRES stops at a relative residual of 10⁻⁹.

const LAM_MAX = GRATING["scan"]["lam_max_spectrum"]
const LAMS_REF = scan_lambdas(4; lam_max = LAM_MAX)   # 314 wavelengths
const LAMS = scan_lambdas(8; lam_max = LAM_MAX)       # 157 wavelengths
const G = grid(; Nx = 80)             # nz = 120
ref = fmmax(LAMS_REF, 40; name = "spectrum");

#-

const MODELS = ((:vectorial, :TE), (:vectorial, :TM), (:scalar, :TE))
spectrum = cached("grating_spectrum", (LAMS, G)) do
    solve_all([(λ, model, pol, G) for λ in LAMS for (model, pol) in MODELS])
end
spectrum_figure(ref, spectrum)

# Both models follow FMMAX over the whole spectrum, resonances included. The largest
# differences sit on the steep flanks of the resonances, where a small shift of a peak
# changes R a lot. The table gives the differences, the defect of the energy balance R + T =
# 1, the iterations and the times. The small defect of the energy balance comes from the
# imaginary part of the reference index, which makes the propagation steps slightly lossy;
# it is an error of the splitting and decreases as Δz². GMRES needs more iterations in TM
# than in TE. In TE, sFPSS-S and vFPSS-S agree to the tolerance of the solver, and the
# scalar model is faster.

spectrum_table(ref, spectrum)

# ### Zoom on a resonance
#
# The TE resonance near 1.76 µm is a few nanometers wide. It is computed here with steps
# of 1 nm, with sFPSS-S and 40, 80 and 160 pixels per period. On such a narrow peak, the
# error of R mostly measures the shift of the peak relative to FMMAX. This shift decreases
# as the grid is refined.

const LAMS_ZOOM = filter(λ -> 1.7305 <= λ <= 1.7805, scan_lambdas(1))
ref_zoom = fmmax(LAMS_ZOOM, 40; name = "zoom")
zoom = cached("grating_zoom", (LAMS_ZOOM, :scalar, 40, 80, 160)) do
    [Nx => solve_all([(λ, :scalar, :TE, grid(; Nx)) for λ in LAMS_ZOOM])
     for Nx in (40, 80, 160)]
end
zoom_figure(ref_zoom, zoom, :TE)

#-

peaks = peak_table(ref_zoom, zoom, :TE)
λ_res = peaks[80];          # the resonance of the grid of the near field

# ## The near field
#
# Above and below the grating, the media are homogeneous. Each diffraction order m, of
# transverse wavevector 2πm/Λ, propagates or decays there with
# kz = √(k²n² − (2πm/Λ)²), so that the orders computed by FPSS give the field exactly,
# evanescent orders included. The maps show |E| over the incident amplitude on two
# periods. The field inside the layer is not computed here.
#
# The first map is in TE at 1.30 µm, away from any resonance. Above the grating, the
# incident and reflected waves form a standing wave along z; below it, the transmitted
# wave is nearly uniform.
#
# The second map is at the TE resonance found above. This wavelength is longer than the
# Rayleigh wavelength of the substrate, Λ·n3 = 1.35 µm, so that all the orders except the
# order 0 are evanescent on both sides. The orders +1 and −1 form a standing wave of period
# Λ/2 along x, which stays close to the layer: it is the guided mode.
#
# The third map is at the TE resonance near 1.09 µm. This wavelength is shorter than the
# Rayleigh wavelength of the substrate, so that the orders ±1 propagate in it, at about
# 54°, and carry light away from the grating on that side.
#
# The last map is at the TM resonance near 0.80 µm, shorter than the Rayleigh wavelength
# of the air, Λ·n1 = 0.9 µm: the orders ±1 propagate on both sides, at about 62° in the
# air.

near = cached("grating_near_field", (λ_res, G)) do
    [solve_grating(λ, :vectorial, pol, G; fields = true)
     for (λ, pol) in ((1.3025, :TE), (λ_res, :TE), (1.0865, :TE), (0.7966, :TM))]
end
x = range(0, 2ST["period"]; length = 361)
z_above, z_below = range(-0.6, 0; length = 151), range(ST["h"], ST["h"] + 0.6; length = 151)
maps = [near_field(s, G; x, z_above, z_below) for s in near]
near_field_figure(maps; titles = [@sprintf("%s, λ = %.4f µm, R = %.2f", s.pol, s.λ, s.R)
                                  for s in near])

# ## Convergence in the pixel size
#
# The grid is refined from 20 to 160 pixels per period, with nz = 3Nx/2 slices, a ratio that
# keeps the slices well inside the stiffness condition of the next section. The reflectance
# is computed at 66 wavelengths, every 16 nm, and compared with FMMAX using the orders −80
# to 80, whose own error is negligible here. The error is the root mean square of
# R − R_FMMAX over these wavelengths. With the symmetric splitting, the error due to Δz is
# already negligible at these slice thicknesses, so that the error measured here is that
# of Δx.

const LAMS_CONV = scan_lambdas(16)    # 66 wavelengths
const NXS = [20, 40, 80, 160]
ref80 = fmmax(LAMS_CONV, 80; name = "convergence");

#-

conv = cached("grating_convergence", (LAMS_CONV, NXS)) do
    solve_all(vec([(λ, :vectorial, pol, grid(; Nx)) for λ in LAMS_CONV, pol in (:TE, :TM),
                   Nx in NXS]))
end
conv_table = convergence_table(ref80, conv, NXS);

# In both polarizations, the error decreases steadily as the pixels are refined, faster than
# at first order, as the slopes of the figure show. On these grids, the walls of the groove
# fall on pixel edges; the last section moves them.

convergence_figure(conv_table)

# ## Convergence of the solver
#
# ### Stiffness: the slice thickness in TM
#
# For a given pixel size, how thin must the slices be for the solver to converge well? To
# answer, we count the GMRES iterations, up to 300, for grids of Nx pixels per period and
# nz slices over the 0.1 µm of the layer. One wavelength is enough, 1.3025 µm, away from
# the resonances, because the counts hardly depend on it.
#
# Beyond some slice thickness, the number of iterations rises sharply, although the
# converged result barely changes, and when the pixels are refined, the slices must be
# refined in the same proportion. The paper states this observation as the condition
#
#     s = κmax·Δz ≲ C,
#
# where κmax = π/Δx is the largest transverse wavevector of the grid, Δz = h/nz is the
# thickness of a slice, and C is a constant of order one, which depends on the structure
# and on the gauge and which we do not derive. For this grating, s is proportional to
# Nx/nz, so that grids with the same ratio have the same s. The line s = 1 serves as a
# landmark.
#
# The left panel gives the number of TM iterations for each grid, with its value of s.
# The right panel plots the same numbers against s, with one line per number of pixels.
# If the condition holds, the grids with different numbers of pixels fall on a single
# curve.

const LAM_S = 1.3025
const NZS = [15, 30, 60, 120, 240]
stiff = cached("grating_stiffness", (LAM_S, NXS, NZS)) do
    solve_all(vec([(LAM_S, :vectorial, pol, grid(; Nx, nz)) for pol in (:TE, :TM),
                   Nx in NXS, nz in NZS]))
end
stiffness_figure(stiff; itmax = 300)

# The grids with different numbers of pixels do fall on a single curve. As long as s stays
# small, GMRES converges in a moderate number of iterations whatever the number of pixels.
# Beyond a value of s of order one, the number of iterations explodes and GMRES no longer
# converges, and this value is the constant C of this grating in this gauge. Along a row of
# the map, at a fixed number of pixels, more slices lower s and the number of iterations.
# Along a column, at a fixed number of slices, more pixels raise them, so that the slices
# must be refined together with the pixels.
#
# One case is worse than a failure. With 160 pixels and 15 slices, far beyond the limit,
# GMRES stops almost at once and reports convergence, although the energy balance is
# grossly violated (in red). The residual that GMRES updates no longer matches the true
# residual of the solution.
#
# In TE, GMRES takes about the same small number of iterations on every grid:

iteration_table(stiff, :TE; itmax = 300)

# ### The gauge: the reference index
#
# In every slice, the split step decomposes the field into forward and backward plane
# waves of a homogeneous reference medium of index n0, which we call the gauge. The exact
# solution does not depend on this choice, but the convergence of the solver does. We scan
# the real part of n0 from 1, the index of the air, to 3.8, that of the lines, with
# Im(n0) = 0.05. The runs use the same wavelength, 40 pixels and 80 slices, a ratio at
# which the previous section shows no sign of stiffness.

const RE_N0 = [1.0, 1.2, 1.4, 1.6, 1.8, 1.95, 2.2, 2.6, 3.0, 3.4, 3.8]
gauge = cached("grating_gauge", (LAM_S, RE_N0)) do
    gauge_grid(re) = grid(; Nx = 40, nz = 80, n0 = complex(re, 0.05))
    solve_all(vec([(LAM_S, :vectorial, pol, gauge_grid(re)) for pol in (:TE, :TM),
                   re in RE_N0]))
end
gauge_figure(gauge; itmax = 300)

# In TE, the gauge hardly matters. In TM, the number of iterations is smallest when the
# reference index is near √(n1·n2), the geometric mean of the indices of the air and of the
# lines, and it grows on both sides. With the reference equal to the air or to the lines,
# GMRES does not converge. The geometric mean is a good choice for this grating, but not a
# general rule. On structures made mostly of the low-index medium, a lower index can
# converge much faster.

# ### A grazing order in a real reference
#
# Why does the reference index have an imaginary part? Consider λ = 0.878 µm, just above
# Λ·Re(n0)/2 = 0.8775 µm for n0 = 1.95. At this wavelength, the orders ±2 have just become
# evanescent in the reference, so that their kz nearly vanishes, while they still
# propagate in the lines of index 3.8. The decomposition into forward and backward
# amplitudes divides by kz, and the passes amplify these orders so strongly that no digit
# of the computation survives in double precision. The solver then converges on noise. An
# imaginary part of n0 keeps kz away from zero and prevents this.
#
# The two runs below are in TE, with 40 pixels and 80 slices, first with n0 = 1.95 and
# then with n0 = 1.95 + 0.05i. The true residual of each solution is computed from one
# more round trip.

pitfall = cached("grating_grazing", (0.878, 1.95)) do
    [solve_grating(0.878, :vectorial, :TE, grid(; Nx = 40, nz = 80, n0); check = true)
     for n0 in (1.95 + 0im, 1.95 + 0.05im)]
end
for r in pitfall
    @printf("n0 = %-12s GMRES: %3d iterations, solved = %-5s R = %9.3g, ",
            string(r.g.n0), r.niter, r.solved, r.R)
    @printf("|R+T-1| = %8.1e, true residual %8.1e\n", abs(r.R + r.T - 1), r.residual)
end

# With the real reference, GMRES reports convergence almost at once, on an absurd
# reflectance that its true residual exposes immediately. With the imaginary part, it
# converges normally, to a physical result. Together with the stiff case above, this shows
# that a solution should be checked, either by its true residual or, in a lossless
# structure, by R + T, which costs nothing.

# ## Walls that cut pixels
#
# On the grids used so far, the walls of the groove fall exactly on pixel edges. In
# general, a wall crosses a pixel, which then contains both materials and must be given an
# effective permittivity. To study this case, the grating is shifted by 0.3 pixel, and the
# grids have 24, 44 and 84 pixels per period, so that the groove covers 3.6, 6.6 and 12.6
# pixels and both of its walls cross pixels. Three choices of the effective permittivity
# are compared:
#
# - the staircase gives each pixel the permittivity of the material at its center, so
#   that the walls move by whole pixels;
# - the isotropic subpixel smoothing gives each pixel the arithmetic mean ⟨ε⟩ of the
#   permittivity over its area;
# - the anisotropic subpixel smoothing gives each pixel the effective permittivity
#   tensor of a laminate of the two materials parallel to the wall: the arithmetic mean
#   ⟨ε⟩ for the field components along the wall (Ey and Ez here), and the harmonic mean
#   ⟨1/ε⟩⁻¹ for the component normal to it (Ex). These are the effective permittivities of
#   a stratified medium, for which the tangential electric field and the normal
#   displacement are continuous.
#
# Only the TM polarization is computed. In TE, the field is along the walls, and both
# smoothings give it the same permittivity ⟨ε⟩. The left panel shows the permittivity of
# the pixels over one period with 24 pixels; for the smoothed tensor it shows the component
# εxx, the others being equal to ⟨ε⟩.

const NX_CUT = [24, 44, 84]
cut = cached("grating_smoothing", (LAMS_CONV, NX_CUT)) do
    solve_all(vec([(λ, :vectorial, :TM, grid(; Nx, shift = 0.3, smoothing = s))
                   for λ in LAMS_CONV, Nx in NX_CUT, s in (:none, :iso, :aniso)]))
end
smooth_table = smoothing_table(ref80, cut, conv);

# The staircase converges only to first order, and is much less accurate than with the
# walls on pixel edges. The isotropic smoothing is worse still, because the arithmetic mean
# is the wrong effective permittivity for the field normal to a wall. The smoothed tensor
# restores both the accuracy and the order found with the walls on pixel edges.

smoothing_figure(smooth_table, grid(; Nx = 24, shift = 0.3))

# ## Summary
#
# On this resonant grating of strong contrast, the converged vectorial split step
# reproduces FMMAX in both polarizations, with an error that decreases faster than at first
# order in Δx. In TE, the scalar model solves the same problem as the vectorial one, faster.
#
# The slice thickness is limited in TM by the product s = κmax·Δz, proportional to Δz/Δx,
# so that the slices must be refined with the pixels. Beyond a value of order one, the
# solver fails, or reports convergence on a wrong result. For this grating, the reference
# index √(n1·n2) minimizes the number of TM iterations, and a small imaginary part protects
# against the orders at grazing incidence in the reference. In
# both failure cases, the true residual or the energy balance R + T reveals the problem
# at little cost.
#
# When the walls cut pixels, the TM polarization needs the anisotropic effective
# permittivity of the anisotropic smoothing; the isotropic mean is worse than the staircase.
