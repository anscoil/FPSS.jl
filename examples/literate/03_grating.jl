# # A resonant grating: resonances, discretization and convergence of the solver
#
# This notebook studies the resonant grating of the paper. Its lines, of index 3.8 (close
# to that of silicon), are 0.1 µm thick and fill 85 % of a period of 0.9 µm; they stand on
# a glass substrate of index 1.5 and are illuminated from the air at normal incidence. The
# thin layer of high index is a waveguide. At some wavelengths, a diffraction order of the
# grating couples to one of its guided modes, which leaks back into the order 0: these
# guided-mode resonances appear in the reflectance as sharp asymmetric peaks, of Fano
# shape. The structure is a demanding
# test of the vectorial split step, for three reasons: the contrast is strong (ε goes from
# 1 to 14.4), the walls are vertical, and in TM polarization the electric field crosses
# them.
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
# equation is then exact, and sFPSS-S solves the same discrete problem as vFPSS-S in about
# half the time. In TM, the field crosses the walls and only the vectorial model applies.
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
# same structure with scans of 1 nm and more grids; the values expected below come from
# its runs, restricted to the wavelengths used here.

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
# FMMAX uses the orders −40 to 40, every 4 nm; against 161 orders, its error on R is about
# 3×10⁻⁵ in TE and 6×10⁻⁵ in TM, well below that of FPSS. FPSS is computed every 8 nm,
# with 80 pixels per period (Δx = 11 nm) and 120 slices (Δz = 0.8 nm). The reference
# index is 1.9494 + 0.05i, whose real part is close to √(n1·n2) for reasons given in the
# section on the gauge. GMRES stops at a relative residual of 10⁻⁹.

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

# The runs of the paper, which stop at 1.80 µm, give over that range RMS differences of R
# of 5.9×10⁻⁴ in TE and 2.6×10⁻⁴ in TM; the table gives them in its first column. The
# largest differences, 4×10⁻³ and 1.4×10⁻³, lie on the steep flanks of the resonances,
# where a small shift of a peak changes R a lot. The energy balance R + T = 1 holds to
# 10⁻⁴. The small defect comes from the imaginary part of the reference index, which
# makes the propagation steps slightly lossy; it is an error of the splitting and
# decreases as Δz². GMRES takes 9 iterations in TE (17 at most) and 29 in TM (38 at most).
# In TE, sFPSS-S and vFPSS-S agree to the tolerance of the solver, about 10⁻⁹, with the
# same number of iterations, and sFPSS-S takes about half the time.

spectrum_table(ref, spectrum)

# ### Zoom on a resonance
#
# The TE resonance near 1.76 µm is a few nanometers wide. It is computed here with steps
# of 1 nm, with sFPSS-S and 40, 80 and 160 pixels per period. On such a narrow peak, the
# error of R mostly measures the shift of the peak relative to FMMAX. This shift decreases
# as the grid is refined; the paper finds about 0.01 nm with 160 pixels.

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
# order 0 are evanescent on both sides. The
# orders +1 and −1 form a standing wave of period Λ/2 along x, which stays close to the
# layer: it is the guided mode.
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
# The grid is refined from 20 to 160 pixels per period, with nz = 3Nx/2 slices, a ratio
# that keeps the stiffness value s of the next section near 0.33. The reflectance is
# computed at 66 wavelengths, every 16 nm, and compared with FMMAX using the orders −80 to
# 80, whose own error is about 4×10⁻⁶ in TE and 1×10⁻⁵ in TM. With the symmetric
# splitting, the error due to Δz is already negligible at these slice thicknesses, so that
# the error measured here is that of Δx.

const LAMS_CONV = scan_lambdas(16)    # 66 wavelengths
const NXS = [20, 40, 80, 160]
ref80 = fmmax(LAMS_CONV, 80; name = "convergence");

#-

conv = cached("grating_convergence", (LAMS_CONV, NXS)) do
    solve_all(vec([(λ, :vectorial, pol, grid(; Nx)) for λ in LAMS_CONV, pol in (:TE, :TM),
                   Nx in NXS]))
end
conv_table = convergence_table(ref80, conv, NXS);

# The runs of the paper give, for 20, 40, 80 and 160 pixels, RMS errors of
# 6.8×10⁻³, 2.3×10⁻³, 6.4×10⁻⁴ and 1.7×10⁻⁴ in TE, and 3.3×10⁻³, 7.5×10⁻⁴, 2.3×10⁻⁴ and
# 7.5×10⁻⁵ in TM. The error thus decreases about as Δx^1.7, and the paper finds the same
# values over 132 wavelengths. On these grids, the walls of the groove (0.135 µm wide,
# 15 % of the period) fall on pixel edges; the last section moves them.

convergence_figure(conv_table)

# ## Convergence of the solver
#
# ### Stiffness: the slice thickness in TM
#
# For a given pixel size, how thin must the slices be for the solver to converge? To
# answer, we count the GMRES iterations, up to 300, for grids of Nx pixels per period and
# nz slices over the 0.1 µm of the layer. One wavelength is enough, 1.3025 µm, away from
# the resonances, because the counts hardly depend on it.
#
# A split step alternates a propagation in the reference medium and a kick by ε − εg,
# where εg = Re(n0)² is the permittivity of the reference. In TM, the transverse orders of
# large kx are nearly static, and the kick acts on them with a strength that does not
# decrease with kx. Over one slice, this strength is about
#
#     s = κmax·Δz·max|ε − εg|/√(ε·εg),
#
# where κmax = π/Δx is the largest transverse wavevector of the grid, Δz = h/nz, and the
# maximum is taken over the materials. This is the left-hand side of the stiffness
# condition of the paper. When s exceeds about one, the round trip amplifies these orders
# and the solver fails, like an explicit integrator beyond its stability limit. The
# condition is therefore of the Courant type: it bounds Δz/Δx, and has nothing to do with
# accuracy. For this grating, s = 0.50·Nx/nz, so that grids with the same ratio Nx/nz have
# the same s. The TE polarization is not concerned, because the kick of an s-polarized
# order decreases as 1/kx, and neither is the scalar model.
#
# The left panel gives the number of TM iterations for each grid, with its value of s.
# The right panel plots the same numbers against s, with one line per number of pixels;
# if the condition is right, the grids with different numbers of pixels fall on a single
# curve.

const LAM_S = 1.3025
const NZS = [15, 30, 60, 120, 240]
stiff = cached("grating_stiffness", (LAM_S, NXS, NZS)) do
    solve_all(vec([(LAM_S, :vectorial, pol, grid(; Nx, nz)) for pol in (:TE, :TM),
                   Nx in NXS, nz in NZS]))
end
stiffness_figure(stiff; itmax = 300)

# In the runs of the paper, the TM iterations range from 22 to 48 as long as s is at most
# 0.67, whatever the number of pixels, and GMRES does not converge in 300 iterations once
# s reaches 1.34. Along a row of the map, at a fixed number of pixels, more slices lower s
# and the number of iterations. Along a column, at a fixed number of slices, more pixels
# raise them: when the pixels are refined, the slices must be refined with them.
#
# One case is worse than a failure. With 160 pixels and 15 slices (s = 5.4), GMRES stops
# after 2 iterations and reports convergence, although R + T − 1 is about 2.4 (in red).
# The round trip amplifies the stiff orders so much that the residual computed by GMRES
# no longer means anything.
#
# In TE, GMRES takes 8 or 9 iterations on every grid:

iteration_table(stiff, :TE; itmax = 300)

# ### The gauge: the reference index
#
# In every slice, the split step decomposes the field into forward and backward plane
# waves of a homogeneous reference medium of index n0, which we call the gauge. The exact
# solution does not depend on this choice, but the convergence of the solver does.
#
# The reason is the following. The error components that vary slowly along z are the
# slowest to die out. On such a component, each pass acts quasi-statically, and each
# material of the layer behaves, for the plane waves of the reference, like an interface
# with the reference. A round trip then multiplies the component by about ρ², where
#
#     ρ = (ε − εg)/(ε + εg)
#
# is the reflection coefficient of a p-polarized wave of large kx at the interface
# between the material ε and the reference εg (the quasi-static limit of the Fresnel
# coefficient). The closer ρ² comes to one, the slower the convergence.
#
# The right panel plots ρ² for the air of the grooves and for the lines against Re(n0).
# A reference close to one material is far from the other, and the larger of the two
# values is smallest where they are equal, that is for ε1/εg = εg/ε2, or εg = √(ε1·ε2)
# and n0 = √(n1·n2) = 1.95. The reference then lies halfway between the two materials on
# a logarithmic scale, in the same way as the index √(n1·n2) of an antireflection layer
# splits one impedance mismatch into two equal ones. Only the lowest and the highest
# index of the structure matter. In TE, ρ tends to zero at large kx, because the
# admittances of s-polarized waves then become equal in every medium, and the gauge
# matters little.
#
# On this thin layer, this effect dominates. In thick layers, such as the pillars of the
# next notebook, the orders that propagate in the reference but are evanescent in a
# material, or the reverse, add another constraint; the grazing order studied below is
# an example.
#
# The runs use the same wavelength, 40 pixels and 80 slices, so that s stays below 0.62
# for every gauge and the stiffness does not interfere. Re(n0) goes from 1, the index of
# the air, to 3.8, that of the lines, with Im(n0) = 0.05.

const RE_N0 = [1.0, 1.2, 1.4, 1.6, 1.8, 1.95, 2.2, 2.6, 3.0, 3.4, 3.8]
gauge = cached("grating_gauge", (LAM_S, RE_N0)) do
    gauge_grid(re) = grid(; Nx = 40, nz = 80, n0 = complex(re, 0.05))
    solve_all(vec([(LAM_S, :vectorial, pol, gauge_grid(re)) for pol in (:TE, :TM),
                   re in RE_N0]))
end
gauge_figure(gauge; itmax = 300)

# In the runs of the paper, GMRES takes 7 to 11 iterations in TE whatever the gauge. In
# TM, it takes 26 iterations at 1.95, 30 at 1.8 and 2.2, 53 at 1.4, 41 at 2.6 and about
# 100 at 1.2 and 3.4, and it does not converge at 1.0 and 3.8, where the reference is the
# air or the lines and ρ² = 0.76. The iterations thus rise in the same order as the larger
# ρ², but not in proportion to it: in the grating, the slowest eigenvalue of the round
# trip comes closer to one than ρ² (0.996 against 0.76 for n0 = 1). We attribute this to
# the singular fields at the walls, without having analyzed it further.

# ### A grazing order in a real reference
#
# Why does the reference index have an imaginary part? Consider λ = 0.878 µm, just above
# Λ·Re(n0)/2 = 0.8775 µm for n0 = 1.95. At this wavelength, the orders ±2 have just become
# evanescent in the reference, with a small decay rate κ, while they still propagate in
# the lines of index 3.8. In the basis of the reference, the kicks then act on these
# orders as a gain rather than as a phase, and each pass amplifies them by about e^(g·h),
# with g ≈ k0²·Δε/(2κ), which grows without bound as κ tends to zero. The round trip then
# has an eigenvalue far larger than 10¹⁶, so that no digit of the computation survives in
# double precision, and the solver converges on noise. An imaginary part of n0 bounds κ
# from below and prevents this.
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

# In the runs of the paper, with the real reference, GMRES reports convergence after 2
# iterations, with R of the order of 10³⁰ and a true residual of the order of 10¹⁸. With
# n0 = 1.95 + 0.05i, it converges in 15 iterations to R = 0.344, with R + T − 1 of
# 5×10⁻⁶ and a true residual of 5×10⁻⁸. Together with the stiff case above, this shows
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
# - Kottke's anisotropic subpixel smoothing gives each pixel the effective permittivity
#   tensor of a laminate of the two materials parallel to the wall: the arithmetic mean
#   ⟨ε⟩ for the field components along the wall (Ey and Ez here), and the harmonic mean
#   ⟨1/ε⟩⁻¹ for the component normal to it (Ex). These are the effective permittivities of
#   a stratified medium, for which the tangential electric field and the normal
#   displacement are continuous.
#
# Only the TM polarization is computed. In TE, the field is along the walls, and both
# smoothings give it the same permittivity ⟨ε⟩. The left panel shows the permittivity of
# the pixels over one period with 24 pixels; for Kottke's tensor it shows the component
# εxx, the others being equal to ⟨ε⟩.

const NX_CUT = [24, 44, 84]
cut = cached("grating_smoothing", (LAMS_CONV, NX_CUT)) do
    solve_all(vec([(λ, :vectorial, :TM, grid(; Nx, shift = 0.3, smoothing = s))
                   for λ in LAMS_CONV, Nx in NX_CUT, s in (:none, :iso, :aniso)]))
end
smooth_table = smoothing_table(ref80, cut, conv);

# In the runs of the paper, the staircase gives RMS errors of 1.1×10⁻², 6.1×10⁻³ and
# 3.4×10⁻³ for 24, 44 and 84 pixels: it converges only to first order, and is 3 to 15
# times worse than walls on pixel edges. The isotropic smoothing is worse still, with
# 3.0×10⁻², 1.6×10⁻² and 8.6×10⁻³, because the arithmetic mean is the wrong effective
# permittivity for the field normal to a wall. Kottke's tensor gives 1.5×10⁻³, 4.4×10⁻⁴
# and 1.7×10⁻⁴, and recovers the order of about 1.7 found for walls on pixel edges
# (3.3×10⁻³, 7.5×10⁻⁴ and 2.3×10⁻⁴ for 20, 40 and 80 pixels).

smoothing_figure(smooth_table, grid(; Nx = 24, shift = 0.3))

# ## Summary
#
# On this resonant grating of strong contrast, the converged vectorial split step
# reproduces FMMAX in both polarizations, with an error that decreases as Δx^1.7. In TE,
# the scalar model solves the same problem as the vectorial one, in half the time.
#
# The slice thickness is set by the stiffness condition in TM: the value s, proportional
# to Δz/Δx, must stay below about one, so that the slices must be refined with the
# pixels. Beyond this limit, the solver fails, or reports convergence on a wrong result.
# The reference index √(n1·n2) minimizes the number of TM iterations, and a small
# imaginary part protects against the orders at grazing incidence in the reference. In
# both failure cases, the true residual or the energy balance R + T reveals the problem
# at little cost.
#
# When the walls cut pixels, the TM polarization needs the anisotropic effective
# permittivity of Kottke's smoothing; the isotropic mean is worse than the staircase.
