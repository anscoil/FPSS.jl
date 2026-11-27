# # A resonant grating: resonances, discretization and convergence of the solver
#
# The resonant grating of the paper: lines of silicon-like index 3.8, 0.1 µm thick,
# filling 85 % of a period of 0.9 µm, on a glass substrate (1.5), illuminated from the air
# at normal incidence between 0.75 and 2.0 µm (the paper stops at 1.80 µm, in the tail of
# a resonance; the indices are taken constant). The thin layer guides light: at some
# wavelengths a diffraction order of the grating excites a guided mode, which leaks back
# into the order 0, and the reflectance shows sharp asymmetric (Fano) peaks. It is a
# demanding test of the vectorial split step: a strong contrast (ε from 1 to 14.4),
# vertical walls, and the TM polarization, where the field is normal to the walls.
#
# **Reference.** FMMAX, rigorous coupled-wave analysis, exact along z for a layer
# invariant in z, with Li's factorization rules for the field normal to the walls.
#
# **Models.** The converged fixed points of FPSS (GMRES), with the symmetric (Strang)
# splitting:
#
# | model | what it computes |
# | --- | --- |
# | sFPSS-S | scalar split step: TE only, where it is exact for this grating |
# | vFPSS-S | vectorial split step: TE and TM |
#
# The grating is invariant along y (one row of pixels). In TE, E is along the lines, has
# no z component, and the scalar wave equation is exact: sFPSS-S then solves the same
# discrete problem as vFPSS-S, in about half the time. In TM, E crosses the walls and only
# the vectorial model applies. The sections on the convergence use the vectorial model in
# both polarizations, to compare them.
#
# **Content.**
# 1. The spectrum in TE and TM against FMMAX, and a zoom on a resonance.
# 2. The near field at and off resonance.
# 3. The convergence in the pixel size.
# 4. The convergence of the solver: the stiffness condition on the slice thickness (TM),
#    the choice of the reference index (the gauge), and a case where a solver declares
#    convergence on a wrong result.
# 5. Walls that cut pixels: staircase, isotropic and anisotropic (Kottke) smoothing.
#
# The problems are one-dimensional and small: they run on the CPU (also with --gpu), one
# wavelength per Julia thread (start Julia with several threads). The notebook takes a
# minute or two, most of it in FMMAX and in the compilation; the results are kept in
# `data/` with their settings. The paper uses the same structure with finer
# wavelength scans (1 nm) and more grids; the numbers expected below come from its runs,
# restricted to the wavelengths used here.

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
# From 0.75 to 2.0 µm: FMMAX with the orders -40..40 every 4 nm (its error, against 161
# orders, is about 3×10⁻⁵ in TE and 6×10⁻⁵ in TM), and FPSS every 8 nm with 80 pixels per
# period (Δx = 11 nm) and 120 slices (Δz = 0.8 nm), reference index 1.9494 + 0.05i, close
# to √(n1·n2), GMRES to a relative residual of 10⁻⁹.

const LAM_MAX = GRATING["scan"]["lam_max_spectrum"]
const LAMS_REF = scan_lambdas(4; lam_max = LAM_MAX)   # 314 wavelengths
const LAMS = scan_lambdas(8; lam_max = LAM_MAX)       # 157 wavelengths
const G = grid(; Nx = 80)             # nz = 120
ref = fmmax(LAMS_REF, 40; name = "spectrum");

#-

const MODELS = ((:vectorial, :TE), (:vectorial, :TM), (:scalar, :TE))
spectrum = cached("spectrum", (LAMS, G)) do
    solve_all([(λ, model, pol, G) for λ in LAMS for (model, pol) in MODELS])
end
spectrum_figure(ref, spectrum)

# Expected (runs of the paper, which stop at 1.80 µm): RMS differences of R up to 1.80 µm
# of 5.9×10⁻⁴ in TE and 2.6×10⁻⁴ in TM (first column of the table), the largest (4×10⁻³
# and 1.4×10⁻³) on the steep flanks of the resonances, where a small shift of a peak makes
# a large difference of R. The energy balance R + T = 1 holds
# to 10⁻⁴ (the imaginary part of the reference index costs a little energy, an error of
# the splitting that decreases as Δz²). GMRES takes 9 iterations in TE (17 at most), 29
# in TM (38 at most). In TE, sFPSS-S and vFPSS-S agree to the tolerance of the solver
# (about 10⁻⁹), with the same iterations, and sFPSS-S takes about half the time.

spectrum_table(ref, spectrum)

# ### Zoom on a resonance
#
# The TE resonance near 1.76 µm, with 1 nm steps, for 40, 80 and 160 pixels per period,
# with sFPSS-S.
# Its width is a few nanometers: the error of R on its flanks measures how far the peak
# is from that of FMMAX, which decreases as the grid is refined (about 0.01 nm with 160
# pixels in the paper).

const LAMS_ZOOM = filter(λ -> 1.7305 <= λ <= 1.7805, scan_lambdas(1))
ref_zoom = fmmax(LAMS_ZOOM, 40; name = "zoom")
zoom = cached("zoom", (LAMS_ZOOM, :scalar, 40, 80, 160)) do
    [Nx => solve_all([(λ, :scalar, :TE, grid(; Nx)) for λ in LAMS_ZOOM])
     for Nx in (40, 80, 160)]
end
zoom_figure(ref_zoom, zoom, :TE)

#-

peaks = peak_table(ref_zoom, zoom, :TE)
λ_res = peaks[80];          # the resonance of the grid of the near field

# ## The near field
#
# Above and below the grating, each diffraction order m propagates or decays with
# kz = √(k²n² − (2πm/Λ)²): the orders of FPSS give the field there exactly, the evanescent
# ones included (the field inside the layer is not shown). |E| over the incident
# amplitude, two periods:
#
# - TE at 1.30 µm, off resonance: the incident and reflected waves form a standing wave
#   along z above the grating, and the transmitted wave is nearly uniform below it;
# - TE at the resonance found above: all the orders but 0 are evanescent on both sides
#   (λ > Λ·n3 = 1.35 µm), and the orders ±1 build a standing wave of period Λ/2 along x,
#   localized on the layer: the guided mode;
# - TE at the resonance near 1.09 µm: the orders ±1 now propagate in the substrate, at
#   about 54° (λ < Λ·n3), and carry light away from the grating below it;
# - TM at the resonance near 0.80 µm: the orders ±1 propagate on both sides (λ < Λ·n1,
#   at about 62° in the air).

near = cached("near_field", (λ_res, G)) do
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
# 20, 40, 80 and 160 pixels per period, with nz = 3Nx/2 slices (the stiffness condition
# below stays near 0.33), over 66 wavelengths every 16 nm, against FMMAX with the orders
# -80..80 (error about 4×10⁻⁶ in TE, 1×10⁻⁵ in TM). With the symmetric splitting, the
# error in Δz is already negligible at these slice thicknesses: the error comes from Δx.

const LAMS_CONV = scan_lambdas(16)    # 66 wavelengths
const NXS = [20, 40, 80, 160]
ref80 = fmmax(LAMS_CONV, 80; name = "convergence");

#-

conv = cached("convergence", (LAMS_CONV, NXS)) do
    solve_all(vec([(λ, :vectorial, pol, grid(; Nx)) for λ in LAMS_CONV, pol in (:TE, :TM),
                   Nx in NXS]))
end
conv_table = convergence_table(ref80, conv, NXS);

# Expected: TE 6.8×10⁻³, 2.3×10⁻³, 6.4×10⁻⁴, 1.7×10⁻⁴ and TM 3.3×10⁻³, 7.5×10⁻⁴,
# 2.3×10⁻⁴, 7.5×10⁻⁵, an order of about 1.7 in Δx (the paper gives the same values over
# 132 wavelengths). The walls fall on pixel edges here (the groove is 0.135 µm, 15 % of
# the period); the last section moves them.

convergence_figure(conv_table)

# ## Convergence of the solver
#
# ### Stiffness: the slice thickness in TM
#
# **The question.** For a given pixel size, how thin must the slices be for the solver to
# converge? For each grid, Nx pixels per period and nz slices over the 0.1 µm of the
# layer, we count the GMRES iterations, up to 300, at one wavelength, 1.3025 µm, off
# resonance (the counts hardly depend on λ).
#
# **What to expect.** A split step alternates a propagation in the reference medium and a
# kick by ε − εg. In TM, the transverse orders of large kx are nearly static, and the kick
# acts on them with a strength that does not decrease with kx; over one slice it is about
#
#     s = κmax·Δz·max|ε − εg|/√(ε·εg),
#
# κmax = π/Δx the largest transverse wavevector of the grid, Δz = h/nz, εg = Re(n0)² the
# permittivity of the reference, the maximum over the materials. It is the left-hand side
# of the stiffness condition of the paper. When s exceeds about one, the round trip
# amplifies these orders and the solver fails, as an explicit integrator beyond its
# stability limit: a condition of the Courant type on Δz/Δx, not on the accuracy. Here
# s = 0.50·Nx/nz: the grids with the same ratio Nx/nz have the same s. TE is not concerned
# (the kick of an s-polarized order decreases as 1/kx), nor the scalar model.
#
# **The figure.** Left: the TM iterations of each grid, with its value of s. Right: the
# same iterations against s, one line per Nx; the grids of different Nx fall on one curve,
# as the condition predicts.

const LAM_S = 1.3025
const NZS = [15, 30, 60, 120, 240]
stiff = cached("stiffness", (LAM_S, NXS, NZS)) do
    solve_all(vec([(LAM_S, :vectorial, pol, grid(; Nx, nz)) for pol in (:TE, :TM),
                   Nx in NXS, nz in NZS]))
end
stiffness_figure(stiff; itmax = 300)

# Expected: in TM, 22 to 48 iterations up to s = 0.67, whatever Nx, and no convergence in
# 300 iterations from s = 1.34 on. Along a row of the map (fixed Nx), more slices lower s
# and the iterations; along a column (fixed nz), more pixels raise them: the slices must
# follow the pixels. One case is worse than a failure: 160 pixels and 15 slices
# (s = 5.4), where GMRES stops after 2 iterations and declares convergence on a result
# with R + T − 1 of about 2.4 (in red): the round trip amplifies so much that the residual
# that GMRES computes no longer means anything. In TE, 8 or 9 iterations on every grid:

iteration_table(stiff, :TE; itmax = 300)

# ### The gauge: the reference index
#
# **What the gauge is.** In every slice, the split step splits the field into forward
# and backward plane waves of a homogeneous reference medium of index n0, the gauge. The
# exact solution does not depend on it, but the convergence does.
#
# **Why √(n1·n2).** Consider an error component that varies slowly along z, the slowest
# to die out. On it, the passes act quasi-statically, and each material of the layer
# looks, to the plane waves of the reference, like an interface with the reference: a
# round trip returns the component multiplied by about ρ², where
#
#     ρ = (ε − εg)/(ε + εg)
#
# is the reflection coefficient, at an interface between the material ε and the reference
# εg, of a p-polarized wave of large kx (the quasi-static limit of the Fresnel coefficient).
# The closer ρ² comes to one, the slower the convergence. A reference close to one
# material is far from the other (right panel): the larger of the two ρ² is smallest where
# they are equal, ε1/εg = εg/ε2, that is εg = √(ε1·ε2), n0 = √(n1·n2) = 1.95. The
# reference then sits halfway between the extreme materials on a logarithmic scale, as
# the index √(n1·n2) of an antireflection layer splits a mismatch into two equal ones.
# Only the extreme indices count. In TE, ρ tends to zero for large kx (the admittances of
# s-polarized waves become equal in every medium), and the gauge matters little.
#
# This is the effect that dominates on this thin layer. In thick layers (the pillars of
# the next notebook), the orders whose nature differs between the reference and a
# material, propagating in one and evanescent in the other, add another constraint; the
# grazing case below is one of them.
#
# **The runs.** The same wavelength, 40 pixels and 80 slices (s below 0.62 for every
# gauge, so that the stiffness stays out of the way), Re(n0) from 1 (the air) to 3.8 (the
# lines), Im(n0) = 0.05.

const RE_N0 = [1.0, 1.2, 1.4, 1.6, 1.8, 1.95, 2.2, 2.6, 3.0, 3.4, 3.8]
gauge = cached("gauge", (LAM_S, RE_N0)) do
    gauge_grid(re) = grid(; Nx = 40, nz = 80, n0 = complex(re, 0.05))
    solve_all(vec([(LAM_S, :vectorial, pol, gauge_grid(re)) for pol in (:TE, :TM),
                   re in RE_N0]))
end
gauge_figure(gauge; itmax = 300)

# Expected: TE 7 to 11 iterations whatever the gauge. TM 26 iterations at 1.95, 30 at 1.8
# and 2.2, 53 at 1.4, 41 at 2.6, about 100 at 1.2 and 3.4, no convergence at 1.0 and 3.8
# (the air or the lines as reference, ρ² = 0.76): the iterations rise with the larger ρ²,
# in the same order. Not in proportion, however: in the grating, the slowest eigenvalue of
# the round trip comes closer to one than ρ² (0.996 against 0.76 with n0 = 1), probably
# because of the singular fields at the walls, not analyzed further.

# ### A grazing order in a real reference
#
# Why an imaginary part in the reference index? At λ = 0.878 µm, just above
# Λ·Re(n0)/2 = 0.8775 µm, the orders ±2 have just become evanescent in the reference
# (n0 = 1.95), with a small decay rate κ, while they propagate in the lines (n = 3.8). In
# the basis of the reference, the shears then act on them as a gain, and each pass
# amplifies them by about e^(g·h), g ≈ k0²·Δε/(2κ), unbounded as κ → 0. The round trip has
# an eigenvalue of modulus far beyond 10¹⁶: in double precision no digit of it survives,
# and the solver converges on noise. Im(n0) bounds κ from below. TE, 40 pixels, 80
# slices, n0 = 1.95 then 1.95 + 0.05i; the true residual comes from one more round trip
# from the solution.

pitfall = cached("grazing", (0.878, 1.95)) do
    [solve_grating(0.878, :vectorial, :TE, grid(; Nx = 40, nz = 80, n0); check = true)
     for n0 in (1.95 + 0im, 1.95 + 0.05im)]
end
for r in pitfall
    @printf("n0 = %-12s GMRES: %3d iterations, solved = %-5s R = %9.3g, ",
            string(r.g.n0), r.niter, r.solved, r.R)
    @printf("|R+T-1| = %8.1e, true residual %8.1e\n", abs(r.R + r.T - 1), r.residual)
end

# Expected: with the real reference, GMRES declares convergence after 2 iterations with
# R of the order of 10³⁰ and a true residual of the order of 10¹⁸; with 1.95 + 0.05i, 15
# iterations, R = 0.344, R + T = 1 to 5×10⁻⁶ and a true residual of 5×10⁻⁸. The lesson,
# with the stiff case above: check a solution, by its true residual or, in a lossless
# structure, by R + T, which costs nothing.

# ## Walls that cut pixels
#
# Above, the walls fall on pixel edges. Moved by 0.3 pixel, with 24, 44 and 84 pixels per
# period (a groove of 3.6, 6.6 and 12.6 pixels), they cut pixels, which take
# - the material at their center (staircase): the walls jump by whole pixels;
# - the mean ⟨ε⟩ of the pixel (isotropic smoothing);
# - Kottke's tensor: ⟨ε⟩ along the walls (Ey, Ez), ⟨1/ε⟩⁻¹ across them (Ex), so that the
#   tangential E and the normal D, the continuous quantities, are averaged correctly.
#
# TM only, where the field is normal to the walls (in TE, along the walls, ⟨ε⟩ and
# Kottke's tensor coincide). The left panel shows the permittivity of the pixels over a
# period with 24 pixels: εxx for Kottke's tensor; its εyy and εzz are ⟨ε⟩.

const NX_CUT = [24, 44, 84]
cut = cached("smoothing", (LAMS_CONV, NX_CUT)) do
    solve_all(vec([(λ, :vectorial, :TM, grid(; Nx, shift = 0.3, smoothing = s))
                   for λ in LAMS_CONV, Nx in NX_CUT, s in (:none, :iso, :aniso)]))
end
smooth_table = smoothing_table(ref80, cut, conv);

# Expected: staircase 1.1×10⁻², 6.1×10⁻³, 3.4×10⁻³ (first order, 3 to 15 times worse than
# walls on pixel edges); ⟨ε⟩ 3.0×10⁻², 1.6×10⁻², 8.6×10⁻³, worse than the staircase:
# averaging ε across a wall is wrong for the normal field; Kottke 1.5×10⁻³, 4.4×10⁻⁴,
# 1.7×10⁻⁴, the order of about 1.7 of aligned walls (3.3×10⁻³, 7.5×10⁻⁴, 2.3×10⁻⁴ with
# 20, 40, 80 pixels).

smoothing_figure(smooth_table, grid(; Nx = 24, shift = 0.3))

# ## Summary
#
# - The converged vectorial split step reproduces FMMAX on a high-contrast resonant
#   grating, its error decreasing as Δx^1.7 in both polarizations.
# - In TE, the scalar model is exact for this structure (the same discrete problem).
# - The slice thickness is set by the stiffness condition in TM, κmax·Δz·contrast below
#   about one: Δz must follow Δx. Beyond it, the solver fails, or declares convergence on
#   a wrong result.
# - The reference index √(n1·n2) minimizes the TM iterations; a small imaginary part
#   protects against orders at grazing incidence in the reference.
# - Walls that cut pixels need Kottke's tensor in TM; the isotropic mean is worse than the
#   staircase.
# - A solution is checked at no cost by R + T in a lossless structure, or by the true
#   residual from one more round trip.
