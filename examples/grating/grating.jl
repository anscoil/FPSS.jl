# Resonant grating of the paper (notebook 03): the systems of FPSS, their solution over
# lists of cases, and the near field from the diffraction orders. No figures here (see
# notebook.jl).
#
# The grating is invariant along y and illuminated at normal incidence: one row of pixels
# (Ny = 1), Fourier orders (m, 0) only. TE (E along the lines, y) is then exactly the
# scalar problem, and the scalar and vectorial models solve the same discrete equations.
# Both use the symmetric (Strang) splitting, second order in the slice thickness.

using FFTW: fftfreq
using LinearAlgebra
using Printf
using TOML
include(joinpath(@__DIR__, "..", "shapes.jl"))

const GRATING = TOML.parsefile(joinpath(@__DIR__, "grating.toml"))
const ST = GRATING["structure"]

"""
The wavelengths of the paper (1 nm steps from lam_min), every `stride`-th one, up to
lam_max (by default that of the paper; the spectra go to lam_max_spectrum).
"""
function scan_lambdas(stride = 1; lam_max = GRATING["scan"]["lam_max"])
    lam_min = GRATING["scan"]["lam_min"]
    n = round(Int, (lam_max - lam_min) / 1e-3) + 1
    collect(range(lam_min, lam_max; length = n))[1:stride:end]
end

"""The window of the paper: its statistics are computed there."""
in_paper_window(λ) = λ <= GRATING["scan"]["lam_max"] + 1e-9

"""
    grid(; Nx = 80, nz = 3Nx ÷ 2, n0 = 1.9494 + 0.05im, shift = 0, smoothing = :none,
         rtol = 1e-9, itmax = 300)

Numerics of a run: pixels per period Nx, slices nz, reference index n0 (the gauge, close
to √(n1·n2) by default), shift of the grating in pixels (its walls cut pixels unless the
groove starts and ends on pixel edges), treatment of the cut pixels (:none, the material
at the pixel center; :iso, ⟨ε⟩; :aniso, the smoothed tensor), tolerance and largest number
of iterations of GMRES. nz = 3Nx/2 keeps the stiffness condition of the paper near 0.33.
"""
function grid(; Nx = 80, nz = 3Nx ÷ 2, n0 = 1.9494 + 0.05im, shift = 0.0,
              smoothing = :none, rtol = 1e-9, itmax = 300)
    (; Nx, nz, n0 = ComplexF64(n0), shift = Float64(shift), smoothing, rtol, itmax)
end

# ## Structure

"""Width of the groove (µm) and pixel size of a grid."""
groove_width() = (1 - ST["fill"]) * ST["period"]
pixel(g) = ST["period"] / g.Nx

"""
    grating_permittivity(g; scalar = false)

Permittivity of the Nx pixels of one period, the groove starting at g.shift pixels:
- smoothing = :none: the material at the pixel center (staircase), as numbers;
- :iso: ⟨ε⟩ of the pixel;
- :aniso: the smoothed tensor, ⟨1/ε⟩⁻¹ across the walls (along x), ⟨ε⟩ along them
  (ZDecEpsilon).
The smoothed maps come from paint! with the grooves of shapes.jl. The scalar model takes
⟨ε⟩ in both smoothed cases (the field is along the walls in TE).
"""
function grating_permittivity(g; scalar::Bool = false)
    e1, e2 = ST["n1"]^2, ST["n2"]^2
    Λ, dx = ST["period"], pixel(g)
    xs = range(dx / 2; step = dx, length = g.Nx)       # pixel centers
    if g.smoothing === :none
        return [mod(x - g.shift * dx, Λ) < groove_width() ? e1 : e2 for x in xs]
    end
    sm = SmoothingMap(e2, (g.Nx, 1))
    paint!(sm, grooves(g.shift * dx, groove_width(), Λ), e1,
           (xs, range(0.0; step = dx, length = 1)); method = PlanarFill())
    aniso = g.smoothing === :aniso && !scalar
    smoothed_permittivity(sm; anisotropic = aniso)[:, 1]
end

"""Indices of the staircase (smoothing = :none), as the scripts of the paper give them."""
function grating_index(g)
    dx = pixel(g)
    [mod((j - 0.5) * dx - g.shift * dx, ST["period"]) < groove_width() ? ST["n1"] : ST["n2"]
     for j in 1:(g.Nx)]
end

# ## Systems

"""
    grating_system(λ, model, pol, g)

The system of the grating at the wavelength λ: model :scalar (TE only) or :vectorial,
polarization :TE or :TM, numerics g (see grid). Unit incident power from the superstrate;
the sources sit on the faces of the grating.
"""
function grating_system(λ, model, pol, g)
    dx = pixel(g)
    ds = (dx, dx)
    n1, n3 = ST["n1"], ST["n3"]
    E0 = ones(ComplexF64, g.Nx, 1)
    if model === :scalar
        pol === :TE || throw(ArgumentError("the scalar model is TE only"))
        n = g.smoothing === :none ? grating_index(g) :
            sqrt.(grating_permittivity(g; scalar = true))
        u0 = ScalarWaveField(E0, ds, λ, n1)
        normalize_power!(u0, n1)
        bpm = ScalarWaveBPM(u0, ST["h"], repeat(reshape(n, :, 1, 1), 1, 1, g.nz), g.n0;
                            strang = true)
        BidirectionalSystem(ScalarWaveSource(u0, n1), ScalarWaveSource(zero(u0), n3), bpm)
    else
        ε = g.smoothing === :none ? grating_index(g) .^ 2 : grating_permittivity(g)
        m1 = VectorialMediumModes(E0, ds, λ, n1^2)
        m3 = VectorialMediumModes(E0, ds, λ, n3^2)
        u0 = VectorialField(E0, pol === :TE ? (0, 1) : (1, 0), ds, λ, m1)
        normalize_power!(u0, n1^2)
        bpm = VectorialBPM(u0, ST["h"], repeat(reshape(ε, :, 1, 1), 1, 1, g.nz), g.n0^2;
                           strang = true)
        BidirectionalSystem(VectorialSource(u0, m1), VectorialSource(zero(u0), m3), bpm)
    end
end

# FFTW planning is not thread safe: the systems are built one at a time, solved in parallel
const BUILD = ReentrantLock()

"""Main component of a field: E (scalar), Ey (TE) or Ex (TM), in Fourier space."""
main_component(u::ScalarWaveField, pol) = u.E
main_component(u::VectorialField, pol) = pol === :TE ? u.Ey : u.Ex

"""Transverse components (Ex, Ey) of a field in Fourier space (scalar: along y)."""
transverse(u::ScalarWaveField) = (zero(u.E[:, 1]), u.E[:, 1])
transverse(u::VectorialField) = (u.Ex[:, 1], u.Ey[:, 1])

"""
    solve_grating(λ, model, pol, g; fields = false, check = false)

Solve one case with GMRES: reflectance R, transmittance T, iterations, convergence flag
of GMRES and time. With `fields`, the diffraction orders of the reflected and transmitted
fields over the incident amplitude (for near_field). With `check`, the true residual of
the fixed point, ‖x' - x‖/‖x‖ with x' = G·x + b from one more round trip: a solver may
declare convergence on a wrong result (see the notebook).
"""
function solve_grating(λ, model, pol, g; fields::Bool = false, check::Bool = false)
    system, solver = lock(BUILD) do
        s = grating_system(λ, model, pol, g)
        s, GmresSolver(s; memory = 50)
    end
    t = @elapsed uf = propagate(system, solver; itmax = g.itmax, rtol = g.rtol)
    m_in, m_out = system.s_in.medium, system.s_out.medium
    R = only(collect(power(uf.reflected, m_in)[2]))
    T = only(collect(power(uf.transmitted, m_out)[1]))
    st = solver.workspace.stats
    out = (; λ, model, pol, g, R, T, niter = st.niter, solved = st.solved, time = t)
    if fields
        _, r = split_field(uf.reflected, m_in)
        tr, _ = split_field(uf.transmitted, m_out)
        a_in = main_component(system.s_in.u0, pol)[1, 1]     # incident order 0
        out = (; out..., r = transverse(r) ./ a_in, t = transverse(tr) ./ a_in)
    end
    if check
        x = copy(system.fp_state)
        fp_solve!(system, nothing)                            # x' = G·x + b
        out = (; out..., residual = norm(system.fp_state .- x) / max(norm(x), floatmin()))
    end
    out
end

"""
    solve_all(cases; kw...)

Solve the cases (λ, model, pol, g), in parallel over the Julia threads (heaviest first),
and return the results in the order of the cases.
"""
function solve_all(cases; kw...)
    out = Vector{Any}(undef, length(cases))
    cost((λ, model, pol, g)) = g.Nx * g.nz * (pol === :TM ? 2 : 1)
    Threads.@threads :dynamic for i in sortperm(cases; by = cost, rev = true)
        out[i] = solve_grating(cases[i]...; kw...)
    end
    out
end

# ## Near field
#
# Above and below the grating the media are homogeneous: each diffraction order m, of
# transverse wavevector kx = 2πm/Λ, propagates (or decays) with kz = √(k²n² - kx²), and
# Ez follows from the divergence, kx·Ex + s·kz·Ez = 0 (s = 1 toward +z, -1 toward -z).
# The orders of FPSS give the field there exactly, evanescent ones included. The pixel
# j (from 0) of FPSS is centered on x = (j + 1/2)·Δx. The orders c_m (FFT of the pixels)
# are divided by the incident order 0, so that Σ c_m exp(i·kx·x) is the field over the
# incident amplitude.

"""
    near_field(sol, g; x, z_above, z_below)

|E| over the incident amplitude on the points x (µm) and the planes z_above (< 0, in the
superstrate, incident plus reflected) and z_below (> h, in the substrate), from a
solution of solve_grating(...; fields = true). z = 0 is the top face of the grating.
"""
function near_field(sol, g; x, z_above, z_below)
    Λ, dx, h = ST["period"], pixel(g), ST["h"]
    k0 = 2π / sol.λ
    kx = 2π .* fftfreq(g.Nx, g.Nx) ./ Λ
    basis = exp.(im .* (x .- dx / 2) .* transpose(kx))    # (points, orders)
    function layer(c, n, z, s, z0)
        kz = sqrt.(complex.((k0 * n)^2 .- kx .^ 2))
        prop = exp.(im .* s .* kz .* transpose(z .- z0))          # (orders, planes)
        Ex, Ey = (basis * (a .* prop) for a in c)
        Ez = basis * ((-s .* kx .* c[1] ./ kz) .* prop)
        Ex, Ey, Ez
    end
    modulus(E) = sqrt.(abs2.(E[1]) .+ abs2.(E[2]) .+ abs2.(E[3]))
    Ex, Ey, Ez = layer(sol.r, ST["n1"], z_above, -1, 0.0)
    incident = transpose(exp.(im .* k0 .* ST["n1"] .* z_above))   # amplitude 1
    if sol.pol === :TE
        Ey = Ey .+ incident
    else
        Ex = Ex .+ incident
    end
    above = modulus((Ex, Ey, Ez))
    below = modulus(layer(sol.t, ST["n3"], z_below, 1, h))
    (; x, z_above, z_below, above, below)
end

# ## Convergence of the solver

"""
Left-hand side of the stiffness condition of the paper, κmax·Δz·max |ε - εg|/√(ε·εg),
κmax = π/Δx, εg = Re(n0)², over the materials of the grating.
"""
function stiffness(g)
    εg = real(g.n0)^2
    contrast = maximum(e -> abs(e - εg) / sqrt(e * εg), (ST["n1"]^2, ST["n2"]^2))
    π / pixel(g) * ST["h"] / g.nz * contrast
end

"""
Largest factor ρ² = tanh²(ln(ε/εg)) by which a round trip multiplies the slow components
of the error in a material, the law of the TM iterations in the gauge (paper, appendix on
the conditioning of the round trip).
"""
slow_component_factor(g) =
    maximum(e -> tanh(log(e / real(g.n0)^2))^2, (ST["n1"]^2, ST["n2"]^2))

"""Root mean square of a vector."""
rms(a) = sqrt(sum(abs2, a) / length(a))
