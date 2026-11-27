# Tomography samples of the paper: the phantoms of phantoms.toml, voxelized on
# the periodic window of the comparison and solved by the models of the hierarchy, their
# fields on the planes z_in and z_out compared with MSTM (references/tomo_mstm.py).
#
# Models, the truncations numbered by their round trips from zero (the last one computes
# the outputs, T from the state of the series and R from its next term), which is
# propagate(...; itmax = n - 1):
#   :S    vFPSS-S   vectorial, converged fixed point (Krylov solver)
#   :SN   vFPSS-S   vectorial, Neumann iterations until neumann_rtol (real gauge)
#   :S2   vFPSS-S2  vectorial, two round trips (T: double reflections; R: up to triple
#                   ones), real gauge
#   :S1   vFPSS-S1  vectorial, one round trip (T: multislice with exact propagator; R:
#                   single reflections, the one-return approximation), real gauge
#   :sS   sFPSS-S   scalar, converged fixed point (Krylov solver)
#   :sSN  sFPSS-S   scalar, Neumann iterations until neumann_rtol (real gauge)
#   :T1   sFPSS-T1  scalar, transfer form, one round trip: its forward pass is the forward
#                   SSNP (T); its R, the same scheme run back from the output, is not an
#                   output of the SSNP, whose closure sets R = 0 (only used here in front
#                   of a mirror, where the backward pass is the second traversal)
#   :BPM  AS-BPM    beam propagation, angular spectrum, phase screens exp(i·k0·Δn·dz)
#   :BPMt AS-BPM    with the obliquity weight of the screens, exp(i·k0·Δn·dz/cos θ)
# In front of a mirror, the BPM is the double pass (rMSBP).
#
# Incidence: tilt = m, the order m of the window in the plane xz, sin θ = m/q with
# q = W·n/λ0 (the incident wave must be an order of the periodic window); pol x is then
# p, (cos θ, 0, -sin θ), and pol y is s. Fields are arrays (pol, component, x, y),
# component = x, y, z, divided by the phase of the incident wave on their plane:
#   T: field on z_out, R: reflected field (total minus incident) on z_in; in front of a
#   mirror, minus the reflection of the mirror alone.
# The scalar models give one field, put in the component of the incident polarization.

using FPSS
using FFTW: fft, ifft, fftfreq
using LinearAlgebra
using Printf
using TOML

include(joinpath(@__DIR__, "..", "shapes.jl"))

const TOMOGRAPHY = @__DIR__

const MODEL_LABELS = Dict(:S => "vFPSS-S", :SN => "vFPSS-S", :S2 => "vFPSS-S2",
                          :S1 => "vFPSS-S1", :sS => "sFPSS-S", :sSN => "sFPSS-S",
                          :T1 => "SSNP", :BPM => "BPM", :BPMt => "BPM 1/cos θ")
const MODEL_DESCRIPTIONS = Dict(
    :BPM => "beam propagation: scalar, forward only",
    :BPMt => "beam propagation, phase screens divided by cos θ",
    :T1 => "split-step non-paraxial: scalar, T of a forward pass (time: a round trip)",
    :S1 => "vectorial split-step, one round trip",
    :S2 => "vectorial split-step, two round trips",
    :SN => "vectorial split-step, converged (multiple reflections)",
    :S => "vectorial split-step, converged (multiple reflections)",
    :sS => "scalar split-step, converged (multiple reflections)",
    :sSN => "scalar split-step, converged (multiple reflections)")
const SCALAR_MODELS = (:sS, :sSN, :T1, :BPM, :BPMt)

# ---------------------------------------------------------------------------------------
# Phantoms
# ---------------------------------------------------------------------------------------

struct PhantomSphere
    name::String
    c::NTuple{3, Float64}    # center (µm)
    r::Float64               # radius (µm)
    n::Float64
end

function load_phantom(name)
    d = TOML.parsefile(joinpath(TOMOGRAPHY, "phantoms.toml"))
    opt, p = d["optics"], d[name]
    spheres = [PhantomSphere(String(s[1]), (Float64(s[2]), Float64(s[3]), Float64(s[4])),
                      Float64(s[5]), Float64(s[6])) for s in p["spheres"]]
    R = maximum(norm(s.c) + s.r for s in spheres)
    margin = Float64(get(get(d, "comparison", Dict()), "margin", 1.0))
    (; name, description = get(p, "description", name),
     lambda0 = Float64(opt["lambda0"]), n_medium = Float64(opt["n_medium"]), spheres,
     radius = R, margin, windows = [(Float64(w[1]), Int(w[2])) for w in p["windows"]],
     z_in = -(R + margin), z_out = R + margin)
end

"""
The phantom in front of a perfect mirror at z_m = (top of the phantom) + gap (µm): the
layer runs from z_in to the mirror (z_out = z_m). Same geometry as the reference (image
theorem).
"""
function mirror_phantom(ph, gap)
    z_m = maximum(s.c[3] + s.r for s in ph.spheres) + gap
    merge(ph, (; z_out = z_m, mirror_gap = Float64(gap)))
end

is_mirror(ph) = haskey(ph, :mirror_gap)

"""Pixel centers of the window: x_i = (i - 1 - N/2)·W/N (same grid as the reference)."""
window_axis(W, N) = ((0:(N - 1)) .- N ÷ 2) .* (W / N)

k_medium(ph) = 2π * ph.n_medium / ph.lambda0

"""sin θ of the incidence along the order m of the window (W µm)."""
sin_tilt(ph, W, m) = m / (W * ph.n_medium / ph.lambda0)

"""Order m of the window closest to the angle tilt_deg (degrees) in the medium."""
tilt_order(ph, W, tilt_deg) = round(Int, W * ph.n_medium / ph.lambda0 * sind(tilt_deg))

"""Polarizations (pol, component) of the incident wave: p = (cos θ, 0, -sin θ), s = y."""
polarization_vectors(st) = [sqrt(1 - st^2) 0.0 -st; 0.0 1.0 0.0]

"""Incident phase ramp exp(i·kx·x) on the window, kx = 2π·m/W, along x."""
incident_ramp(W, N, m) = cis.(2π * m / W .* collect(window_axis(W, N)))

"""Phase of the incident wave on z_out relative to z_in: ramp·exp(i·kz·L)."""
function phase_out(ph, W, N, m)
    incident_ramp(W, N, m) .*
    cis(k_medium(ph) * sqrt(1 - sin_tilt(ph, W, m)^2) * (ph.z_out - ph.z_in))
end

"""Fourier grids kx, ky (rad/µm) of the window, in the order of the FFT."""
function kgrid(W, N)
    k = 2π .* fftfreq(N, N / W)
    k, collect(k')
end

"""
Permittivity on the voxels of the window between z_in and z_out, nz slices: the spheres
painted from the largest to the smallest, each replacing its host on the fraction of the
voxel that it covers, from 3 × 3 × 3 sub-samples (FPSS smoothing). ⟨ε⟩, or with
smoothing = :aniso also the tensors (; iso, aniso).
"""
function voxel_eps(ph, W, N, nz; supersample::Integer = 3, smoothing::Symbol = :iso)
    dx, dz = W / N, (ph.z_out - ph.z_in) / nz
    axes = (window_axis(W, N), window_axis(W, N), ph.z_in .+ ((1:nz) .- 0.5) .* dz)
    sm = SmoothingMap(ph.n_medium^2, (N, N, nz))
    method = Supersample(supersample; exact_distance = true)
    for s in sort(ph.spheres; by = s -> -s.r)
        # Voxels that the sphere can touch
        lo(c) = clamp(floor(Int, (c - s.r) / dx + N / 2), 1, N)
        hi(c) = clamp(ceil(Int, (c + s.r) / dx + N / 2 + 2), 1, N)
        span(c) = lo(c):hi(c)
        zlo, zhi = s.c[3] - s.r - ph.z_in, s.c[3] + s.r - ph.z_in
        kr = clamp(floor(Int, zlo / dz), 1, nz):clamp(ceil(Int, zhi / dz + 1), 1, nz)
        paint!(sm, sphere(s.c, s.r), s.n^2, axes; method,
               region = CartesianIndices((span(s.c[1]), span(s.c[2]), kr)))
    end
    iso = smoothed_permittivity(sm; anisotropic = false)
    smoothing === :aniso ? (; iso, aniso = smoothed_permittivity(sm)) : iso
end

n_slices(ph, num) = max(2, round(Int, (ph.z_out - ph.z_in) / num.dz))

# ---------------------------------------------------------------------------------------
# Numerical parameters
# ---------------------------------------------------------------------------------------

const SOLVERS = Dict(
    "gmresdr40_f16" => s -> GmresDRSolver(s; memory = 40, deflation = 20,
                                          storage = Complex{Float16}),
    "bicgstab" => s -> BicgstabSolver(s),
)

"""
Numerical parameters of a run (keywords override the defaults):
- T: precision of the fields; device: `identity` (CPU) or `cu` (GPU);
- dz: slice (µm); step: stored planes, one in `step`; strang: Strang splitting;
- n0_re, gauge_im: gauge n0 = n0_re + i·gauge_im (n0_re = n_medium by default);
- kcut: filter of the orders |k⊥| ≤ kcut·k in the modal steps (0: none);
- absorber: width (µm) of the absorbing band at each edge (0: periodic window), with
  absorber_nepers at 45°;
- solver: name in SOLVERS, rtol, itmax of the Krylov solver;
- neumann_rtol, neumann_itmax: Neumann iterations (SN, sSN);
- tilt: incidence along the order `tilt` of the window; na: pupil of the errors;
- graph: products of the Krylov solver replayed from a CUDA graph (on the GPU).
"""
function numerics(; kw...)
    defaults = (; T = Float32, device = identity, dz = 0.02, step = 1, strang = true,
                supersample = 3, n0_re = nothing, gauge_im = 0.0, kcut = 0.0,
                absorber = 0.0, absorber_nepers = 8.0, solver = "gmresdr40_f16",
                rtol = 1e-4, itmax = 500, neumann_rtol = 1e-3, neumann_itmax = 50,
                tilt = 0, na = 1.2, graph = false)
    merge(defaults, kw)
end

"""Index of the reference medium: n0_re + i·gauge_im, n0_re = n_medium by default."""
function gauge(ph, num)
    re = something(num.n0_re, ph.n_medium)
    iszero(num.gauge_im) ? re : complex(re, num.gauge_im)
end

"""
Parameters with the real gauge n0 = n_medium. The truncated models (S1, S2, T1) are
approximations of the physics only in that gauge: in a complex one, the terms that a
truncation drops include part of the propagation in the water itself.
"""
real_gauge(num) = merge(num, (; n0_re = nothing, gauge_im = 0.0))

"""Filter of the orders |k⊥| ≤ kcut·k, as the kmax keyword of the BPM components."""
kmax_kw(ph, num) = num.kcut > 0 ? (; kmax = num.kcut * k_medium(ph)) : (;)

has_absorber(num) = num.absorber > 0

"""
Absorber of the scattered field: damping rate α(x, y) = α_max·(f(x) + f(y)), f = (depth
in the band / w)², α_max = 3·nepers/w, which gives `nepers` at 45° across the band.
"""
function absorber_alpha_map(W, N, num)
    w = num.absorber
    x = collect(window_axis(W, N))
    f = @. clamp((abs(x) - (W / 2 - w)) / w, 0, 1)^2
    3 * num.absorber_nepers / w .* (f .+ f')
end

"""
Background of the layer (the field without object) for the absorber, as terms
(pattern)·exp(i·kz·z), z from the entrance: the incident wave, and with a mirror its
reflection -M·(polarization)·exp(i·kz·(2L - z)). Vectorial: transverse E and H in real
space, batch (p, s); scalar: E.
"""
function absorber_background(ph, W, N, num; scalar::Bool = false)
    st = sin_tilt(ph, W, num.tilt)
    kz = k_medium(ph) * sqrt(1 - st^2)
    L = ph.z_out - ph.z_in
    R = repeat(incident_ramp(W, N, num.tilt), 1, N)
    if scalar
        terms = [(; E = R, kz)]
        is_mirror(ph) && push!(terms, (; E = -cis(2kz * L) .* R, kz = -kz))
        return terms
    end
    ds = (W / N, W / N)
    pol = polarization_vectors(st)
    function term(P, q, direction)
        Ex = cat(P[1, 1] .* R, P[2, 1] .* R; dims = 3)
        Ey = cat(P[1, 2] .* R, P[2, 2] .* R; dims = 3)
        u = VectorialField(Ex, Ey, ds, ph.lambda0, ph.n_medium^2; direction)
        (; Ex, Ey, Hx = ifft(u.Hx, (1, 2)), Hy = ifft(u.Hy, (1, 2)), kz = q)
    end
    terms = [term(pol, kz, Forward())]
    is_mirror(ph) &&
        push!(terms, term(-cis(2kz * L) .* pol .* [1.0 1.0 -1.0], -kz, Backward()))
    terms
end

function absorber_kw(ph, W, N, num; scalar::Bool = false)
    has_absorber(num) || return (;)
    (; absorber = (; alpha = absorber_alpha_map(W, N, num),
                   background = absorber_background(ph, W, N, num; scalar)))
end

# ---------------------------------------------------------------------------------------
# Systems and models
# ---------------------------------------------------------------------------------------

function vectorial_system(ε, ph, W, N, num)
    T = num.T
    ds = (W / N, W / N)
    c = sqrt(1 - sin_tilt(ph, W, num.tilt)^2)
    E0 = num.device(Complex{T}.(repeat(incident_ramp(W, N, num.tilt), 1, N)))
    O = zero(E0)
    m = VectorialMediumModes(E0, ds, ph.lambda0, ph.n_medium^2)
    # Both polarizations in one batch: x (p, transverse part cos θ) then y (s)
    u0 = VectorialField(cat(T(c) .* E0, O; dims = 3), cat(O, E0; dims = 3), ds,
                        ph.lambda0, m)
    n0 = gauge(ph, num)
    extra = merge(num.strang ? (; strang = true) : (;), kmax_kw(ph, num),
                  absorber_kw(ph, W, N, num))
    bpm = VectorialBPM(u0, ph.z_out - ph.z_in, T.(ε), n0^2; step = num.step, extra...)
    if is_mirror(ph)
        BidirectionalSystem(VectorialSource(u0, m), bpm, Mirror(m))
    else
        BidirectionalSystem(VectorialSource(u0, m), VectorialSource(zero(u0), m), bpm)
    end
end

function scalar_system(n, ph, W, N, num; stateful::Bool)
    T = num.T
    ds = (W / N, W / N)
    E0 = num.device(Complex{T}.(repeat(incident_ramp(W, N, num.tilt), 1, N)))
    u0 = ScalarWaveField(E0, ds, ph.lambda0, ph.n_medium)
    # Real gauge without state (the transfer form cuts the evanescent waves)
    n0 = Complex{T}(stateful ? gauge(ph, num) : ph.n_medium)
    extra = merge(num.strang && stateful ? (; strang = true) : (;), kmax_kw(ph, num),
                  absorber_kw(ph, W, N, num; scalar = true))
    p = ScalarWaveBPM(u0, ph.z_out - ph.z_in, T.(n), n0; n0_loc = n0, stateful, extra...)
    m = ScalarMediumModes(u0, ph.n_medium)
    if is_mirror(ph)
        BidirectionalSystem(ScalarWaveSource(u0, m), p, Mirror(m))
    else
        BidirectionalSystem(ScalarWaveSource(u0, m), ScalarWaveSource(zero(u0), m), p)
    end
end

"""
propagate with the Krylov solver of num (p = nothing), p plain fixed-point iterations
before the round trip of the outputs (p an integer: the truncation of p + 1 round trips,
S1 for p = 0), or Neumann iterations until neumann_rtol (p = :neumann). Returns (fields,
iterations).
"""
function solve_system(system, num, p)
    if isnothing(p)
        solver = SOLVERS[num.solver](system)
        out = propagate(system, solver; itmax = num.itmax, rtol = num.T(num.rtol),
                        num.graph)
        ws = solver.workspace
        out, hasproperty(ws, :element_niter) ? maximum(ws.element_niter) : ws.stats.niter
    elseif p === :neumann
        history = Float64[]
        out = propagate(system, nothing; itmax = num.neumann_itmax,
                        rtol = num.T(num.neumann_rtol), history)
        out, length(history)
    else
        propagate(system, nothing; itmax = p), p
    end
end

"""
Fields (component, x, y) in real space from the Fourier transverse fields of plane waves
in the medium travelling toward +z (s = 1) or -z (s = -1): Ez from the divergence,
kx·Ex + ky·Ey + s·kz·Ez = 0.
"""
function xyz_fields(Ex_f, Ey_f, ph, W, N, s)
    kx, ky = kgrid(W, N)
    kz = sqrt.(complex.(k_medium(ph)^2 .- kx .^ 2 .- ky .^ 2))
    Ez_f = -s .* (kx .* Ex_f .+ ky .* Ey_f) ./ kz
    out = zeros(ComplexF32, 3, N, N)
    for (c, a) in enumerate((Ex_f, Ey_f, Ez_f))
        out[c, :, :] .= ifft(a)
    end
    out
end

function run_vectorial(ε, ph, W, N, num; p = nothing)
    system = vectorial_system(ε, ph, W, N, num)
    t = @elapsed begin
        out, niter = solve_system(system, num, p)
        m = system.s_in.medium
        t_fwd, _ = split_field(out.transmitted, m)
        _, r_bwd = split_field(out.reflected, m)
        tx, ty, rx, ry = Array(t_fwd.Ex), Array(t_fwd.Ey), Array(r_bwd.Ex), Array(r_bwd.Ey)
    end
    po = reshape(phase_out(ph, W, N, num.tilt), 1, N, 1)
    pin = reshape(incident_ramp(W, N, num.tilt), 1, N, 1)
    T = zeros(ComplexF32, 2, 3, N, N)
    R = zeros(ComplexF32, 2, 3, N, N)
    for b in 1:2
        T[b, :, :, :] .= xyz_fields(tx[:, :, b], ty[:, :, b], ph, W, N, 1) ./ po
        R[b, :, :, :] .= xyz_fields(rx[:, :, b], ry[:, :, b], ph, W, N, -1) ./ pin
    end
    (; T, R, time = t, niter)
end

function scalar_result(tE, rE, ph, W, N, num, t, niter)
    po = phase_out(ph, W, N, num.tilt)
    pin = incident_ramp(W, N, num.tilt)
    amp = (sqrt(1 - sin_tilt(ph, W, num.tilt)^2), 1.0)  # transverse part of p, s
    T = zeros(ComplexF32, 2, 3, N, N)
    R = zeros(ComplexF32, 2, 3, N, N)
    for b in 1:2                     # the same scalar field for both polarizations
        T[b, b, :, :] .= amp[b] .* reshape(tE, N, N) ./ po
        R[b, b, :, :] .= amp[b] .* reshape(rE, N, N) ./ pin
    end
    (; T, R, time = t, niter)
end

function run_scalar(n, ph, W, N, num; p = nothing, stateful = true)
    system = scalar_system(n, ph, W, N, num; stateful)
    t = @elapsed begin
        out, niter = solve_system(system, num, p)
        m = system.s_in.medium
        t_fwd, _ = split_field(out.transmitted, m)
        _, r_bwd = split_field(out.reflected, m)
        tE, rE = ifft(Array(t_fwd.E)), ifft(Array(r_bwd.E))
    end
    scalar_result(tE, rE, ph, W, N, num, t, niter)
end

"""
Beam propagation method: the ASBPM of FPSS, phase screens exp(i·k0·Δn·dz) (divided by
cos θ if tilted), with the absorber of the scattered field of the FPSS layers (same
damping, background of the incident wave). In front of a mirror, the double pass (rMSBP):
the ASBPM ends on the Mirror, and a single round trip gives the reflected field, the
background of the backward pass being the reflection of the incident wave.
"""
function run_bpm(n, ph, W, N, num; tilted::Bool = false)
    T = num.T
    ds = (W / N, W / N)
    obliquity = tilted ? 1 / sqrt(1 - sin_tilt(ph, W, num.tilt)^2) : 1.0
    E0 = Complex{T}.(repeat(incident_ramp(W, N, num.tilt), 1, N))
    u = ScalarField(num.device(E0), ds, ph.lambda0)
    absorber = has_absorber(num) ?
               (; alpha = absorber_alpha_map(W, N, num),
                background = absorber_background(ph, W, N, num; scalar = true)) : nothing
    bpm = ASBPM(u, ph.z_out - ph.z_in, T.(n .- ph.n_medium), ph.n_medium; obliquity,
                absorber)
    if is_mirror(ph)
        s = BidirectionalSystem(ScalarSource(u), bpm, Mirror(u))
        t = @elapsed rE = Array(electric_field(propagate(s, nothing; itmax = 0).reflected))
        return scalar_result(fill(ComplexF32(NaN), N, N), rE, ph, W, N, num, t, 0)
    end
    s = BidirectionalSystem(ScalarSource(u), bpm)
    t = @elapsed tE = Array(electric_field(propagate(s, nothing).transmitted))
    scalar_result(tE, zeros(ComplexF32, N, N), ph, W, N, num, t, 0)
end

"""
Field reflected by the mirror alone on z_in, over the incident phase, (pol, component):
-M·(polarization)·exp(2i·k·cos θ·(z_m - z_in)), M = diag(1, 1, -1).
"""
function mirror_background(ph, W, tilt)
    st = sin_tilt(ph, W, tilt)
    phase = cis(2 * k_medium(ph) * sqrt(1 - st^2) * (ph.z_out - ph.z_in))
    -polarization_vectors(st) .* [1.0 1.0 -1.0] .* phase
end

"""Permittivity of the phantom on the voxels of the run (voxel_eps, nz from num.dz)."""
voxelize(ph, W, N, num) = voxel_eps(ph, W, N, n_slices(ph, num); supersample = num.supersample)

"""
Solve the voxelized phantom ε with each model of `models`; returns a Dict
model => (; T, R, time, niter). In front of a mirror, R is the field reflected by the
object: the reflection of the mirror alone is removed, as in the reference. With
`verbose`, prints the grid and the time and iterations of each model.
"""
function run_models(ph, W, N, num, ε; models, verbose::Bool = true)
    n = sqrt.(ε)
    nz = size(ε, 3)
    verbose &&
        @printf("%s, W = %g µm, N = %d, %d slices of %.0f nm, n0 = %s, absorber %g µm, θ = %.1f°%s\n",
                ph.name, W, N, nz, 1e3 * (ph.z_out - ph.z_in) / nz, string(gauge(ph, num)),
                num.absorber, asind(sin_tilt(ph, W, num.tilt)),
                is_mirror(ph) ? ", mirror $(ph.mirror_gap) µm above" : "")
    solve_model(model) =
        model === :S ? run_vectorial(ε, ph, W, N, num) :
        model === :SN ? run_vectorial(ε, ph, W, N, real_gauge(num); p = :neumann) :
        model === :S2 ? run_vectorial(ε, ph, W, N, real_gauge(num); p = 1) :
        model === :S1 ? run_vectorial(ε, ph, W, N, real_gauge(num); p = 0) :
        model === :sS ? run_scalar(n, ph, W, N, num) :
        model === :sSN ? run_scalar(n, ph, W, N, real_gauge(num); p = :neumann) :
        model === :T1 ? run_scalar(n, ph, W, N, num; p = 0, stateful = false) :
        model === :BPM ? run_bpm(n, ph, W, N, num) :
        model === :BPMt ? run_bpm(n, ph, W, N, num; tilted = true) :
        error("unknown model $model")
    res = Dict{Symbol, Any}()
    for model in models
        r = solve_model(model)
        is_mirror(ph) &&
            (r.R .-= reshape(ComplexF32.(mirror_background(ph, W, num.tilt)), 2, 3, 1, 1))
        verbose && @printf("  %-12s %8.2f s  %4d iterations\n", MODEL_LABELS[model], r.time,
                           r.niter)
        res[model] = r
        GC.gc()
    end
    res
end

"""
Run each model before the timed runs, so that their times are those of the solutions:
once on a coarse grid of the same window (32 × 32 pixels, a few iterations), which
compiles the code, then, for the models of a few round trips at most (cheap: the forward
models, S1 and S2), once on the grid of the run, which also takes the costs of the first
call at a size out of their times (FFT plans made on the fly, first allocations on the
GPU), costs of the order of their own time. The iterative models (S, SN, sS, sSN), whose
times are seconds, run only on the coarse grid.
"""
function warm_up(ph, W, N, num, ε; models)
    small = merge(num, (; itmax = 3, neumann_itmax = 2))
    run_models(ph, W, 32, small, voxelize(ph, W, 32, small); models, verbose = false)
    cheap = filter(in((:BPM, :BPMt, :T1, :S1, :S2)), models)
    isempty(cheap) || run_models(ph, W, N, num, ε; models = cheap, verbose = false)
    nothing
end

# ---------------------------------------------------------------------------------------
# Comparison with the reference
# ---------------------------------------------------------------------------------------

"""
A field (x, y) of a model or of the reference, as the comparison sees it: weighted by the
taper of the absorber, restricted to the pupil of numerical aperture num.na, then divided
again by the incident phase ramp.
"""
function seen(F::AbstractMatrix, ph, W, N, num)
    pupil(F .* weight(ph, W, N, num), ph, W, N, num.na) ./
    repeat(incident_ramp(W, N, num.tilt), 1, N)
end

"""
Weight of the comparison with an absorber of width w: 1 inside, a cos² roll over `roll`
µm, 0 from the absorbing band on; ones without absorber.
"""
function comparison_taper(W, N, w; roll = 1.0)
    w <= 0 && return ones(N, N)
    x = collect(window_axis(W, N))
    inner = W / 2 - w - roll
    g = @. ifelse(abs(x) <= inner, 1.0,
                  ifelse(abs(x) >= W / 2 - w, 0.0, cos(π / 2 * (abs(x) - inner) / roll)^2))
    g .* g'
end

"""
Fields restricted to the orders |k⊥| ≤ na·k0 (pupil of numerical aperture na in the
medium), as a microscope objective collects them.
"""
function pupil(A::AbstractMatrix, ph, W, N, na)
    kx, ky = kgrid(W, N)
    ifft(fft(A) .* (kx .^ 2 .+ ky .^ 2 .<= (na * 2π / ph.lambda0)^2))
end

"""
Weight of the fields in the comparison: the incident phase ramp (the fields are divided
by it, the pupil acts on the fields themselves) times the taper of the absorber.
"""
weight(ph, W, N, num) = repeat(incident_ramp(W, N, num.tilt), 1, N) .*
                        comparison_taper(W, N, num.absorber)

"""
Relative errors in the pupil, for the incident polarization pol (1: x or p, 2: y or s),
on the main component: T, ‖T - T_ref‖/‖T_ref - incident‖ (relative to the scattered
field); R, ‖R - R_ref‖/‖R_ref‖.
"""
function errors(r, ref, ph, W, N, num; pol = 1)
    w = weight(ph, W, N, num)
    sel(A) = pupil(A[pol, pol, :, :] .* w, ph, W, N, num.na)
    inc = ComplexF32(polarization_vectors(only(ref["sin_theta"]))[pol, pol])
    T = haskey(ref, "T") ?
        norm(sel(r.T) .- sel(ref["T"])) /
        norm(sel(ref["T"]) .- pupil(fill(inc, N, N) .* w, ph, W, N, num.na)) : NaN
    R = norm(sel(r.R) .- sel(ref["R"])) / norm(sel(ref["R"]))
    (; T, R)
end

"""Root mean square over the two incident polarizations of the errors of a model."""
function rms_errors(r, ref, ph, W, N, num)
    e1, e2 = errors(r, ref, ph, W, N, num; pol = 1), errors(r, ref, ph, W, N, num; pol = 2)
    (; T = sqrt((e1.T^2 + e2.T^2) / 2), R = sqrt((e1.R^2 + e2.R^2) / 2),
     T_p = e1.T, T_s = e2.T)
end

"""
Angular spectrum of the error on a plane (main component of the incident polarization
x): bin centers in |k⊥|/k and power per bin.
"""
function error_spectrum(r, ref, ph, W, N, num; which = :T, bin = 0.02)
    kx, ky = kgrid(W, N)
    kt = sqrt.(kx .^ 2 .+ ky .^ 2) ./ k_medium(ph)
    edges = 0:bin:(maximum(kt) + bin)
    idx = clamp.(floor.(Int, kt ./ bin) .+ 1, 1, length(edges))
    A, B = which === :T ? (r.T, ref["T"]) : (r.R, ref["R"])
    F = abs2.(fft((A[1, 1, :, :] .- B[1, 1, :, :]) .* weight(ph, W, N, num)))
    p = zeros(length(edges))
    for (i, f) in zip(idx, F)
        p[i] += f
    end
    collect(edges) .+ bin / 2, p
end
