# # Getting started
#
# This page builds two systems with FPSS.jl, on the CPU and in a few seconds: a dielectric
# slab, against the Airy formula, and a periodic array of cylindrical pillars. It shows the
# pieces of every computation: a field, two sources, the components between them, the
# system, and the solution of its fixed point.

using FPSS

# ## A slab between two media
#
# All lengths are in the same unit, here the micrometer. A plane wave at normal incidence
# needs a single pixel: the transverse grid has the size 1 × 1, and its steps do not
# matter. The incident field is a [`VectorialField`](@ref), built from its transverse
# electric field, here polarized along x, as the forward modes of the input medium, and
# its magnetic field follows. Vectorial media are given by their permittivity.

n_in, n_slab, n_out, thickness = 1.0, 1.5, 1.0, 0.3
E, ds = ones(ComplexF64, 1, 1), (1.0, 1.0)

function slab_system(λ)
    u0 = VectorialField(E, (1, 0), ds, λ, n_in^2)
    BidirectionalSystem(VectorialSource(u0, n_in^2),
                        VectorialSource(zero(u0), n_out^2),
                        VectorialPropagator(u0, thickness, n_slab^2))
end

# The system lies between two sources: the input one emits the incident field, the output
# one a field zero, and each keeps the field leaving the system through it. The slab is a
# free propagation in its own medium, and the system inserts the flat interfaces with the
# outer media. [`propagate`](@ref) solves the fixed point, here by GMRES, and returns the
# reflected and transmitted fields. [`split_field`](@ref) keeps the backward modes of the
# reflected field in the input medium.

function reflectance(λ)
    s = slab_system(λ)
    out = propagate(s, GmresSolver(s); rtol = 1e-12)
    _, r = split_field(out.reflected, n_in^2)
    abs2(r.Ex[1])
end

function airy(λ)
    r12 = (n_in - n_slab) / (n_in + n_slab)
    P2 = cis(2 * 2π / λ * n_slab * thickness)
    abs2(r12 * (1 - P2) / (1 - r12^2 * P2))
end

λs = range(0.4, 1.2; length = 41)
maximum(abs.(reflectance.(λs) .- airy.(λs)))

# The fixed point sums every reflection inside the slab, and the result agrees with the
# Airy formula to the tolerance of the solver.
#
# ## Truncations of the fixed point
#
# With `solver = nothing`, [`propagate`](@ref) replaces the fixed point by plain
# iterations of the round trip from the current state, zero for a new system:
# `itmax = n - 1` gives the truncation of n round trips, Sn in the paper. One round trip
# gives the transmitted field of a multislice method and the single reflections, and each
# further round trip adds two orders of reflection.

λ = 0.8
errors = map(1:6) do n
    s = slab_system(λ)
    out = propagate(s, nothing; itmax = n - 1)
    _, r = split_field(out.reflected, n_in^2)
    abs(abs2(r.Ex[1]) - airy(λ))
end

# The error decreases by the square of the internal reflection, (0.5/2.5)² = 0.04, at each
# round trip.
#
# ## A periodic array of pillars
#
# The next system is a square array of cylindrical pillars of index 2, of period 0.6 µm
# and height 0.6 µm, on a substrate of index 1.45, lit from the substrate at λ = 1 µm.
# The transverse grid samples one period with 20 × 20 pixels, the Fourier basis making it
# periodic.

a, h, λ = 0.6, 0.6, 1.0
n_post, n_sub, n_air, radius = 2.0, 1.45, 1.0, 0.15
Nx = 20
ds = (a / Nx, a / Nx)
xs = range(-a / 2 + ds[1] / 2; step = ds[1], length = Nx)       # pixel centers

# The permittivity is painted into a [`SmoothingMap`](@ref). A shape is a function of a
# point that returns the signed distance to its wall (negative inside), the outward
# normal of the nearest wall and its curvature. The pixels crossed by the wall take the
# anisotropic smoothing of Farjadpour et al., a [`ZDecEpsilon`](@ref) tensor.

function disk(p)
    ρ = hypot(p...)
    ρ - radius, (iszero(ρ) ? (1.0, 0.0) : p ./ ρ), 1 / radius
end

sm = paint!(SmoothingMap(n_air^2, (Nx, Nx)), disk, n_post^2, (xs, xs);
            method = PlanarFill(curvature = true))
ε = smoothed_permittivity(sm)
size(ε), typeof(ε[Nx ÷ 2, 1])

# The pillar is invariant along z: its permittivity is the same in each of its nz slices.
# The [`VectorialBPM`](@ref) propagates the field through them, split around the reference
# medium of permittivity n0², the gauge, whose small imaginary part damps the slow modes
# of the fixed point. The number of slices follows the stiffness condition of the paper.

nz = 128
ε_xyz = repeat(ε, 1, 1, nz)
n0 = 1.5 + 0.01im

E0 = ones(ComplexF64, Nx, Nx)
m_in = VectorialMediumModes(E0, ds, λ, n_sub^2)
m_out = VectorialMediumModes(E0, ds, λ, n_air^2)
u0 = VectorialField(E0, (1, 0), ds, λ, m_in)
normalize_power!(u0, n_sub^2)                                   # unit incident power

s = BidirectionalSystem(VectorialSource(u0, m_in), VectorialSource(zero(u0), m_out),
                        VectorialBPM(u0, h, ε_xyz, n0^2; strang = true))
solver = GmresDRSolver(s)
out = propagate(s, solver; rtol = 1e-8)
first(solver.workspace.element_niter)                           # products

# GMRES-DR converges in a few tens of products, each a round trip of the field through
# the slices. The zero order of the transmitted field gives the transmission of the
# array, and the powers of the two fields its energy balance.

t, _ = split_field(out.transmitted, m_out)
T00 = sqrt(n_air / n_sub) * t.Ex[1, 1] / u0.Ex[1, 1]
T_tot = only(power(out.transmitted, n_air^2)[1])
R_tot = only(power(out.reflected, n_sub^2)[2])
(; T00 = abs2(T00), T_tot, R_tot, balance = R_tot + T_tot)

# At this period, only the zero order propagates in both media, so that |T00|² is the
# whole transmitted power.
#
# ## On the GPU
#
# The same code runs on a CUDA GPU when the field is a GPU array: with `using CUDA`,
# `E0 = CUDA.ones(ComplexF32, Nx, Nx)` and the same steps. The permittivity and the
# states follow the field to the device. On the GPU, `propagate(s, solver; graph = true)`
# replays the round trip from a CUDA graph, which spares the launches of its many small
# kernels, and `GmresDRSolver(s; storage = Complex{Float16})` keeps the Krylov basis in
# half precision, halving or quartering its memory.
#
# The tutorials apply these pieces to the problems of the paper: tomography of
# biological samples, gratings, nanopillars and supercells of 100 pillars.
