# Scalar components and system: adjoints by dot products, exact solutions of simple
# layered problems (slab, mirror), convergence order of the split step.
module ScalarTests

using Test
using LinearAlgebra
using Random
using FPSS
using FPSS: alloc_fp_state, set_sources!

const C = ComplexF64
const λ = 0.77              # no grid order on the light cone, see fields.jl
const ds = (0.1, 0.1)
const N = 16                # grid of the adjoint tests: evanescent orders included
# Grid of the plane-wave tests (slabs, mirrors): the same orders (spacing 0.625/µm), with
# few pixels, since only one order is lit
const Np = 4
const dsp = (0.4, 0.4)
const k0 = 2π / λ

rand_wave(rng) = ScalarWaveField(randn(rng, C, N, N), randn(rng, C, N, N), ds, λ)

fdot(u, v) = dot(u.E, v.E) + dot(u.dzE, v.dzE)
sdot(::Nothing, ::Nothing) = zero(C)
sdot(a::NamedTuple, b::NamedTuple) = sum(map(dot, Tuple(a), Tuple(b)))
scopy(::Nothing) = nothing
scopy(a::NamedTuple) = map(copy, a)

# |⟨A·x, y⟩ - ⟨x, A'·y⟩| / |⟨A·x, y⟩| for the map (field, state) -> (field, state) of a
# component in one direction
function dot_test(rng, p, direction)
    st = alloc_fp_state(rand_wave(rng), p)
    rand_state() = isnothing(st) ? nothing : map(a -> randn!(rng, similar(a)), st)
    x, xs = rand_wave(rng), rand_state()
    y, ys = rand_wave(rng), rand_state()
    Ax, Axs = copy(x), scopy(xs)
    propagate!(Ax, Axs, p, direction)
    Ay, Ays = copy(y), scopy(ys)
    propagate_adjoint!(Ay, Ays, p, direction)
    lhs = fdot(Ax, y) + sdot(Axs, ys)
    rhs = fdot(x, Ay) + sdot(xs, Ays)
    abs(lhs - rhs) / abs(lhs)
end

# Plane wave of grid order (m, 0), amplitude 1: Fourier coefficient Np² at [m + 1, 1]
function plane_wave(m, n)
    x = (0:(Np - 1)) .* dsp[1]
    E = [cis(2π * m * xi / (Np * dsp[1])) for xi in x, _ in 1:Np]
    ScalarWaveField(C.(E), dsp, λ, n)
end

amplitude(u, m) = u.E[m + 1, 1] / Np^2

kz(n, m) = sqrt(complex((k0 * n)^2 - (2π * m / (Np * dsp[1]))^2))

# Slab n2 of thickness d between two media n1, order m: transmitted amplitude at the
# exit face and reflected amplitude at the entrance face (E continuous with ∂zE)
function airy(n1, n2, d, m)
    k1, k2 = kz(n1, m), kz(n2, m)
    r12, t12, t21 = (k1 - k2) / (k1 + k2), 2k1 / (k1 + k2), 2k2 / (k1 + k2)
    r21 = -r12
    P = cis(k2 * d)
    den = 1 - r21^2 * P^2
    (t = t12 * t21 * P / den, r = r12 + t12 * t21 * r21 * P^2 / den)
end

function slab_system(u0, n1, layer)
    s_in = ScalarWaveSource(u0, n1)
    s_out = ScalarWaveSource(zero(u0), n1)
    BidirectionalSystem(s_in, s_out, layer)
end

# Transmitted and reflected amplitudes of order m
function amplitudes(out, n1, m)
    _, r = split_field(out.reflected, n1)
    (t = amplitude(out.transmitted, m), r = amplitude(r, m))
end

@testset "scalar" begin
    rng = Xoshiro(1)
    u = rand_wave(rng)
    nz = 5
    n_xyz = 1.3 .+ 0.2 .* rand(rng, N, N, nz)
    n0 = 1.33

    @testset "adjoints of the components" begin
        bg = [(; E = ones(C, N, N), kz = k0 * n0)]
        absorber = (; alpha = 2 .* rand(rng, N, N), background = bg)
        components = [
            "propagator" => ScalarWavePropagator(u, 0.3, 1.2 + 0.01im),
            "propagator, stateless" => ScalarWavePropagator(u, 0.3, 1.2; stateful = false),
            "interface" => FlatInterface(ScalarMediumModes(u, 1.0),
                                         ScalarMediumModes(u, 1.5 + 0.02im)),
            "mirror" => Mirror(u, 1.2),
            "BPM" => ScalarWaveBPM(u, 0.5, n_xyz, n0; strang = false),
            "BPM, strang" => ScalarWaveBPM(u, 0.5, n_xyz, n0; strang = true),
            "BPM, stateless" => ScalarWaveBPM(u, 0.5, n_xyz, n0; stateful = false),
            "BPM, kmax" => ScalarWaveBPM(u, 0.5, n_xyz, n0; kmax = 0.8 * k0 * n0),
            "BPM, absorber" => ScalarWaveBPM(u, 0.5, n_xyz, n0; absorber),
        ]
        for (name, p) in components
            set_sources!(p, false)       # the absorber background is an affine term
            @testset "$name" begin
                for dir in (Forward(), Backward())
                    @test dot_test(rng, p, dir) < 1e-12
                end
            end
        end
    end

    @testset "adjoint of the linear operator of a system" begin
        s = BidirectionalSystem(ScalarWaveSource(u, 1.0),
                                ScalarWaveSource(zero(u), 1.4),
                                ScalarWavePropagator(u, 0.2, 1.2),
                                ScalarWaveBPM(u, 0.5, n_xyz, n0; strang = true),
                                ScalarWaveBPM(u, 0.3, n_xyz, 1.0))
        @test test_adjoint(s, x -> randn!(rng, x)) < 1e-12
    end

    @testset "slab: free propagation between two interfaces" begin
        n1, n2, d = 1.0, 1.5, 0.6
        for m in (0, 1)
            u0 = plane_wave(m, n1)
            ref = airy(n1, n2, d, m)
            s = slab_system(u0, n1, ScalarWavePropagator(u0, d, n2))
            a = amplitudes(propagate(s, GmresSolver(s); rtol = 1e-13), n1, m)
            @test a.t ≈ ref.t rtol = 1e-10
            @test a.r ≈ ref.r rtol = 1e-10
            s = slab_system(u0, n1, ScalarWavePropagator(u0, d, n2))
            fp_solve!(s; itmax = 100)
            a = amplitudes(propagate(s, nothing), n1, m)
            @test a.t ≈ ref.t rtol = 1e-10
            @test a.r ≈ ref.r rtol = 1e-10
        end
    end

    @testset "slab: BPM in the medium of the slab (no kick)" begin
        n1, n2, d, nz = 1.0, 1.5, 0.6, 7
        n_slab = fill(n2, Np, Np, nz)
        for m in (0, 1), strang in (false, true)
            u0 = plane_wave(m, n1)
            ref = airy(n1, n2, d, m)
            s = slab_system(u0, n1, ScalarWaveBPM(u0, d, n_slab, n2; strang))
            a = amplitudes(propagate(s, GmresSolver(s); rtol = 1e-13), n1, m)
            @test a.t ≈ ref.t rtol = 1e-10
            @test a.r ≈ ref.r rtol = 1e-10
        end
    end

    @testset "slab: BPM in the outer medium, order of the split step" begin
        n1, n2, d = 1.0, 1.5, 0.6
        u0 = plane_wave(0, n1)
        ref = airy(n1, n2, d, 0)
        function split_error(nz, strang)
            p = ScalarWaveBPM(u0, d, fill(n2, Np, Np, nz), n1; strang)
            s = slab_system(u0, n1, p)
            a = amplitudes(propagate(s, GmresSolver(s); rtol = 1e-13), n1, 0)
            abs(a.t - ref.t) + abs(a.r - ref.r)
        end
        e = [split_error(nz, false) for nz in (40, 80, 160)]
        @test e[1] > e[2] > e[3]
        e = [split_error(nz, true) for nz in (40, 80, 160)]
        @test 3 < e[1] / e[2] < 5
        @test 3 < e[2] / e[3] < 5
    end

    @testset "slab: Neumann iterations and GMRES agree" begin
        n1, d, nz = 1.0, 0.6, 30
        u0 = plane_wave(1, n1)
        layer() = ScalarWaveBPM(u0, d, 1.0 .+ 0.1 .* rand(Xoshiro(2), Np, Np, nz), n1)
        s = slab_system(u0, n1, layer())
        a = amplitudes(propagate(s, GmresSolver(s); rtol = 1e-13), n1, 1)
        s = slab_system(u0, n1, layer())
        fp_solve!(s; itmax = 200)
        b = amplitudes(propagate(s, nothing), n1, 1)
        @test a.t ≈ b.t rtol = 1e-9
        @test a.r ≈ b.r rtol = 1e-9
    end

    @testset "mirror" begin
        n1, d = 1.2, 0.45
        for m in (0, 1)
            u0 = plane_wave(m, n1)
            s = BidirectionalSystem(ScalarWaveSource(u0, n1),
                                    ScalarWavePropagator(u0, d, n1), Mirror(u0, n1))
            fp_solve!(s; itmax = 3)
            a = amplitudes(propagate(s, nothing), n1, m)
            @test a.r ≈ -cis(2 * kz(n1, m) * d) rtol = 1e-12
            @test abs(a.t) < 1e-12
        end
    end
end

end
