# Vectorial components and system: adjoints by dot products (VectorialBPM has no adjoint
# yet), exact solutions of slabs and mirrors in TE and TM at oblique incidence, order of
# the split step, isotropic and diagonal tensor permittivities.
module VectorialTests

using Test
using LinearAlgebra
using Random
using FPSS
using FPSS: alloc_fp_state

const C = ComplexF64
const λ = 0.77              # no grid order on the light cone, see fields.jl
const ds = (0.1, 0.1)
const N = 16                # grid of the adjoint tests: evanescent orders included
# Grid of the plane-wave tests (slabs, mirrors): the same orders (spacing 0.625/µm), with
# few pixels, since only one order is lit
const Np = 4
const dsp = (0.4, 0.4)
const k0 = 2π / λ

rand_field(rng) = VectorialField((randn(rng, C, N, N) for _ in 1:4)..., ds, λ)

fdot(u, v) = dot(u.Ex, v.Ex) + dot(u.Ey, v.Ey) + dot(u.Hx, v.Hx) + dot(u.Hy, v.Hy)
sdot(::Nothing, ::Nothing) = zero(C)
sdot(a::NamedTuple, b::NamedTuple) = sum(map(dot, Tuple(a), Tuple(b)))
scopy(::Nothing) = nothing
scopy(a::NamedTuple) = map(copy, a)

function dot_test(rng, p, direction)
    st = alloc_fp_state(rand_field(rng), p)
    rand_state() = isnothing(st) ? nothing : map(a -> randn!(rng, similar(a)), st)
    x, xs = rand_field(rng), rand_state()
    y, ys = rand_field(rng), rand_state()
    Ax, Axs = copy(x), scopy(xs)
    propagate!(Ax, Axs, p, direction)
    Ay, Ays = copy(y), scopy(ys)
    propagate_adjoint!(Ay, Ays, p, direction)
    lhs = fdot(Ax, y) + sdot(Axs, ys)
    rhs = fdot(x, Ay) + sdot(xs, Ays)
    abs(lhs - rhs) / abs(lhs)
end

# Plane wave of grid order (m, 0) in TE (E⊥ along y) or TM (E⊥ along x), amplitude 1 of
# E⊥: Fourier coefficient Np² at [m + 1, 1] of Ey (TE) or Ex (TM)
function plane_wave(m, ε, pol)
    x = (0:(Np - 1)) .* dsp[1]
    E = C[cis(2π * m * xi / (Np * dsp[1])) for xi in x, _ in 1:Np]
    Z = zero(E)
    pol === :TE ? VectorialField(Z, E, dsp, λ, ε) : VectorialField(E, Z, dsp, λ, ε)
end

amplitude(u, m, pol) = (pol === :TE ? u.Ey : u.Ex)[m + 1, 1] / Np^2

kz(ε, m) = sqrt(complex(k0^2 * ε - (2π * m / (Np * dsp[1]))^2))

# Slab ε2 of thickness d between two media ε1: tangential E, admittances kz (TE) and
# ε/kz (TM)
function airy(ε1, ε2, d, m, pol)
    k1, k2 = kz(ε1, m), kz(ε2, m)
    Y1, Y2 = pol === :TE ? (k1, k2) : (ε1 / k1, ε2 / k2)
    r12, t12, t21 = (Y1 - Y2) / (Y1 + Y2), 2Y1 / (Y1 + Y2), 2Y2 / (Y1 + Y2)
    r21 = -r12
    P = cis(k2 * d)
    den = 1 - r21^2 * P^2
    (t = t12 * t21 * P / den, r = r12 + t12 * t21 * r21 * P^2 / den)
end

function slab_system(u0, ε1, layer)
    BidirectionalSystem(VectorialSource(u0, ε1), VectorialSource(zero(u0), ε1), layer)
end

function amplitudes(out, ε1, m, pol)
    _, r = split_field(out.reflected, ε1)
    (t = amplitude(out.transmitted, m, pol), r = amplitude(r, m, pol))
end

solve(s) = propagate(s, GmresSolver(s); rtol = 1e-13)

@testset "vectorial" begin
    rng = Xoshiro(3)
    u = rand_field(rng)
    aniso = ZDecEpsilon(2.3 + 0.01im, 0.1, 0.1, 2.0, 2.6)

    @testset "adjoints of the components" begin
        components = [
            "propagator" => VectorialPropagator(u, 0.3, 1.44 + 0.02im),
            "propagator, stateless" => VectorialPropagator(u, 0.3, 1.44; stateful = false),
            "propagator, anisotropic" => VectorialPropagator(u, 0.3, aniso),
            "interface" => FlatInterface(VectorialMediumModes(u, 1.0),
                                         VectorialMediumModes(u, aniso)),
            "mirror" => Mirror(u, 1.44),
        ]
        for (name, p) in components
            @testset "$name" begin
                for dir in (Forward(), Backward())
                    @test dot_test(rng, p, dir) < 1e-12
                end
            end
        end
    end

    @testset "slab: free propagation between two interfaces" begin
        ε1, ε2, d = 1.0, 2.25, 0.6
        for m in (0, 1), pol in (:TE, :TM)
            u0 = plane_wave(m, ε1, pol)
            ref = airy(ε1, ε2, d, m, pol)
            a = amplitudes(solve(slab_system(u0, ε1, VectorialPropagator(u0, d, ε2))),
                           ε1, m, pol)
            @test a.t ≈ ref.t rtol = 1e-10
            @test a.r ≈ ref.r rtol = 1e-10
        end
    end

    @testset "slab: BPM in the medium of the slab (no sheet)" begin
        ε1, ε2, d, nz = 1.0, 2.25, 0.6, 9
        options = [(; strang = false), (; symmetric = true, strang = false),
                   (; strang = true), (; step = 3, interaction = true)]
        for m in (0, 1), pol in (:TE, :TM), opt in options
            u0 = plane_wave(m, ε1, pol)
            ref = airy(ε1, ε2, d, m, pol)
            p = VectorialBPM(u0, d, fill(ε2, Np, Np, nz), ε2; opt...)
            a = amplitudes(solve(slab_system(u0, ε1, p)), ε1, m, pol)
            @test a.t ≈ ref.t rtol = 1e-10
            @test a.r ≈ ref.r rtol = 1e-10
        end
    end

    @testset "slab: BPM in the outer medium, order of the split step" begin
        ε1, ε2, d, m = 1.0, 2.25, 0.6, 1
        for pol in (:TE, :TM)
            u0 = plane_wave(m, ε1, pol)
            ref = airy(ε1, ε2, d, m, pol)
            function split_error(nz)
                p = VectorialBPM(u0, d, fill(ε2, Np, Np, nz), ε1; strang = true)
                a = amplitudes(solve(slab_system(u0, ε1, p)), ε1, m, pol)
                abs(a.t - ref.t) + abs(a.r - ref.r)
            end
            e = [split_error(nz) for nz in (40, 80, 160)]
            @test 3 < e[1] / e[2] < 5
            @test 3 < e[2] / e[3] < 5
        end
    end

    @testset "isotropic and diagonal tensor permittivities agree" begin
        nz = 8
        ε = 1.8 .+ 0.4 .* rand(Xoshiro(4), Np, Np, nz)
        εt = [ZDecEpsilon(e, 0.0, 0.0, e, e) for e in ε]
        u0 = plane_wave(1, 1.0, :TM)
        a = solve(slab_system(u0, 1.0, VectorialBPM(u0, 0.5, ε, 1.0; symmetric = true)))
        b = solve(slab_system(u0, 1.0, VectorialBPM(u0, 0.5, εt, 1.0; symmetric = true)))
        for f in (:Ex, :Ey, :Hx, :Hy)
            @test getfield(a.transmitted, f) ≈ getfield(b.transmitted, f) rtol = 1e-10
            @test getfield(a.reflected, f) ≈ getfield(b.reflected, f) rtol = 1e-10
        end
    end

    @testset "mirror" begin
        ε1, d = 1.44, 0.45
        for m in (0, 1), pol in (:TE, :TM)
            u0 = plane_wave(m, ε1, pol)
            s = BidirectionalSystem(VectorialSource(u0, ε1),
                                    VectorialPropagator(u0, d, ε1), Mirror(u0, ε1))
            fp_solve!(s; itmax = 3)
            a = amplitudes(propagate(s, nothing), ε1, m, pol)
            @test a.r ≈ -cis(2 * kz(ε1, m) * d) rtol = 1e-12
            @test abs(a.t) < 1e-12
        end
    end
end

end
