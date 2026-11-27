# Unidirectional components (ScalarField) through the bidirectional system: adjoints,
# reciprocity of the two passes, BPM and double pass on a mirror (rMSBP) against the
# components applied by hand, the absorber of the scattered field, gradients against
# finite differences.
module UnidirectionalTests

using Test
using LinearAlgebra
using Random
using Zygote
using FPSS

const C = ComplexF64
const λ = 0.77
const N = 16
const ds = (0.1, 0.1)

rand_field(rng) = ScalarField(randn(rng, C, N, N), ds, λ)

function plane_wave(m)
    x = (0:(N - 1)) .* ds[1]
    ScalarField(C[cis(2π * m * xi / (N * ds[1])) for xi in x, _ in 1:N], ds, λ)
end

function dot_test(rng, p, direction)
    x, y = rand_field(rng), rand_field(rng)
    Ax = propagate!(copy(x), nothing, p, direction)
    Ay = propagate_adjoint!(copy(y), nothing, p, direction)
    abs(dot(Ax.E, y.E) - dot(x.E, Ay.E)) / abs(dot(Ax.E, y.E))
end

relerr(a, b) = norm(a - b) / norm(b)

# Absorber: damping rate growing quadratically toward the edges of the window, and kz of
# the plane wave of order m
function absorber_alpha(rate)
    x = abs.((0:(N - 1)) .- (N - 1) / 2) ./ (N / 2)
    f = max.(x .- 0.5, 0) .^ 2
    rate .* (f .+ f')
end
plane_kz(m, n0) = sqrt((2π * n0 / λ)^2 - (2π * m / (N * ds[1]))^2)

# The BPM with absorber composed by hand from ASProp and the screens and the damping in
# real space, one pass through the slices in `order`, background bg(z) of the pass
function bpm_by_hand(E, dn, L, n0, alpha, bg, order)
    nz = size(dn, 3)
    dz = L / nz
    m = exp.(-alpha .* dz)
    prop(E, z) = electric_field(propagate!(ScalarField(E, ds, λ), nothing,
                                           ASProp(ScalarField(E, ds, λ), z, n0), Forward()))
    E = prop(E, dz / 2)
    for (i, k) in enumerate(order)
        E = E .* cis.(2π / λ .* dn[:, :, k] .* dz)
        E = m .* E .+ (1 .- m) .* bg((k - 0.5) * dz)
        E = prop(E, i == length(order) ? dz / 2 : dz)
    end
    E
end

function loss_gradient(s, W, out)
    loss(s) = sum(abs2, W .* getproperty(propagate(s, nothing), out).E)
    loss(s), Zygote.gradient(loss, s)[1].components[2].dn
end

# Central difference of the loss along δ, from the contrast dn of the BPM p
function finite_difference(s, p, dn, δ, h, W, out)
    loss() = sum(abs2, W .* getproperty(propagate(s, nothing), out).E)
    p.dn .= dn .+ h .* δ
    Lp = loss()
    p.dn .= dn .- h .* δ
    Lm = loss()
    p.dn .= dn
    (Lp - Lm) / 2h
end

@testset "unidirectional" begin
    rng = Xoshiro(8)
    nz, L, n0 = 8, 0.9, 1.33
    dn = 0.05 .* rand(rng, N, N, nz)
    u0 = plane_wave(1)

    @testset "field" begin
        a = randn(rng, C, N, N)
        u = ScalarField(a, ds, λ)
        @test electric_field(u) ≈ a
        @test electric_field(copy(u)) ≈ a
        @test iszero(zero(u).E)
    end

    @testset "adjoints" begin
        for p in (ASProp(u0, 0.4, n0), ASBPM(u0, L, dn, n0; obliquity = 1.1)),
            dir in (Forward(), Backward())
            @test dot_test(rng, p, dir) < 1e-12
        end
    end

    @testset "passes" begin
        # Angular spectrum: composition, and the BPM without contrast
        u = rand_field(rng)
        a = propagate!(propagate!(copy(u), nothing, ASProp(u, 0.3, n0), Forward()),
                       nothing, ASProp(u, 0.6, n0), Forward())
        b = propagate!(copy(u), nothing, ASProp(u, 0.9, n0), Forward())
        @test a.E ≈ b.E
        c = propagate!(copy(u), nothing, ASBPM(u, 0.9, zeros(N, N, nz), n0), Forward())
        @test c.E ≈ b.E
        # Backward: the layer reversed in z
        p = ASBPM(u, L, dn, n0)
        q = ASBPM(u, L, reverse(dn; dims = 3), n0)
        @test propagate!(copy(u), nothing, p, Backward()).E ≈
              propagate!(copy(u), nothing, q, Forward()).E
    end

    @testset "system: BPM" begin
        p = ASBPM(u0, L, dn, n0)
        s = BidirectionalSystem(ScalarSource(u0), p)
        @test isempty(s.fp_state)
        out = propagate(s, nothing)
        @test out.transmitted.E ≈ propagate!(copy(u0), nothing, p, Forward()).E
        @test iszero(out.reflected.E)
    end

    @testset "system: double pass on a mirror (rMSBP)" begin
        p = ASBPM(u0, L, dn, n0)
        s = BidirectionalSystem(ScalarSource(u0), p, Mirror(u0))
        out = propagate(s, nothing)
        v = propagate!(copy(u0), nothing, p, Forward())
        v.E .*= -1
        propagate!(v, nothing, ASBPM(u0, L, reverse(dn; dims = 3), n0), Forward())
        @test out.reflected.E ≈ v.E
        @test iszero(out.transmitted.E)
    end

    @testset "absorber" begin
        alpha = absorber_alpha(40.0)
        e0 = electric_field(u0)
        kz = plane_kz(1, n0)
        incident = (; E = e0, kz)
        reflected = (; E = -cis(2kz * L) .* e0, kz = -kz)   # by a mirror at the exit
        absorber(terms...) = (; alpha, background = collect(terms))
        # Without object, the background passes unchanged
        p = ASBPM(u0, L, zeros(N, N, nz), n0; absorber = absorber(incident))
        out = propagate(BidirectionalSystem(ScalarSource(u0), p), nothing)
        @test electric_field(out.transmitted) ≈ cis(kz * L) .* e0
        p = ASBPM(u0, L, zeros(N, N, nz), n0; absorber = absorber(incident, reflected))
        out = propagate(BidirectionalSystem(ScalarSource(u0), p, Mirror(u0)), nothing;
                        itmax = 0)
        @test electric_field(out.reflected) ≈ -cis(2kz * L) .* e0
        # With an object, against the steps composed by hand
        p = ASBPM(u0, L, dn, n0; absorber = absorber(incident))
        out = propagate(BidirectionalSystem(ScalarSource(u0), p), nothing)
        ref = bpm_by_hand(e0, dn, L, n0, alpha, z -> cis(kz * z) .* e0, 1:nz)
        @test electric_field(out.transmitted) ≈ ref
        p = ASBPM(u0, L, dn, n0; absorber = absorber(incident, reflected))
        out = propagate(BidirectionalSystem(ScalarSource(u0), p, Mirror(u0)), nothing;
                        itmax = 0)
        down = bpm_by_hand(e0, dn, L, n0, alpha, z -> cis(kz * z) .* e0, 1:nz)
        up = bpm_by_hand(-down, dn, L, n0, alpha, z -> -cis(kz * (2L - z)) .* e0, nz:-1:1)
        @test electric_field(out.reflected) ≈ up
        # The damping acts: the same layer without absorber differs
        q = ASBPM(u0, L, dn, n0)
        @test relerr(electric_field(propagate(BidirectionalSystem(ScalarSource(u0), q),
                                              nothing).transmitted), ref) > 1e-3
        # Adjoints: the linear part (sources off), and the linear operator of the fixed
        # point of the double pass, which switches the background off itself
        FPSS.set_sources!(p, false)
        for dir in (Forward(), Backward())
            @test dot_test(rng, p, dir) < 1e-12
        end
        FPSS.set_sources!(p, true)
        s = BidirectionalSystem(ScalarSource(u0), p, Mirror(u0))
        @test test_adjoint(s, a -> randn!(rng, a)) < 1e-12
        @test p.absorber.active[]
        # Wrong backgrounds
        @test_throws ArgumentError ASBPM(u0, L, dn, n0;
                                         absorber = absorber((; E = e0, kz = 0.0)))
        @test_throws ArgumentError ASBPM(u0, L, dn, n0;
                                         absorber = absorber((; E = e0[1:8, :], kz)))
    end

    @testset "gradients" begin
        W = rand(rng, N, N)
        h = 1e-6
        systems = [
            "BPM" => (p -> BidirectionalSystem(ScalarSource(u0), p), :transmitted),
            "rMSBP" => (p -> BidirectionalSystem(ScalarSource(u0), p, Mirror(u0)),
                        :reflected),
        ]
        e0, kz = electric_field(u0), plane_kz(1, n0)
        absorbed = (; alpha = absorber_alpha(40.0),
                    background = [(; E = e0, kz), (; E = -cis(2kz * L) .* e0, kz = -kz)])
        for (name, (make, out)) in systems, absorber in (nothing, absorbed)
            @testset "$name, absorber $(!isnothing(absorber))" begin
                p = ASBPM(u0, L, dn, n0; obliquity = 1.05, trainable = true, absorber)
                s = make(p)
                _, g = loss_gradient(s, W, out)
                δ = randn(rng, N, N, nz)
                @test dot(g, δ) ≈ finite_difference(s, p, dn, δ, h, W, out) rtol = 1e-6
                for i in rand(rng, CartesianIndices(dn), 3)
                    δ = zeros(N, N, nz)
                    δ[i] = 1
                    d = finite_difference(s, p, dn, δ, h, W, out)
                    @test abs(g[i] - d) <= 1e-6 * norm(g)
                end
            end
        end
    end
end

end
