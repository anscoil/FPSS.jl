# Unidirectional components (ScalarField) through the bidirectional system: adjoints,
# reciprocity of the two passes, BPM and double pass on a mirror (rMSBP) against the
# components applied by hand, gradients against finite differences.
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

    @testset "gradients" begin
        W = rand(rng, N, N)
        h = 1e-6
        systems = [
            "BPM" => (p -> BidirectionalSystem(ScalarSource(u0), p), :transmitted),
            "rMSBP" => (p -> BidirectionalSystem(ScalarSource(u0), p, Mirror(u0)),
                        :reflected),
        ]
        for (name, (make, out)) in systems
            @testset "$name" begin
                p = ASBPM(u0, L, dn, n0; obliquity = 1.05, trainable = true)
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
