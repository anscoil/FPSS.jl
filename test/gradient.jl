# Gradient of a loss on the outputs of a system with respect to the index of a scalar
# BPM, by the implicit function theorem (Zygote), against central finite differences:
# along a random direction of all the voxels, and voxel by voxel.
module GradientTests

using Test
using LinearAlgebra
using Random
using Zygote
using FPSS

const C = ComplexF64
const λ = 0.77
const N = 8
const ds = (0.2, 0.2)       # orders 0.625/µm apart, none on the light cone

function plane_wave(m, n)
    x = (0:(N - 1)) .* ds[1]
    E = C[cis(2π * m * xi / (N * ds[1])) for xi in x, _ in 1:N]
    ScalarWaveField(E, ds, λ, n)
end

function loss(s, solver, W; kwargs...)
    out = propagate(s, solver; rtol = 1e-13, kwargs...)
    sum(abs2, W .* out.transmitted.E) + sum(abs2, W .* out.reflected.E)
end

# Central difference of the loss along δ, from the index n of the BPM p
function finite_difference(s, p, n, δ, h, W)
    p.n_xyz .= n .+ h .* δ
    Lp = loss(s, GmresSolver(s; memory = 100), W)
    p.n_xyz .= n .- h .* δ
    Lm = loss(s, GmresSolver(s; memory = 100), W)
    p.n_xyz .= n
    (Lp - Lm) / 2h
end

@testset "gradient" begin
    rng = Xoshiro(7)
    nz = 6
    n = 1.33 .+ 0.08 .* rand(rng, N, N, nz)
    W = rand(rng, N, N)
    u0 = plane_wave(1, 1.33)
    # Stateless: real gauge (the state of the interfaces between equal media carries the
    # coupling of the passes)
    cases = [(; strang = false, stateful = true, n0 = 1.33 + 0.02im),
             (; strang = true, stateful = true, n0 = 1.33 + 0.02im),
             (; strang = false, stateful = false, n0 = 1.33)]
    for case in cases
        (; strang, stateful, n0) = case
        @testset "strang = $strang, stateful = $stateful" begin
            p = ScalarWaveBPM(u0, 0.6, n, n0; strang, stateful, trainable = true)
            s = BidirectionalSystem(ScalarWaveSource(u0, 1.33),
                                    ScalarWaveSource(zero(u0), 1.5), p)
            solver = GmresSolver(s; memory = 100)
            g = Zygote.gradient(s -> loss(s, solver, W), s)[1].components[2].n_xyz
            @test size(g) == size(n)
            # graph = true reaches the adjoint solve (ignored on the CPU): same gradient
            gg = Zygote.gradient(s -> loss(s, solver, W; graph = true), s)[1]
            @test gg.components[2].n_xyz == g
            h = 1e-6
            δ = randn(rng, N, N, nz)
            d = finite_difference(s, p, n, δ, h, W)
            @test dot(g, δ) ≈ d rtol = 1e-6
            for i in rand(rng, CartesianIndices(n), 4)
                δ = zeros(N, N, nz)
                δ[i] = 1
                d = finite_difference(s, p, n, δ, h, W)
                @test abs(g[i] - d) <= 1e-6 * norm(g)
            end
        end
    end
end

end
