# Solvers: GMRES-DR and GCROT on dense matrices against direct solves and Krylov.jl
# (iterates of full GMRES, restarts, batches, reduced storage, resumed and recycled
# solves); every solver on the fixed point of a system.
module SolverTests

using Test
using LinearAlgebra
using Random
using FPSS
using FPSS.Solvers: GmresDRWorkspace, gmresdr!, GcrotWorkspace, gcrot!, BatchLayout

const Krylov = FPSS.Krylov
const C = ComplexF64

# A = I - G, G with most eigenvalues in the disk of radius 0.7 and a few slow modes near
# 1, as the round trip of a fixed point
function fixed_point_matrix(rng, n; slow = (0.97, 0.98 * cis(0.3), 0.98 * cis(-0.3),
                                            0.95 * cis(1.0), 0.96))
    λ = [0.7 * sqrt(rand(rng)) * cis(2π * rand(rng)) for _ in 1:n]
    λ[1:length(slow)] .= slow
    Q = I + 0.1 * randn(rng, C, n, n)
    I - Q * Diagonal(λ) / Q
end

relerr(x, y) = norm(x - y) / norm(y)

function gmresdr(A, b; kw...)
    n = length(b)
    ws = GmresDRWorkspace(n, n, Vector{C}; kw...)
    stats = gmresdr!(ws, A, b; atol = 0, rtol = 1e-10, maxit = 5000)
    ws, stats
end

@testset "solvers" begin
    rng = Xoshiro(5)
    n = 200
    A = fixed_point_matrix(rng, n)
    b = randn(rng, C, n)
    x = A \ b

    @testset "GMRES-DR: iterates of full GMRES" begin
        for k in (7, 20, 45)
            ws = GmresDRWorkspace(n, n, Vector{C}; memory = n, deflation = 0)
            gmresdr!(ws, A, b; atol = 0, rtol = 1e-14, maxit = k)
            xk, _ = Krylov.gmres(A, b; memory = n, itmax = k, atol = 0.0, rtol = 1e-14)
            @test relerr(ws.x, xk) < 1e-9
        end
    end

    @testset "GMRES-DR: solution, deflation" begin
        ws0, s0 = gmresdr(A, b; memory = 20, deflation = 0)
        ws, s = gmresdr(A, b; memory = 20, deflation = 10)
        @test s0.solved && s.solved
        @test relerr(ws0.x, x) < 1e-8
        @test relerr(ws.x, x) < 1e-8
        @test s.niter < s0.niter
    end

    @testset "GMRES-DR: reduced storage" begin
        ws, s = gmresdr(A, b; memory = 20, deflation = 10, storage = ComplexF32)
        @test s.solved
        @test relerr(ws.x, x) < 1e-8
        ws = GmresDRWorkspace(n, n, Vector{C}; memory = 20, deflation = 10,
                              storage = Complex{Float16})
        s = gmresdr!(ws, A, b; atol = 0, rtol = 1e-7, maxit = 5000)
        @test s.solved
        @test relerr(ws.x, x) < 1e-6
    end

    @testset "GMRES-DR: resumed solve" begin
        ws, s = gmresdr(A, b; memory = 20, deflation = 10)
        part = GmresDRWorkspace(n, n, Vector{C}; memory = 20, deflation = 10)
        s1 = gmresdr!(part, A, b; atol = 0, rtol = 1e-10, maxit = 37)
        n1 = s1.niter
        s2 = gmresdr!(part, A, b; atol = 0, rtol = 1e-10, maxit = 5000, resume = true)
        @test s2.solved
        @test n1 + s2.niter == s.niter
        @test relerr(part.x, ws.x) < 1e-10
    end

    @testset "GMRES-DR: batch" begin
        P, B = 40, 3
        m = 2 * P * B                         # two blocks of P rows per element
        rows = [findall(r -> (r - 1) ÷ P % B + 1 == e, 1:m) for e in 1:B]
        As = [fixed_point_matrix(rng, length(r)) for r in rows]
        Ab = zeros(C, m, m)
        foreach((Ae, r) -> Ab[r, r] .= Ae, As, rows)
        bb = randn(rng, C, m)
        bb[rows[2]] .*= 1e-3                  # tolerances per element
        ws = GmresDRWorkspace(m, m, Vector{C}; memory = 20, deflation = 10,
                              layout = BatchLayout(P, B))
        s = gmresdr!(ws, Ab, bb; atol = 0, rtol = 1e-10, maxit = 5000)
        @test s.solved
        for e in 1:B
            we, se = gmresdr(As[e], bb[rows[e]]; memory = 20, deflation = 10)
            @test relerr(ws.x[rows[e]], we.x) < 1e-8
            @test abs(ws.element_niter[e] - se.niter) <= 1
        end
        @test s.niter == maximum(ws.element_niter)
    end

    @testset "GCROT" begin
        for truncation in (:usage, :oldest), storage in (nothing, ComplexF32)
            ws = GcrotWorkspace(n, n, Vector{C}; inner = 15, outer = 10, truncation,
                                storage)
            s = gcrot!(ws, A, b; atol = 0, rtol = 1e-10, maxit = 5000)
            @test s.solved
            @test relerr(ws.x, x) < 1e-8
        end
    end

    @testset "GCROT: recycling" begin
        ws = GcrotWorkspace(n, n, Vector{C}; inner = 15, outer = 10)
        gcrot!(ws, A, b; atol = 0, rtol = 1e-10, maxit = 5000)
        A2 = A + 1e-3 * randn(rng, C, n, n) / sqrt(n)
        b2 = randn(rng, C, n)
        s = gcrot!(ws, A2, b2; atol = 0, rtol = 1e-10, maxit = 5000, recycle = true)
        @test s.solved
        @test ws.recycled[] > 0
        @test relerr(ws.x, A2 \ b2) < 1e-8
    end

    @testset "fixed point of a system, every solver" begin
        N, λ, ds, nz = 16, 0.77, (0.1, 0.1), 10
        x1 = (0:(N - 1)) .* ds[1]
        n_xyz = 1.33 .+ 0.05 .* rand(Xoshiro(6), N, N, nz)
        n0 = 1.33 + 0.02im
        # Batch of two incident plane waves: orders 1 and -1
        E = zeros(C, N, N, 2)
        for (e, m) in enumerate((1, -1)), i in 1:N
            E[i, :, e] .= cis(2π * m * x1[i] / (N * ds[1]))
        end
        system(u) = BidirectionalSystem(ScalarWaveSource(u, 1.33),
                                        ScalarWaveSource(zero(u), 1.33),
                                        ScalarWaveBPM(u, 0.8, n_xyz, n0; strang = true))
        ub = ScalarWaveField(E, ds, λ, 1.33)
        s = system(ub)
        ref = propagate(s, GmresSolver(s; memory = 100); rtol = 1e-12)
        solvers = ["BiCGSTAB" => BicgstabSolver, "IDR(4)" => s -> IdrsSolver(s; s = 4),
                   "GMRES-DR" => s -> GmresDRSolver(s; memory = 20, deflation = 10),
                   "GMRES-DR, ComplexF32" =>
                       s -> GmresDRSolver(s; memory = 20, deflation = 10,
                                          storage = ComplexF32),
                   "GCROT" => s -> GcrotSolver(s; inner = 15, outer = 10)]
        for (name, make) in solvers
            @testset "$name" begin
                s = system(ub)
                out = propagate(s, make(s); rtol = 1e-11)
                @test relerr(out.transmitted.E, ref.transmitted.E) < 1e-8
                @test relerr(out.reflected.E, ref.reflected.E) < 1e-8
            end
        end
        # graph = true: ignored on the CPU (recorded round trips need CUDA), the same
        # products; the keyword reaches the operator without disturbing the solvers
        for make in (BicgstabSolver, s -> GmresDRSolver(s; memory = 20, deflation = 10))
            s1, s2 = system(ub), system(ub)
            out1 = propagate(s1, make(s1); rtol = 1e-11)
            out2 = propagate(s2, make(s2); rtol = 1e-11, graph = true)
            @test out2.transmitted.E == out1.transmitted.E
            @test out2.reflected.E == out1.reflected.E
        end
        # The batch of GMRES-DR solves each element as alone
        for e in 1:2
            u = ScalarWaveField(E[:, :, e], ds, λ, 1.33)
            s = system(u)
            out = propagate(s, GmresDRSolver(s; memory = 20, deflation = 10); rtol = 1e-11)
            @test relerr(out.transmitted.E, ref.transmitted.E[:, :, e]) < 1e-8
        end
    end
end

end
