# CUDA graphs of the linear operator (graph = true): same fixed point (vectorial BPM),
# same gradient (scalar BPM, the vectorial one has no gradient yet) and fewer launch
# costs than the direct round trips, on the GPU. Not part of Pkg.test (no
# CUDA in the test dependencies); run it from the root of FPSS-dev with
#     julia -e 'using Pkg; Pkg.activate(temp = true); Pkg.develop(path = ".");
#               Pkg.add(["CUDA", "Zygote"]); include("test/gpu/graphs.jl")'
using Test
using LinearAlgebra
using Random
using CUDA
using Zygote
using FPSS

CUDA.functional() || error("no functional CUDA device")
CUDA.allowscalar(false)

const T = Float32
const λ = 0.532
relerr(a, b) = norm(a - b) / norm(b)

# A vectorial layer of random index around 1.33 on a GPU, both polarizations in a batch,
# a complex gauge for Krylov
function vectorial_system(N, nz; seed = 1)
    rng = Xoshiro(seed)
    ds = (0.07, 0.07)
    E0 = cu(fill(one(Complex{T}), N, N))
    O = zero(E0)
    m = VectorialMediumModes(E0, ds, λ, T(1.33^2))
    u0 = VectorialField(cat(E0, O; dims = 3), cat(O, E0; dims = 3), ds, λ, m)
    ε = T.((1.33 .+ 0.04 .* rand(rng, N, N, nz)) .^ 2)
    p = VectorialBPM(u0, nz * 0.02, ε, Complex{T}(1.33 + 0.02im)^2; strang = true)
    BidirectionalSystem(VectorialSource(u0, m), VectorialSource(zero(u0), m), p)
end

function solve(s, make; graph)
    solver = make(s)
    out = propagate(s, solver; rtol = T(1e-5), itmax = 300, graph)
    CUDA.synchronize()
    out, solver.workspace.stats.niter
end

@testset "CUDA graphs" begin
    solvers = ["BiCGSTAB" => BicgstabSolver,
               "GMRES-DR" => s -> GmresDRSolver(s; memory = 20, deflation = 10)]
    for (name, make) in solvers
        @testset "$name: fixed point" begin
            out1, n1 = solve(vectorial_system(64, 40), make; graph = false)
            out2, n2 = solve(vectorial_system(64, 40), make; graph = true)
            @test n1 == n2
            @test relerr(Array(out2.transmitted.Ex), Array(out1.transmitted.Ex)) < 1e-5
            @test relerr(Array(out2.reflected.Ex), Array(out1.reflected.Ex)) < 1e-5
        end
    end

    @testset "gradient (adjoint solve), scalar BPM" begin
        N, nz = 64, 40
        rng = Xoshiro(2)
        W = cu(rand(rng, T, N, N))
        n = T.(1.33 .+ 0.04 .* rand(rng, N, N, nz))
        function grad(graph)
            u0 = ScalarWaveField(cu(fill(one(Complex{T}), N, N)), (0.07, 0.07), λ, T(1.33))
            p = ScalarWaveBPM(u0, nz * 0.02, n, Complex{T}(1.33 + 0.02im); trainable = true)
            s = BidirectionalSystem(ScalarWaveSource(u0, T(1.33)),
                                    ScalarWaveSource(zero(u0), T(1.33)), p)
            solver = BicgstabSolver(s)
            loss(s) = sum(abs2, W .* propagate(s, solver; rtol = T(1e-5), itmax = 300,
                                               graph).reflected.E)
            Array(Zygote.gradient(loss, s)[1].components[2].n_xyz)
        end
        g1, g2 = grad(false), grad(true)
        @test relerr(g2, g1) < 1e-4
    end
end

# Times of a solve with and without the graph, after a first solve of each for the
# compilation (and the recording of its graph)
let make = s -> GmresDRSolver(s; memory = 20, deflation = 10)
    for (N, nz) in ((64, 40), (192, 150))
        times = map((false, true)) do graph
            solve(vectorial_system(N, nz), make; graph)
            s = vectorial_system(N, nz)
            t0 = time()
            _, products = solve(s, make; graph)
            time() - t0, products
        end
        println("N = $N, nz = $nz: without graph $(round(times[1][1]; digits = 3)) s " *
                "($(times[1][2]) products), with graph $(round(times[2][1]; digits = 3)) s " *
                "($(times[2][2]) products)")
    end
end
