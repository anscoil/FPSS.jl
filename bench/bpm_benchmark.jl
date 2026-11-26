# Timings of the unidirectional BPM of FPSS (ASBPM through the system, and by hand)
# against AS_BPM of FluxOptics: forward propagation, double pass on a mirror (rMSBP),
# gradient with respect to the index contrast. Single precision, CPU and GPU.
#
# Environment (once, from the root of FPSS):
#     julia --project=bench -e 'using Pkg; Pkg.develop(path = "."); Pkg.develop(path = "/path/to/FluxOptics.jl"); Pkg.add(["Zygote", "CUDA"])'
# Run:
#     julia --project=bench bench/bpm_benchmark.jl          # CPU
#     julia --project=bench bench/bpm_benchmark.jl gpu      # GPU (CUDA)
import FluxOptics as FO
import FPSS
using Zygote
using LinearAlgebra
using Printf

const GPU = "gpu" in ARGS
if GPU
    using CUDA
    device(x) = cu(x)
    sync() = CUDA.synchronize()
else
    device(x) = x
    sync() = nothing
end

# Best of n runs after one warm-up, in seconds
function timing(f; n = 5)
    f()
    sync()
    minimum(1:n) do _
        GC.gc(false)
        t = time_ns()
        f()
        sync()
        (time_ns() - t) / 1e9
    end
end

function run_case(N, nz; λ = 0.5, ds = (0.1, 0.1), L = 10.0, n0 = 1.33, m = 3)
    x = (0:(N - 1)) .* ds[1]
    E = ComplexF32[cis(2π * m * xi / (N * ds[1])) for xi in x, _ in 1:N]
    dn = Float32.(0.03 .* rand(N, N, nz))
    rows = Tuple{String, Float64, Float64}[]

    # FluxOptics
    u_fo = device(FO.ScalarField(copy(E), ds, λ))
    bpm_fo = FO.AS_BPM(u_fo, L, n0, dn)
    back_fo = FO.AS_BPM(u_fo, L, n0, reverse(dn; dims = 3))
    fwd_fo() = FO.propagate!(copy(u_fo), bpm_fo)
    function rmsbp_fo()
        local v = FO.propagate!(copy(u_fo), bpm_fo)
        v.electric .*= -1
        FO.propagate!(v, back_fo)
    end
    train_fo = FO.AS_BPM(u_fo, L, n0, dn; use_cache = false, trainable = true,
                         buffered = true)
    system_fo = FO.ScalarSource(u_fo) |> train_fo
    grad_fo() = Zygote.gradient(m -> sum(abs2, m().out.electric), system_fo)

    # FPSS
    u = device(FPSS.ScalarField(E, ds, λ))
    bpm = FPSS.ASBPM(u, L, dn, n0)
    s = FPSS.BidirectionalSystem(FPSS.ScalarSource(u), bpm)
    s_mirror = FPSS.BidirectionalSystem(FPSS.ScalarSource(u), bpm, FPSS.Mirror(u))
    fwd() = FPSS.propagate(s, nothing)
    fwd_hand() = FPSS.propagate!(copy(u), nothing, bpm, FPSS.Forward())
    rmsbp() = FPSS.propagate(s_mirror, nothing; itmax = 0)    # one round trip
    function rmsbp_hand()
        local v = FPSS.propagate!(copy(u), nothing, bpm, FPSS.Forward())
        v.E .*= -1
        FPSS.propagate!(v, nothing, bpm, FPSS.Backward())
    end
    train = FPSS.ASBPM(u, L, dn, n0; trainable = true)
    s_train = FPSS.BidirectionalSystem(FPSS.ScalarSource(u), train)
    grad() = Zygote.gradient(s -> sum(abs2, FPSS.propagate(s, nothing).transmitted.E),
                             s_train)

    # Same fields (real space), to compare like with like
    a = Array(FPSS.electric_field(fwd().transmitted))
    b = Array(fwd_fo().electric)
    @printf("N = %d, nz = %d: |FPSS - FluxOptics| / |FluxOptics| = %.1e (forward)\n",
            N, nz, norm(a - b) / norm(b))
    a = Array(FPSS.electric_field(rmsbp().reflected))
    b = Array(rmsbp_fo().electric)
    @printf("                  %.1e (rMSBP)\n", norm(a - b) / norm(b))

    t_fo = timing(fwd_fo)
    push!(rows, ("forward, system", t_fo, timing(fwd)))
    push!(rows, ("forward, by hand", t_fo, timing(fwd_hand)))
    t_fo = timing(rmsbp_fo)
    push!(rows, ("rMSBP, system", t_fo, timing(rmsbp)))
    push!(rows, ("rMSBP, by hand", t_fo, timing(rmsbp_hand)))
    push!(rows, ("gradient, system", timing(grad_fo; n = 3), timing(grad; n = 3)))
    for (name, t1, t2) in rows
        @printf("  %-18s FluxOptics %8.2f ms   FPSS %8.2f ms   ratio %.2f\n", name,
                1e3 * t1, 1e3 * t2, t2 / t1)
    end
end

println(GPU ? "GPU" : "CPU, $(Threads.nthreads()) threads")
for (N, nz) in (GPU ? ((256, 100), (512, 200)) : ((128, 50), (256, 100)))
    run_case(N, nz)
end
