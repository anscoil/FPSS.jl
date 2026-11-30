# Small cases run by FluxOptics (once, test/make_reference.jl) and by FPSS (test/reference.jl):
# the two must agree to rounding. P is the package module (FluxOptics or FPSS); only the
# API common to both is used.

const REF_N = 32
const REF_λ = 0.77
const REF_DS = (0.1, 0.1)

function ref_plane_wave(P, m, n)
    x = (0:(REF_N - 1)) .* REF_DS[1]
    E = [cis(2π * m * xi / (REF_N * REF_DS[1])) for xi in x, _ in 1:REF_N]
    P.ScalarWaveField(ComplexF64.(E), REF_DS, REF_λ, n)
end

# Smooth random index: a few Fourier orders around n
function ref_index(rng, n, δn, nz)
    x = range(0, 2π; length = REF_N + 1)[1:REF_N]
    a = randn(rng, 3, 3, nz)
    [n + δn * sum(a[i, j, k] * cos(i * xi + j * yj) for i in 1:3, j in 1:3) / 9
     for xi in x, yj in x, k in 1:nz]
end

function ref_run(P, s; solver = :gmres)
    out = if solver === :gmres
        P.propagate(s, P.GmresSolver(s); rtol = 1e-12)
    else
        P.fp_solve!(s; itmax = 30)
        P.propagate(s, nothing)
    end
    (; tE = copy(out.transmitted.E), tdzE = copy(out.transmitted.dzE),
     rE = copy(out.reflected.E), rdzE = copy(out.reflected.dzE))
end

function scalar_reference_cases(P, Random)
    rng = Random.Xoshiro(20261126)
    nm, nz, d = 1.33, 12, 1.2
    n = ref_index(rng, 1.36, 0.04, nz)
    u0 = ref_plane_wave(P, 1, nm)
    system(layers...) = P.BidirectionalSystem(P.ScalarWaveSource(u0, nm),
                                              P.ScalarWaveSource(zero(u0), nm), layers...)
    k = 2π / REF_λ * nm
    kx = 2π / (REF_N * REF_DS[1])
    # Background of the absorber: the incident plane wave, its pattern in real space
    xs = (0:(REF_N - 1)) .* REF_DS[1]
    bg = [(; E = ComplexF64[cis(kx * xi) for xi in xs, _ in 1:REF_N], kz = sqrt(k^2 - kx^2))]
    alpha = [max(0, abs(xi - REF_N * REF_DS[1] / 2) - 1.0) * 4 for xi in xs, _ in 1:REF_N]
    n0 = nm + 0.02im
    Dict(
        "bpm" => ref_run(P, system(P.ScalarWaveBPM(u0, d, n, n0; strang = false))),
        "bpm_strang" => ref_run(P, system(P.ScalarWaveBPM(u0, d, n, n0; strang = true))),
        "bpm_stateless" =>
            ref_run(P, system(P.ScalarWaveBPM(u0, d, n, nm; stateful = false))),
        "bpm_kmax" => ref_run(P, system(P.ScalarWaveBPM(u0, d, n, n0; kmax = 0.9k,
                                                            strang = false))),
        "bpm_absorber" => ref_run(P, system(P.ScalarWaveBPM(u0, d, n, n0; strang = true,
                                                            absorber = (; alpha,
                                                                        background = bg)))),
        "chain" => ref_run(P, P.BidirectionalSystem(
            P.ScalarWaveSource(u0, nm), P.ScalarWaveSource(zero(u0), 1.5),
            P.ScalarWavePropagator(u0, 0.4, 1.0),
            P.ScalarWaveBPM(u0, d, n, n0; strang = true),
            P.ScalarWavePropagator(u0, 0.3, 1.45; stateful = false))),
        "neumann" => ref_run(P, system(P.ScalarWaveBPM(u0, d, n, n0; strang = false));
                             solver = :neumann),
    )
end

function ref_vectorial_wave(P, m, ε)
    x = (0:(REF_N - 1)) .* REF_DS[1]
    E = ComplexF64[cis(2π * m * xi / (REF_N * REF_DS[1])) for xi in x, _ in 1:REF_N]
    (P.VectorialField(E, 0.6im .* E, REF_DS, REF_λ, ε), E)
end

function ref_vectorial_run(P, s; solver = :gmres)
    out = if solver === :gmres
        P.propagate(s, P.GmresSolver(s); rtol = 1e-12)
    else
        P.fp_solve!(s; itmax = 30)
        P.propagate(s, nothing)
    end
    t, r = out.transmitted, out.reflected
    (; tEx = copy(t.Ex), tEy = copy(t.Ey), tHx = copy(t.Hx), tHy = copy(t.Hy),
     rEx = copy(r.Ex), rEy = copy(r.Ey), rHx = copy(r.Hx), rHy = copy(r.Hy))
end

function vectorial_reference_cases(P, Random)
    rng = Random.Xoshiro(20261127)
    εm, nz, d = 1.33^2, 12, 1.2
    ε = ref_index(rng, 1.36, 0.04, nz) .^ 2
    εt = [P.ZDecEpsilon(e, 0.02, 0.02, 0.97 * e, 1.02 * e) for e in ε]
    u0, E = ref_vectorial_wave(P, 1, εm)
    system(layers...) = P.BidirectionalSystem(P.VectorialSource(u0, εm),
                                              P.VectorialSource(zero(u0), εm), layers...)
    run(layer; kw...) = ref_vectorial_run(P, system(layer); kw...)
    k = 2π / REF_λ * sqrt(εm)
    kx = 2π / (REF_N * REF_DS[1])
    # Background of the absorber: the incident plane wave in real space (one order)
    c(a) = a[2, 1] / REF_N^2
    bg = [(; Ex = E, Ey = 0.6im .* E, Hx = c(u0.Hx) .* E, Hy = c(u0.Hy) .* E,
           kz = sqrt(k^2 - kx^2))]
    xs = (0:(REF_N - 1)) .* REF_DS[1]
    alpha = [max(0, abs(xi - REF_N * REF_DS[1] / 2) - 1.0) * 4 for xi in xs, _ in 1:REF_N]
    ε0 = (1.33 + 0.02im)^2
    Dict(
        "vbpm" => run(P.VectorialBPM(u0, d, ε, ε0; strang = false)),
        "vbpm_symmetric" => run(P.VectorialBPM(u0, d, ε, ε0; symmetric = true,
                                                   strang = false)),
        "vbpm_strang" => run(P.VectorialBPM(u0, d, ε, ε0; strang = true)),
        "vbpm_step" => run(P.VectorialBPM(u0, d, ε, ε0; step = 3, strang = false)),
        "vbpm_interaction" =>
            run(P.VectorialBPM(u0, d, ε, ε0; step = 3, interaction = true)),
        "vbpm_kmax" => run(P.VectorialBPM(u0, d, ε, ε0; symmetric = true, kmax = 0.9k,
                                              strang = false)),
        "vbpm_absorber" => run(P.VectorialBPM(u0, d, ε, ε0; strang = true,
                                              absorber = (; alpha, background = bg))),
        "vbpm_tensor" => run(P.VectorialBPM(u0, d, εt, ε0; symmetric = true,
                                                strang = false)),
        "vchain" => ref_vectorial_run(P, P.BidirectionalSystem(
            P.VectorialSource(u0, εm), P.VectorialSource(zero(u0), 2.25),
            P.VectorialPropagator(u0, 0.4, 1.0),
            P.VectorialBPM(u0, d, ε, ε0; strang = true),
            P.VectorialPropagator(u0, 0.3, 2.1; stateful = false))),
        "vneumann" => run(P.VectorialBPM(u0, d, ε, ε0; symmetric = true, strang = false);
                          solver = :neumann),
    )
end

# Unidirectional BPM (AS_BPM of FluxOptics, ASBPM through a system in FPSS), with the
# obliquity weight, and the double pass on a mirror (rMSBP): fields in real space
function uni_reference_cases(P, Random)
    rng = Random.Xoshiro(20261128)
    nm, nz, d = 1.33, 12, 1.2
    dn = ref_index(rng, 1.36, 0.04, nz) .- nm
    x = (0:(REF_N - 1)) .* REF_DS[1]
    E = ComplexF64[cis(2π * xi / (REF_N * REF_DS[1])) for xi in x, _ in 1:REF_N]
    kx, k = 2π / (REF_N * REF_DS[1]), 2π / REF_λ * nm
    obliquity = 1 / sqrt(1 - (kx / k)^2)
    if nameof(P) === :FluxOptics
        function bpm(dn)
            local v = P.ScalarField(copy(E), REF_DS, REF_λ)
            P.propagate!(v, P.AS_BPM(v, d, nm, dn))
            copy(v.electric)
        end
        u = P.ScalarField(copy(E), REF_DS, REF_λ)
        P.propagate!(u, P.AS_BPM(u, d, nm, dn))
        u.electric .*= -1
        P.propagate!(u, P.AS_BPM(u, d, nm, reverse(dn; dims = 3)))
        Dict("bpm" => (; E = bpm(dn)), "bpm_obliquity" => (; E = bpm(dn .* obliquity)),
             "rmsbp" => (; E = copy(u.electric)))
    else
        u0 = P.ScalarField(E, REF_DS, REF_λ)
        function transmitted(p)
            local t = P.BidirectionalSystem(P.ScalarSource(u0), p)
            P.electric_field(P.propagate(t, nothing).transmitted)
        end
        s = P.BidirectionalSystem(P.ScalarSource(u0), P.ASBPM(u0, d, dn, nm), P.Mirror(u0))
        Dict("bpm" => (; E = transmitted(P.ASBPM(u0, d, dn, nm))),
             "bpm_obliquity" => (; E = transmitted(P.ASBPM(u0, d, dn, nm; obliquity))),
             "rmsbp" => (; E = P.electric_field(P.propagate(s, nothing).reflected)))
    end
end
