# Pillar unit cells of the paper (notebook 04): geometry, permittivity, systems of FPSS
# and their solution over angles and polarizations. No figures here (see notebook.jl).
#
# The cell is square, of side a, with the pillar at its center; the pillar turns by θ in
# the fixed cell, and the light comes from the substrate at normal incidence. The output
# is the zero-order Jones matrix of the transmission, T[out, in], normalized in power
# (|T_ij|² is a fraction of the incident power), and that of the reflection, R.

using LinearAlgebra
using Printf
using TOML
include(joinpath(@__DIR__, "..", "shapes.jl"))

const PILLARS = TOML.parsefile(joinpath(@__DIR__, "pillars.toml"))

"""
    pillar(name)

Structure :straight or :scalloped of pillars.toml, as a NamedTuple; `scallop` is nothing
for the straight pillar, (; depth, period, offset) for the scalloped one.
"""
function pillar(name::Symbol)
    s = PILLARS[string(name)]
    scallop = haskey(s, "depth") ? (; depth = s["depth"], period = s["period"],
                                    offset = s["offset"]) : nothing
    (; name, a = s["a"], Dx = s["Dx"], Dy = s["Dy"], h = s["h"], n_post = s["n_post"],
     n_sub = s["n_sub"], n_air = s["n_air"], lam = s["lam"], scallop)
end

"""
    paper_reference(keys...)

Jones matrices T[k, out, in] of the paper (FMMAX, see pillars.toml) for keys such as
"straight_0" and "straight_45", and their uncertainty.
"""
function paper_reference(keys...)
    r = PILLARS["reference"]
    T = [complex(r[key][2i + o - 2]...) for key in keys, o in 1:2, i in 1:2]
    T, r[first(split(first(keys), "_")) * "_uncertainty"]
end

"""
    store_reference!(key, T; comment = nothing)

Store the Jones matrix T[out, in] under `key` at the end of the table [reference] of
pillars.toml, in the format of the other entries (column by column, [re, im]), preceded
by the line of `comment` if given, and in PILLARS for the current session. The rest of
the file, comments included, is kept as it is.
"""
function store_reference!(key, T; comment = nothing)
    path = joinpath(@__DIR__, "pillars.toml")
    lines = readlines(path)
    head = findfirst(l -> strip(l) == "[reference]", lines)
    stop = something(findnext(l -> startswith(strip(l), "["), lines, head + 1),
                     length(lines) + 1)
    while stop - 1 > head && isempty(strip(lines[stop - 1]))
        stop -= 1
    end
    entry = [[real(T[o, i]), imag(T[o, i])] for i in 1:2 for o in 1:2]
    added = isnothing(comment) ? String[] : ["# " * comment]
    push!(added, "$key = [" * join((@sprintf("[%.10f, %.10f]", e...) for e in entry), ", ") *
                 "]")
    write(path, join(vcat(lines[1:stop - 1], added, lines[stop:end]), '\n') * '\n')
    PILLARS["reference"][key] = entry
    println("pillars.toml: $key stored")
end

"""
Indentation of the sidewall at height z (µm): circular arcs of sagitta depth between
cusps at offset + k·period (Bosch scallops).
"""
function scallop_indent(z, sc)
    u = mod(z - sc.offset, sc.period) - sc.period / 2
    R = (sc.period^2 / 4 + sc.depth^2) / (2sc.depth)
    sqrt(R^2 - u^2) - (R - sc.depth)
end

"""Shrinkage of both diameters at height z: twice the indentation of the scallops."""
shrink(p, z) = isnothing(p.scallop) ? 0.0 : 2scallop_indent(z, p.scallop)

# ## Numerics

"""
    pillar_numerics(p; Nx, nz = from the stiffness condition, smoothing = :kottke,
                    T = Float32, rtol = 1e-4, memory = 80, deflation = 40, itmax = 1000)

Numerics of a run: Nx × Nx pixels, nz slices over the height (by default the smallest
count for which the stiffness value of the paper is at most 0.6), smoothing of the cut
pixels (:kottke, the anisotropic effective permittivity with the curvature correction;
:staircase, the material at the pixel center), precision, tolerance and memory of
GMRES-DR. The reference index and the storage step come from pillars.toml.
"""
function pillar_numerics(p; Nx, nz = nothing, smoothing = :kottke, T = Float32,
                         rtol = 1e-4, memory = 80, deflation = 40, itmax = 1000)
    n = PILLARS["numerics"]
    n0 = complex(n["n0"]...)
    nz = something(nz, ceil(Int, stiffness(p, Nx, 1, n0) / n["stiffness"]))
    (; Nx, nz, smoothing, T, rtol, memory, deflation, itmax, n0, step = n["step"])
end

"""
Stiffness value of the paper, κmax·Δz·max|ε − εg|/√(ε·εg), κmax = π·√2/Δx for square
pixels, εg = Re(n0)², over the air and the pillar.
"""
function stiffness(p, Nx, nz, n0)
    εg = real(n0)^2
    contrast = maximum(e -> abs(e - εg) / sqrt(e * εg), (p.n_air^2, p.n_post^2))
    π * sqrt(2) * Nx / p.a * (p.h / nz) * contrast
end

# ## Permittivity

"""
    pillar_section(p, num, θ, δ)

Permittivity of the Nx × Nx pixels of a cross-section of the pillar, rotated by θ, both
diameters shrunk by δ: Kottke's effective tensor (num.smoothing = :kottke) or the
staircase (:staircase), painted with the elliptic posts of shapes.jl (ZDecEpsilon).
"""
function pillar_section(p, num, θ, δ)
    dx = p.a / num.Nx
    xs = range(dx / 2; step = dx, length = num.Nx)
    shape = elliptic_posts([p.a / 2 p.a / 2 p.Dx p.Dy 0.0], (p.a, p.a), (dx, dx);
                           shrink = δ, rotation = θ)
    method = num.smoothing === :kottke ? PlanarFill(curvature = true) : Supersample(1)
    sm = paint!(SmoothingMap(p.n_air^2, (num.Nx, num.Nx)), shape, p.n_post^2, (xs, xs);
                method)
    smoothed_permittivity(sm)
end

"""
Permittivity of the slices, Nx × Nx × nz: the cross-section at mid-height of each slice
(sections of equal shrinkage computed once).
"""
function pillar_eps(p, num, θ)
    sections = Dict{Float64, Any}()
    zs = ((1:(num.nz)) .- 0.5) .* (p.h / num.nz)
    cat((get!(() -> pillar_section(p, num, θ, shrink(p, z)), sections,
              round(shrink(p, z); digits = 12)) for z in zs)...; dims = 3)
end

# ## Systems and solution

"""Storage step of a layer of nz slices: at most `step`, and at least four stored
planes for the cubic interpolation."""
storage_step(nz, step) = nz < 4 ? 1 : clamp(step, 1, cld(nz - 1, 2) - 1)

"""
    pillar_system(p, num, θ, pol; device = identity)

The system of the pillar rotated by θ for one input polarization (:x or :y): the
incident field in the substrate, one VectorialBPM over the height (symmetric splitting),
the air above.
"""
function pillar_system(p, num, θ, pol; device = identity)
    ds = (p.a / num.Nx, p.a / num.Nx)
    E0 = device(ones(Complex{num.T}, num.Nx, num.Nx))
    m_in = VectorialMediumModes(E0, ds, p.lam, p.n_sub^2)
    m_out = VectorialMediumModes(E0, ds, p.lam, p.n_air^2)
    u0 = VectorialField(E0, pol === :x ? (1, 0) : (0, 1), ds, p.lam, m_in)
    normalize_power!(u0, p.n_sub^2)               # unit incident power
    bpm = VectorialBPM(u0, p.h, pillar_eps(p, num, θ), num.n0^2;
                       step = storage_step(num.nz, num.step), strang = true)
    BidirectionalSystem(VectorialSource(u0, m_in), VectorialSource(zero(u0), m_out), bpm)
end

"""Zero diffraction order of a field component (stored in Fourier space)."""
order0(a) = only(Array(a[1:1, 1:1]))

# FFTW planning is not thread safe: the systems are built one at a time. A semaphore
# rather than a lock: a task holding a lock runs no finalizer, so that the garbage
# collection by which CUDA.jl retries a failed allocation could not free memory.
const BUILD = Base.Semaphore(1)

"""
    solve_pillar(p, num, θ, pol; device)

One solve, for the input polarization pol: the columns t = (Txp, Typ) and r of the
Jones matrices, the total transmitted and reflected powers, the iterations of GMRES-DR,
its convergence and the time (build of the system included).
"""
function solve_pillar(p, num, θ, pol; device = identity)
    t = @elapsed begin
        system = Base.acquire(() -> pillar_system(p, num, θ, pol; device), BUILD)
        solver = GmresDRSolver(system; memory = num.memory, deflation = num.deflation)
        uf = propagate(system, solver; itmax = num.itmax, rtol = num.T(num.rtol))
        m_in, m_out = system.s_in.medium, system.s_out.medium
        t_fwd, _ = split_field(uf.transmitted, m_out)
        _, r_bwd = split_field(uf.reflected, m_in)
        u0 = system.s_in.u0
        E_in = order0(pol === :x ? u0.Ex : u0.Ey)
        scale = sqrt(p.n_air / p.n_sub) / E_in
        tj = scale .* (order0(t_fwd.Ex), order0(t_fwd.Ey))
        rj = (order0(r_bwd.Ex), order0(r_bwd.Ey)) ./ E_in
        T_tot = only(collect(power(uf.transmitted, m_out)[1]))
        R_tot = only(collect(power(uf.reflected, m_in)[2]))
        ws = solver.workspace
        niter = hasproperty(ws, :element_niter) ? only(ws.element_niter) : ws.stats.niter
        solved = hasproperty(ws, :converged) ? only(ws.converged) : ws.stats.solved
    end
    (; t = tj, r = rj, T_tot, R_tot, niter, solved, time = t)
end

"""
    solve_angles(p, num, thetas; device = identity, ntasks = Threads.nthreads())

Jones matrices T[k, out, in] and R[k, out, in] for the angles `thetas` (radians), with
the powers, iterations and times of each solve (k, input). The solves run at most
`ntasks` at a time (the compilation is done before, by `warm_up`); wall is the total
time.
"""
function solve_angles(p, num, thetas; device = identity, ntasks = Threads.nthreads())
    n = length(thetas)
    out = Matrix{Any}(undef, n, 2)
    tasks = vec(collect(Iterators.product(1:n, 1:2)))
    run!((k, j)) = (out[k, j] = solve_pillar(p, num, thetas[k], (:x, :y)[j]; device))
    wall = @elapsed begin
        queue = Channel{eltype(tasks)}(length(tasks))
        foreach(t -> put!(queue, t), tasks)
        close(queue)
        @sync for _ in 1:ntasks
            Threads.@spawn for task in queue
                run!(task)
            end
        end
    end
    T = [out[k, j].t[i] for k in 1:n, i in 1:2, j in 1:2]
    R = [out[k, j].r[i] for k in 1:n, i in 1:2, j in 1:2]
    field(f) = [getproperty(out[k, j], f) for k in 1:n, j in 1:2]
    all(field(:solved)) ||
        @warn "$(count(!, field(:solved))) solves did not converge in $(num.itmax) " *
              "iterations"
    (; thetas = collect(thetas), T, R, T_tot = field(:T_tot), R_tot = field(:R_tot),
     niter = field(:niter), solved = field(:solved), time = field(:time), wall)
end

const WARM = Ref(false)

"""
Compile the solves once per session, with a small problem (12 pixels, 16 slices), so
that the compilation stays out of the times of the first computation; free afterwards.
"""
function warm_up(p; device = identity)
    WARM[] && return
    solve_angles(p, pillar_numerics(p; Nx = 12, nz = 16), [0.0]; device, ntasks = 1)
    WARM[] = true
    nothing
end

# ## Comparison

"""Jones matrix of the element rotated by θ: Rot(θ)·T0·Rot(−θ)."""
function rotate_jones(T0, θ)
    s, c = sincos(θ)
    Rot = [c -s; s c]
    Rot * T0 * transpose(Rot)
end

"""Largest modulus of the difference of two sets of Jones matrices."""
jones_error(T, T_ref) = maximum(abs, T .- T_ref)

"""Error of the Jones matrix at the angle of index k, T[k, :, :], against T_ref[k, :, :]."""
angle_error(T, T_ref, k) = jones_error(T[k:k, :, :], T_ref[k:k, :, :])

"""
Time per angle of a run of FPSS: the times of the solves at the angle of index k (both
polarizations) divided by the number of threads, that is, the time per angle when every
thread is busy, as with the 19 angles of the rotation.
"""
angle_time(res, k) = sum(res.time[k, :]) / Threads.nthreads()

"""Retardance arg(Txx/Tyy) at the first angle, in units of π."""
retardance(T::AbstractArray{<:Number, 3}) = angle(T[1, 1, 1] / T[1, 2, 2]) / π
retardance(T::AbstractMatrix) = angle(T[1, 1] / T[2, 2]) / π
