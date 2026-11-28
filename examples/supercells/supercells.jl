# Supercells of scalloped pillars (notebook 05): layouts, permittivity and systems of
# FPSS, the local Jones matrices fitted on the propagating orders, the deviation from the
# locally periodic approximation and the diffraction efficiencies. After common.jl and
# pillars/pillars.jl (pillar, shrink, storage_step, order0, solve_angles).
#
# A supercell holds m × m copies of the cell of side a, copy k = (j - 1)·m + i (x
# fastest) at the center ((i - 1/2)·a, (j - 1/2)·a), its pillar turned by the angle of
# the copy. The transmitted orders are kept as T_field[p, q, out, in], in the FFT layout
# of the grid and normalized like the Jones matrices: T_field[1, 1, :, :] is the zero
# order T of the supercell.

using FFTW
using JSON
using LinearAlgebra
using Printf
using TOML

const SUPERCELLS = TOML.parsefile(joinpath(@__DIR__, "supercells.toml"))
const STORED = joinpath(@__DIR__, "stored")

# ---------------------------------------------------------------------------------------
# Layouts
# ---------------------------------------------------------------------------------------

"""Number of angles of the set: k·180°/n, k = 0 .. n - 1."""
n_angles() = SUPERCELLS["layouts"]["n_angles"]

"""The angle set of the unit cells (radians)."""
angle_set() = π .* (0:(n_angles() - 1)) ./ n_angles()

"""
    layout_index(layout, m)

Index of the angle of each copy of an m × m supercell, copy k = (j - 1)·m + i:
(i + j - 2) mod m for :diagonal (angle set k·180°/m); the indices of supercells.toml for
:random (m = 10, angle set k·180°/10); for :random_<d> (d = 1, 2, ...), draw d of
uniform random indices in the set k·180°/10, for any m (random_draw).
"""
function layout_index(layout::Symbol, m)
    name = string(layout)
    if layout === :diagonal
        vec([mod(i + j - 2, m) for i in 1:m, j in 1:m])
    elseif layout === :random
        m == 10 || throw(ArgumentError("the random layout has 10 × 10 copies"))
        Int.(SUPERCELLS["layouts"]["random_index"])
    elseif startswith(name, "random_")
        random_draw(m, parse(Int, name[8:end]))
    else
        throw(ArgumentError("unknown layout $layout"))
    end
end

"""Random layouts other than that of supercells.toml: draw d of m² indices in
0 .. n_angles() - 1, from a splitmix64 sequence seeded by (m, d), so that the layouts do
not depend on the random generator of the Julia version."""
function random_draw(m, d)
    state = UInt64(2026) * 0x9e3779b97f4a7c15 + UInt64(1000m + d)
    map(1:(m * m)) do _
        state += 0x9e3779b97f4a7c15
        z = state
        z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
        z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
        Int(mod(z ⊻ (z >> 31), UInt64(n_angles())))
    end
end

"""True for the random layouts (angle set k·180°/10 whatever m)."""
is_random(layout::Symbol) = startswith(string(layout), "random")

"""Angles of the copies (radians)."""
function copy_angles(layout::Symbol, m)
    n = is_random(layout) ? n_angles() : m
    π .* layout_index(layout, m) ./ n
end

# ---------------------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------------------

"""
    supercell_numerics(; Nx_cell = 30, im = Im(n0) of supercells.toml, rtol, memory,
                       deflation, storage = Complex{Float16}, T = Float32, itmax)

Settings of FPSS for the supercells: Nx_cell pixels per cell and per side (Nx, so that
the unit cells use the same settings), the slices and storage step of the table nz_step
for this resolution, the reference index Re(n0) + i·im, GMRES-DR(memory, deflation)
with its basis stored in `storage`.
"""
function supercell_numerics(; Nx_cell = 30, im = SUPERCELLS["fpss"]["im_n0"],
                            rtol = SUPERCELLS["fpss"]["rtol"],
                            memory = SUPERCELLS["fpss"]["memory"],
                            deflation = SUPERCELLS["fpss"]["deflation"],
                            storage = Complex{Float16}, T = Float32,
                            itmax = SUPERCELLS["fpss"]["itmax"])
    f = SUPERCELLS["fpss"]
    row = findfirst(r -> r[1] == Nx_cell, f["nz_step"])
    isnothing(row) && throw(ArgumentError("no slices for $Nx_cell pixels per cell"))
    _, nz, step = f["nz_step"][row]
    (; Nx = Nx_cell, nz, step, n0 = complex(f["re_n0"], im), rtol, memory, deflation,
     storage, T, itmax, smoothing = :kottke)
end

"""Settings of the unit cells: those of the supercells, with GMRES-DR(40, 20) in single
precision (solve_angles of pillars.jl, on the CPU)."""
function unit_numerics(; Nx_cell = 30, im = SUPERCELLS["fpss"]["im_n0"])
    f = SUPERCELLS["fpss"]
    merge(supercell_numerics(; Nx_cell, im),
          (; memory = f["unit_memory"], deflation = f["unit_deflation"], storage = nothing,
           itmax = 1000))
end

# ---------------------------------------------------------------------------------------
# Permittivity and systems
# ---------------------------------------------------------------------------------------

"""
    supercell_eps(p, num, m, θs)

Permittivity of the slices of an m × m supercell of the pillar p, the pillar of copy k
turned by θs[k]: Kottke's effective tensor, the cross-section at mid-height of each slice
(sections of equal shrinkage computed once), (m·Nx) × (m·Nx) × nz.
"""
function supercell_eps(p, num, m, θs)
    a, N = p.a, m * num.Nx
    dx = a / num.Nx
    xs = range(dx / 2; step = dx, length = N)
    posts = reduce(vcat, [[(i - 0.5) * a (j - 0.5) * a p.Dx p.Dy θs[(j - 1) * m + i]]
                          for j in 1:m for i in 1:m])
    function section(δ)
        shape = elliptic_posts(posts, (m * a, m * a), (dx, dx); shrink = δ)
        sm = paint!(SmoothingMap(p.n_air^2, (N, N)), shape, p.n_post^2, (xs, xs);
                    method = PlanarFill(curvature = true))
        smoothed_permittivity(sm)
    end
    sections = Dict{Float64, Any}()
    zs = ((1:(num.nz)) .- 0.5) .* (p.h / num.nz)
    cat((get!(() -> section(shrink(p, z)), sections, round(shrink(p, z); digits = 12))
         for z in zs)...; dims = 3)
end

"""The system of a supercell of side m cells, permittivity eps, for one input polarization
(:x or :y): as pillar_system of pillars.jl."""
function supercell_system(p, num, m, eps, pol; device = identity)
    N = m * num.Nx
    ds = (p.a / num.Nx, p.a / num.Nx)
    E0 = device(ones(Complex{num.T}, N, N))
    m_in = VectorialMediumModes(E0, ds, p.lam, p.n_sub^2)
    m_out = VectorialMediumModes(E0, ds, p.lam, p.n_air^2)
    u0 = VectorialField(E0, pol === :x ? (1, 0) : (0, 1), ds, p.lam, m_in)
    normalize_power!(u0, p.n_sub^2)               # unit incident power
    bpm = VectorialBPM(u0, p.h, eps, num.n0^2; step = storage_step(num.nz, num.step),
                       strang = true)
    BidirectionalSystem(VectorialSource(u0, m_in), VectorialSource(zero(u0), m_out), bpm)
end

"""
    solve_supercell(p, num, layout, m; device = identity, graph = false,
                    release = () -> nothing, gpu_memory = () -> NaN)

The two input polarizations of the supercell, one after the other: the transmitted orders
T_field, the zero order T, the total powers, the products of GMRES-DR, its convergence
and its residual estimates at each product (history), the time of each solve (t_pol,
system built and solved, compilation excluded if done before; t_solve their sum), and
the device memory in use after each solve (`gpu_memory`, e.g. from CUDA). `release`
frees the device memory between the solves (e.g. CUDA.reclaim). With graph = true, the
products replay a CUDA graph of the round trip.
"""
function solve_supercell(p, num, layout, m; device = identity, graph = false,
                         release = () -> nothing, gpu_memory = () -> NaN)
    θs = copy_angles(layout, m)
    t_eps = @elapsed eps = supercell_eps(p, num, m, θs)
    N = m * num.Nx
    T_field = zeros(ComplexF64, N, N, 2, 2)
    T_tot, R_tot, times, memory = zeros(2), zeros(2), zeros(2), zeros(2)
    products, solved = zeros(Int, 2), falses(2)
    history = [Float64[], Float64[]]
    # Untimed: two products on this grid, so that what its first solve sets up once (FFT
    # plans, kernels, CUDA graph) is not counted in the time; up to 50 s in a long session.
    # In a function of its own, so that its system and solver are freed before the solves
    warm_up_grid(p, num, m, eps; device, graph)
    for (j, pol) in enumerate((:x, :y))
        GC.gc(true)
        release()
        times[j] = @elapsed begin
            system = supercell_system(p, num, m, eps, pol; device)
            solver = GmresDRSolver(system; memory = num.memory, deflation = num.deflation,
                                   storage = num.storage)
            uf = propagate(system, solver; itmax = num.itmax, rtol = num.T(num.rtol),
                           graph)
            m_in, m_out = system.s_in.medium, system.s_out.medium
            t_fwd, _ = split_field(uf.transmitted, m_out)
            u0 = system.s_in.u0
            scale = sqrt(p.n_air / p.n_sub) / order0(pol === :x ? u0.Ex : u0.Ey)
            T_field[:, :, 1, j] .= scale .* Array(t_fwd.Ex)
            T_field[:, :, 2, j] .= scale .* Array(t_fwd.Ey)
            T_tot[j] = only(collect(power(uf.transmitted, m_out)[1]))
            R_tot[j] = only(collect(power(uf.reflected, m_in)[2]))
        end
        ws = solver.workspace
        products[j] = hasproperty(ws, :element_niter) ? first(ws.element_niter) :
                      ws.stats.niter
        solved[j] = hasproperty(ws, :converged) ? first(ws.converged) : ws.stats.solved
        hasproperty(ws, :residuals) && (history[j] = Float64.(ws.residuals[1]))
        memory[j] = gpu_memory()
        system = solver = uf = t_fwd = nothing
    end
    GC.gc(true)
    release()
    all(solved) || @warn "$(count(!, solved)) of the two solves did not converge"
    (; layout, m, copy_index = layout_index(layout, m), T_field,
     T = T_field[1, 1, :, :], T_tot, R_tot, products, solved, history,
     t_solve = sum(times), t_pol = times, t_eps, gpu_GB = maximum(memory))
end

"""Two untimed products on the grid of the supercell (see solve_supercell). Its system
and solver are local to this function: they are unreachable once it returns, whereas the
locals of a block inside solve_supercell would stay rooted until its end."""
@noinline function warm_up_grid(p, num, m, eps; device = identity, graph = false)
    system = supercell_system(p, num, m, eps, :x; device)
    solver = GmresDRSolver(system; memory = num.memory, deflation = num.deflation,
                           storage = num.storage)
    Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        propagate(system, solver; itmax = 2, rtol = num.T(num.rtol), graph)
    end
    nothing
end

const WARM_SUPERCELL = Ref(false)

"""Compile the solves of the supercells once per session (a 2 × 2 supercell of 6 pixels
per cell and 12 slices, with the same solver and options)."""
function warm_up_supercell(p, num; device = identity, graph = false,
                           release = () -> nothing)
    WARM_SUPERCELL[] && return
    small = merge(num, (; Nx = 6, nz = 12, step = 3))
    solve_supercell(p, small, :diagonal, 2; device, graph, release)
    WARM_SUPERCELL[] = true
    nothing
end

# ---------------------------------------------------------------------------------------
# Orders, fit and far field
# ---------------------------------------------------------------------------------------

"""Order indices of an FFT grid of n points, as numpy.fft.fftfreq(n, 1/n)."""
fft_orders(n) = [k <= (n - 1) ÷ 2 ? k : k - n for k in 0:(n - 1)]

"""
Propagating orders of the transmitted field (ax, ay: N × N, FFT layout, normalized like
T) over a period L × L in the medium of index n_out at the wavelength lam: wave vectors and
diffraction efficiencies, fractions of the incident power, with Ez restored from the
transversality of each plane wave. Order of the list: that of numpy (p slowest).
"""
function order_efficiencies(ax, ay, L, lam, n_out)
    nx, ny = size(ax)
    k_out = 2π / lam * n_out
    kx, ky, eff = Float64[], Float64[], Float64[]
    for (p, op) in enumerate(fft_orders(nx)), (q, oq) in enumerate(fft_orders(ny))
        kxp, kyq = 2π / L * op, 2π / L * oq
        kz2 = k_out^2 - kxp^2 - kyq^2
        kz2 > 0 || continue
        kz = sqrt(kz2)
        az = -(kxp * ax[p, q] + kyq * ay[p, q]) / kz
        push!(kx, kxp)
        push!(ky, kyq)
        push!(eff, kz / k_out * (abs2(ax[p, q]) + abs2(ay[p, q]) + abs2(az)))
    end
    (; kx, ky, eff)
end

"""
Diffraction efficiencies of a supercell for the incident Jones vector `input` (x, y),
e.g. (1, 0), or (1, im) for circular polarization (normalized here).
"""
function efficiencies(T_field, p, m; input = (1, 0))
    e = collect(ComplexF64, input) ./ norm(input)
    ax = T_field[:, :, 1, 1] .* e[1] .+ T_field[:, :, 1, 2] .* e[2]
    ay = T_field[:, :, 2, 1] .* e[1] .+ T_field[:, :, 2, 2] .* e[2]
    order_efficiencies(ax, ay, m * p.a, p.lam, p.n_air)
end

"""Orders (FFT layout, order (0, 0) = mean) of a field uniform over each copy of an
m × m supercell, values[k] in copy k, on an N × N grid."""
function copy_orders(values, m, N)
    px = N ÷ m
    a = zeros(ComplexF64, N, N)
    for j in 1:m, i in 1:m
        rows, cols = ((i - 1) * px + 1):(i * px), ((j - 1) * px + 1):(j * px)
        a[rows, cols] .= values[(j - 1) * m + i]
    end
    fft(a) ./ N^2
end

"""
    fitted_jones(T_field, p, m; prior, rtol = 1e-8)

Effective local Jones matrices of the copies, T[k, out, in]: the Jones matrices uniform
over each copy whose transmitted field best reproduces the propagating orders of the
supercell, in the norm of the transmitted power (Ez included). The components that the
propagating orders do not determine (singular values below rtol times the largest)
are taken from `prior`, the unit cells at the angles of the copies, so that the fit is
the smallest correction of the unit cells that reproduces the far field. Also returns
the fraction of the propagating power that no pixelated model explains (residual, per
input polarization) and the condition number over the determined components. Port of
fitted_jones of the paper (same equations as references/pillars_fdtdx.py).
"""
function fitted_jones(T_field, p, m; prior, rtol = 1e-8)
    N = size(T_field, 1)
    n = m * m
    L = m * p.a
    k_out = 2π / p.lam * p.n_air
    idx = CartesianIndex{2}[]
    kxs, kys = Float64[], Float64[]
    for (i, op) in enumerate(fft_orders(N)), (j, oq) in enumerate(fft_orders(N))
        kx, ky = 2π / L * op, 2π / L * oq
        kx^2 + ky^2 < k_out^2 || continue
        push!(idx, CartesianIndex(i, j))
        push!(kxs, kx)
        push!(kys, ky)
    end
    kzs = sqrt.(k_out^2 .- kxs .^ 2 .- kys .^ 2)
    no = length(idx)
    C = zeros(ComplexF64, no, n)
    unit = zeros(n)
    for k in 1:n
        fill!(unit, 0.0)
        unit[k] = 1.0
        C[:, k] .= copy_orders(unit, m, N)[idx]
    end
    w = sqrt.(kzs ./ k_out)
    rx, ry, rz = 1:no, (no + 1):(2no), (2no + 1):(3no)
    A = zeros(ComplexF64, 3no, 2n)
    A[rx, 1:n] .= w .* C
    A[ry, (n + 1):(2n)] .= w .* C
    A[rz, 1:n] .= -(w .* kxs ./ kzs) .* C
    A[rz, (n + 1):(2n)] .= -(w .* kys ./ kzs) .* C
    F = svd(A)
    visible = F.S .> rtol * F.S[1]
    inv_s = [v ? 1 / s : 0.0 for (s, v) in zip(F.S, visible)]
    T = zeros(ComplexF64, n, 2, 2)
    residual = zeros(2)
    b = zeros(ComplexF64, 3no)
    for col in 1:2
        ax, ay = T_field[:, :, 1, col][idx], T_field[:, :, 2, col][idx]
        b[rx] .= w .* ax
        b[ry] .= w .* ay
        b[rz] .= -(w ./ kzs) .* (kxs .* ax .+ kys .* ay)
        u0 = [prior[:, 1, col]; prior[:, 2, col]]
        u = u0 .+ F.V * (inv_s .* (F.U' * (b .- A * u0)))
        T[:, 1, col] .= u[1:n]
        T[:, 2, col] .= u[(n + 1):(2n)]
        residual[col] = norm(A * u - b)^2 / norm(b)^2
    end
    (; T, residual, cond = F.S[1] / F.S[findlast(visible)])
end

# ---------------------------------------------------------------------------------------
# Results of a case: what the notebook shows, computed or stored
# ---------------------------------------------------------------------------------------

"""
    summarize(res, p; unit = nothing)

What the notebook keeps of a supercell run `res` (solve_supercell, or fdtdx_supercell
of notebook.jl): the zero order, the efficiencies of the propagating orders for an x and
a circular input, the time, the energy balance and, for FPSS, the products, residual
histories and memory; with `unit`, the unit cells T[k, out, in] at the angle set, the
local Jones matrices fitted with the unit cells at the angles of the copies as prior
(T_fit, T_prior), and the residual of the fit.
"""
function summarize(res, p; unit = nothing)
    m = res.m
    ex = efficiencies(res.T_field, p, m)
    ec = efficiencies(res.T_field, p, m; input = (1, im))
    d = Dict{String, Any}("layout" => string(res.layout), "m" => m,
                          "copy_index" => res.copy_index, "T" => res.T,
                          "t_solve" => res.t_solve,
                          "energy" => maximum(abs.(res.T_tot .+ res.R_tot .- 1)),
                          "eff_x" => ex.eff, "eff_circ" => ec.eff, "kx" => ex.kx,
                          "ky" => ex.ky)
    if !isnothing(unit)
        T_prior = unit[res.copy_index .+ 1, :, :]
        fit = fitted_jones(res.T_field, p, m; prior = T_prior)
        merge!(d, Dict("T_fit" => fit.T, "T_prior" => T_prior,
                       "residual" => fit.residual, "cond" => fit.cond))
    end
    for k in (:products, :history, :gpu_GB, :steps, :dft_change, :t_pol)
        hasproperty(res, k) && (d[string(k)] = getproperty(res, k))
    end
    d
end

"""The complex arrays of a JSON value: nested lists ending in [re, im] pairs."""
function from_json(x)
    x isa AbstractVector || return x
    isempty(x) && return Float64[]
    x[1] isa AbstractVector || return Float64.(x)
    stack(from_json.(x); dims = 1)
end

function complex_of(a)
    z = complex.(selectdim(a, ndims(a), 1), selectdim(a, ndims(a), 2))
    ndims(z) == 0 ? z[] : z
end

"""Nested lists of [re, im] pairs of a complex array, outer index first (as numpy)."""
to_json(A::AbstractArray{<:Complex}) = ndims(A) == 0 ? [real(A[]), imag(A[])] :
                                       [to_json(selectdim(A, 1, k)) for k in axes(A, 1)]
to_json(z::Complex) = [real(z), imag(z)]
to_json(x::AbstractFloat) = isfinite(x) ? x : nothing
to_json(x::AbstractArray{<:AbstractFloat}) = to_json.(x)
to_json(x) = x

const COMPLEX_KEYS = ("T", "T_fit", "T_prior", "n0")

"""Stored result `name` (stored/<name>.json), complex arrays restored."""
function read_stored(name)
    path = joinpath(STORED, name * ".json")
    isfile(path) || error("no stored result $name: compute it (see the flags at the top)")
    d = JSON.parsefile(path)
    out = Dict{String, Any}()
    for (k, v) in d
        out[k] = if k in COMPLEX_KEYS
            complex_of(from_json(v))
        elseif k == "history"
            [Float64.(h) for h in v]
        elseif k in ("copy_index", "products", "steps")
            round.(Int, from_json(v))
        else
            from_json(v)
        end
    end
    out
end

"""Write a result to stored/<name>.json, so that later runs read it."""
function write_stored(name, d)
    mkpath(STORED)
    open(joinpath(STORED, name * ".json"), "w") do io
        write(io, JSON.json(Dict(k => to_json(v) for (k, v) in d)))
    end
    println("stored/$name.json written")
end

"""Unit cells of a stored result, T[k, out, in] at the angle set."""
stored_unit(name) = read_stored(name)["T"]

# Names of the cases (as the stored files)
fmt(x) = @sprintf("%g", x)
fpss_name(layout, m, Nx_cell, im, rtol) =
    "fpss_$(layout)_m$(m)_Nx$(Nx_cell)_im$(fmt(im))_rtol$(fmt(rtol))"
fdtdx_name(layout, m, Nx_cell, dft_tol) =
    "fdtdx_$(layout)_m$(m)_Nx$(Nx_cell)_dft$(fmt(dft_tol))"
unit_fpss_name(Nx_cell, im) = "unit_fpss_Nx$(Nx_cell)_im$(fmt(im))"
unit_fdtdx_name(Nx_cell, dft_tol) = "unit_fdtdx_Nx$(Nx_cell)_dft$(fmt(dft_tol))"

"""
    supercell_case(run, name; compute = false, store = false, live = false)

A result: with `compute`, `run()` (kept in data/ by `cached`, and written to stored/
with `store`), otherwise the stored result `name` (runs of the paper). A stored result
that does not exist yet is computed and stored when `live` (the GPU is there).
"""
function supercell_case(run, name; compute::Bool = false, store::Bool = false,
                        live::Bool = false)
    if !compute && live && !isfile(joinpath(STORED, name * ".json"))
        println("stored/$name.json does not exist yet: computed now and stored")
        compute = store = true
    end
    compute || return read_stored(name)
    d = cached(run, "supercell_" * name, name)
    store && write_stored(name, d)
    d
end

# ---------------------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------------------

"""Deviation from the locally periodic approximation of a result: T_fit − T_prior."""
deviation(d) = d["T_fit"] .- d["T_prior"]

rms(a) = sqrt(sum(abs2, a) / length(a))

"""Agreement of two results on D (RMS and largest difference, correlation) and on the
efficiencies (largest difference, x and circular inputs)."""
function agreement(a, b)
    Da, Db = deviation(a), deviation(b)
    corr = abs(dot(vec(Da), vec(Db))) / (norm(Da) * norm(Db))
    (; rms_D = rms(Da), rms_D_other = rms(Db), rms_ΔD = rms(Da .- Db),
     max_ΔD = maximum(abs, Da .- Db), corr,
     max_Δη_x = maximum(abs, a["eff_x"] .- b["eff_x"]),
     max_Δη_circ = maximum(abs, a["eff_circ"] .- b["eff_circ"]))
end
