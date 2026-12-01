# References and figures of the pillar notebook (04), after pillars.jl and common.jl.

using CairoMakie
using Printf

const COLORS = PALETTE

# ---------------------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------------------

"""Structure of a pillar for the reference scripts (the table of pillars.toml)."""
structure(p) = (; p.a, p.Dx, p.Dy, p.h, p.n_post, p.n_sub, p.n_air, p.lam)

"""
FMMAX on the pillar p (references/pillar_fmmax.py): angles in degrees, Fourier terms,
layers of the staircase (1 for the straight pillar). The process is pinned to the first
`cores` logical CPUs (Linux), by default the CORES of the notebook: one per physical core
when the hardware threads of a core are numbered apart, as usual on Linux.
"""
function fmmax_pillar(p, thetas_deg, num_terms; layers = 1, cores = CORES,
                      batch = 2)
    run_reference("pillar_fmmax.py",
                  (; structure = structure(p), scallop = p.scallop, thetas_deg, num_terms,
                   layers, n_grid = PILLARS["fmmax"]["n_grid"], batch, cores,
                   device = "cpu");
                  output = @sprintf("pillar_fmmax_%s_N%d_L%d_%s.npz", p.name, num_terms,
                                    layers, join(round.(Int, thetas_deg), "-")))
end

"""FDTDX on the straight pillar (references/pillar_fdtdx.py), eps "custom" or "fdtdx"."""
function fdtdx_pillar(p, thetas_deg, Nx; eps = "custom", device = "gpu")
    run_reference("pillar_fdtdx.py",
                  (; structure = structure(p), scallop = p.scallop, thetas_deg, Nx, eps,
                   dft_tol = 1e-6, max_time_periods = 300, dtype = "float32", device);
                  output = @sprintf("pillar_fdtdx_%s_Nx%d_%s.npz", p.name, Nx, eps))
end

"""Jones matrices of a reference file, T[k, out, in], as complex arrays."""
jones(ref) = ComplexF64.(ref["T"])

"""
    stored_run(run, file, params; name, minutes, machine, compute = false)

Results of a run too long to be repeated by every reader, kept in the TOML file `file` of
examples/pillars and distributed with the notebook: the Jones matrices T[k, out, in] at the
angles params["thetas_deg"], the time of the run and the machine. Without `compute`, the
stored results are read when their parameters match `params`; otherwise `run()` is called,
after a warning that it takes about `minutes` minutes, and the file is written. Returns a
Dict with the keys thetas (radians), T and t_solve, as the results of `run_reference`.
"""
function stored_run(run, file, params; name, minutes, machine, compute::Bool = false)
    path = joinpath(@__DIR__, file)
    if !compute && isfile(path)
        stored = TOML.parsefile(path)
        if stored["params"] == params
            println("$file: stored results of $name, computed in ",
                    @sprintf("%.0f s", stored["t_solve"]), " on ", stored["machine"])
            T = [complex(stored["T"][k][2i + o - 2]...)
                 for k in eachindex(params["thetas_deg"]), o in 1:2, i in 1:2]
            return Dict{String, Any}("thetas" => deg2rad.(params["thetas_deg"]), "T" => T,
                                     "t_solve" => [stored["t_solve"]])
        end
        println("$file: stored for other parameters, $name runs again")
    end
    @warn "$name runs for about $minutes min. Its results are then stored in " *
          "examples/pillars/$file and read back by the next runs of the notebook."
    ref = run()
    T = jones(ref)
    out = Dict("params" => params, "t_solve" => only(ref["t_solve"]), "machine" => machine,
               "T" => [[[real(T[k, o, i]), imag(T[k, o, i])] for i in 1:2 for o in 1:2]
                       for k in axes(T, 1)])
    open(path, "w") do io
        println(io, "# $name, written by stored_run (pillars/notebook.jl). T: zero-order ",
                "Jones matrices T[out, in] for each angle, column by column (xx, yx, xy, ",
                "yy), as [re, im].")
        TOML.print(io, out; sorted = true)
    end
    ref
end

cpu_machine() = "$CORES cores, $(strip(Sys.cpu_info()[1].model))"

"""FMMAX on the pillar p as `fmmax_pillar`, stored in `file` (see `stored_run`)."""
function stored_fmmax_pillar(p, thetas_deg, num_terms; layers, file, compute::Bool = false)
    params = Dict("pillar" => string(p.name), "thetas_deg" => collect(Float64, thetas_deg),
                  "num_terms" => num_terms, "layers" => layers,
                  "n_grid" => PILLARS["fmmax"]["n_grid"], "cores" => CORES)
    stored_run(file, params; name = "FMMAX", compute, machine = cpu_machine(),
               minutes = round(Int, 40 * length(thetas_deg) / 60)) do
        fmmax_pillar(p, thetas_deg, num_terms; layers, batch = 1)
    end
end

"""FDTDX on the straight pillar as `fdtdx_pillar`, stored in `file` (see `stored_run`)."""
function stored_fdtdx_pillar(p, thetas_deg, Nx; eps, device, file, minutes,
                             compute::Bool = false)
    params = Dict("pillar" => string(p.name), "thetas_deg" => collect(Float64, thetas_deg),
                  "Nx" => Nx, "eps" => eps, "dft_tol" => 1e-6, "max_time_periods" => 300,
                  "dtype" => "float32")
    machine = device == "gpu" ? "GPU" : cpu_machine()
    stored_run(file, params; name = "FDTDX", compute, machine, minutes) do
        fdtdx_pillar(p, thetas_deg, Nx; eps, device)
    end
end

"""
    straight_reference(p; compute = false)

Reference of the straight pillar at θ = 0 and 45°, T[k, out, in], and its uncertainty:
the values of the paper stored in pillars.toml, or, with compute = true, FMMAX with 1605
Fourier terms (a few minutes on 6 cores), compared with the stored values.
"""
function straight_reference(p; compute::Bool = false)
    T, uncertainty = paper_reference("straight_0", "straight_45")
    compute || return T, uncertainty
    T_new = jones(fmmax_pillar(p, [0.0, 45.0], 1600))
    @printf("FMMAX, 1605 terms: max |ΔT| = %.1e from the stored reference\n",
            jones_error(T_new, T))
    T_new, uncertainty
end

"""
FMMAX reference of the scalloped pillar at the angles `thetas` (degrees), T[k, out, in]:
793 terms and 96 layers, corrected to L → ∞ by the Richardson extrapolation (second
order) of the 401-term results with 96 and 192 layers, as in the paper (about 6 min per
angle on 6 cores).
"""
function scalloped_fmmax_reference(p, thetas)
    run(n, L) = jones(fmmax_pillar(p, thetas, n; layers = L, batch = 1))
    T96, T192 = run(400, 96), run(400, 192)
    run(800, 96) .+ (4 .* T192 .- T96) ./ 3 .- T96
end

"""
    scalloped_reference(p; compute = false)

Reference of the scalloped pillar at θ = 0 and 45°, T[k, out, in], and its uncertainty,
read from pillars.toml. An angle missing from the file is computed first by
`scalloped_fmmax_reference`, with a warning, and stored in the file, so that later runs
read it. With compute = true, both angles are computed again and compared with the
stored values, which are kept.
"""
function scalloped_reference(p; compute::Bool = false)
    thetas = [0.0, 45.0]
    keys = ["scalloped_$(round(Int, θ))" for θ in thetas]
    absent = [θ for (θ, key) in zip(thetas, keys) if !haskey(PILLARS["reference"], key)]
    if !isempty(absent)
        @warn "pillars.toml has no reference of the scalloped pillar at θ = " *
              join(round.(Int, absent), " and ") * "°: FMMAX computes it, about " *
              "$(6 * length(absent)) min on 6 cores, and stores it in pillars.toml."
        T_absent = scalloped_fmmax_reference(p, absent)
        for (k, θ) in enumerate(absent)
            store_reference!("scalloped_$(round(Int, θ))", T_absent[k, :, :];
                             comment = "Scalloped pillar at θ = $(round(Int, θ))°, same " *
                                       "method, computed by scalloped_reference " *
                                       "(pillars/notebook.jl).")
        end
    end
    T, uncertainty = paper_reference(keys...)
    compute || return T, uncertainty
    T_new = scalloped_fmmax_reference(p, thetas)
    @printf("FMMAX, 793 terms, 96 layers, extrapolated: max |ΔT| = %.1e\n",
            jones_error(T_new, T))
    T_new, uncertainty
end

# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------

"""
Permittivity of the pillar p at θ = 0 in the plane xz through its center, on a grid of N
pixels across the cell (pixel a/N in x and z), with `margin` µm of substrate below and
of air above: x, z and the map, each pixel taking the mean of 4 × 4 samples (a picture of
the geometry, not the grid of a computation).
"""
function xz_geometry(p, N; margin = 0.12)
    d = p.a / N
    x = range(d / 2; step = d, length = N)
    z = range(-margin + d / 2; step = d, length = round(Int, (p.h + 2margin) / d))
    sm = SmoothingMap(p.n_air^2, (length(x), length(z)))
    substrate(q) = (q[2], (0.0, 1.0), 0.0)                     # z < 0
    paint!(sm, substrate, p.n_sub^2, (x, z); method = Supersample(4))
    half_width(zq) = (p.Dx - shrink(p, zq)) / 2
    post(q) = (max(abs(q[1] - p.a / 2) - half_width(q[2]), -q[2], q[2] - p.h),
               (1.0, 0.0), 0.0)
    paint!(sm, post, p.n_post^2, (x, z); method = Supersample(4))
    x, z, smoothed_permittivity(sm; anisotropic = false)
end

"""
The two pillars at θ = 0, on a fine grid of N pixels across the cell (2.5 nm by default),
for the picture only: cross-sections (the scalloped pillar at its narrowest, in the
middle of a scallop) and sections in the plane xz through the center of the pillars, with
the substrate below and the air above.
"""
function structure_figure(straight, scalloped; N = 240)
    fig = Figure(size = (1400, 560))
    num = pillar_numerics(straight; Nx = N, nz = 1)
    x = ((1:N) .- 0.5) .* (straight.a / N)
    crange = (1, straight.n_post^2)
    local hm
    for (col, (p, title)) in enumerate(((straight, "straight, top view"),
                                        (scalloped, "scalloped, top view (narrowest)")))
        δ = isnothing(p.scallop) ? 0.0 : 2p.scallop.depth
        ε = [e.yy for e in pillar_section(p, num, 0.0, δ)]
        ax = Axis(fig[1, col]; xlabel = "x (µm)", ylabel = "y (µm)", title,
                  aspect = DataAspect())
        hm = heatmap!(ax, x, x, ε; colormap = :Blues, colorrange = crange)
    end
    for (col, (p, title)) in enumerate(((straight, "straight, plane xz"),
                                        (scalloped, "scalloped, plane xz")))
        xs, zs, ε = xz_geometry(p, N)
        ax = Axis(fig[1, col + 2]; xlabel = "x (µm)", ylabel = "z (µm)", title,
                  aspect = DataAspect())
        heatmap!(ax, xs, zs, ε; colormap = :Blues, colorrange = crange)
    end
    Colorbar(fig[1, 5], hm; label = "permittivity")
    fig
end

"""
Rotation of the straight pillar: |Txx|² and |Tyx|², and the phases of Txx and Tyx (in
turns), for FMMAX (lines) and FPSS (markers).
"""
function rotation_figure(res, ref; label_ref = "FMMAX", label = "vFPSS-S")
    fig = Figure(size = (1400, 520))
    deg = rad2deg.(res.thetas)
    deg_ref = rad2deg.(vec(ref["thetas"]))
    T_ref = jones(ref)
    ax1 = Axis(fig[1, 1]; xlabel = "θ (degrees)", ylabel = "power",
               title = "transmitted power, input along x")
    ax2 = Axis(fig[1, 2]; xlabel = "θ (degrees)", ylabel = "phase (turns)",
               title = "phase, input along x")
    for ((i, j), name, c) in (((1, 1), "xx", COLORS[1]), ((2, 1), "yx", COLORS[2]))
        lines!(ax1, deg_ref, abs2.(T_ref[:, i, j]); color = c,
               label = "|T$name|², $label_ref")
        scatter!(ax1, deg, abs2.(res.T[:, i, j]); color = c, markersize = 10,
                 label = "|T$name|², $label")
        # The phase of Tyx is undefined where Tyx vanishes (θ = 0 and 90°)
        keep = abs2.(T_ref[:, i, j]) .> 1e-3
        lines!(ax2, deg_ref[keep], unwrap(angle.(T_ref[keep, i, j])) ./ 2π; color = c,
               label = "arg T$name, $label_ref")
        keep = abs2.(res.T[:, i, j]) .> 1e-3
        scatter!(ax2, deg[keep], unwrap(angle.(res.T[keep, i, j])) ./ 2π; color = c,
                 markersize = 10, label = "arg T$name, $label")
    end
    axislegend(ax1; position = :rc)
    axislegend(ax2; position = :rc)
    fig
end

"""Phases unwrapped along a sequence."""
function unwrap(φ)
    out = copy(φ)
    for k in 2:length(out)
        out[k] -= 2π * round((out[k] - out[k - 1]) / 2π)
    end
    out
end

"""
Error of FPSS against the reference of the paper as a function of the pixels per cell,
with subpixel smoothing (θ = 0 and θ = 45° shown separately, since they do not converge
alike, see the text) and with the staircase (the larger of the two angles, erratic at
both); horizontal lines: errors of FMMAX with the term counts of
`fmmax_errors` (the larger of the two angles); gray band: estimated error of the
reference itself.
"""
function convergence_figure(rows, fmmax_errors, uncertainty)
    fig = Figure(size = (900, 560))
    ax = Axis(fig[1, 1]; xlabel = "pixels per cell (side)", ylabel = "max |T − T_ref|",
              xscale = log10, yscale = log10, xticks = sort(unique(r.Nx for r in rows)),
              title = "straight pillar, θ = 0 and 45°")
    band!(ax, [15.0, 100.0], [1e-5, 1e-5], [uncertainty, uncertainty]; color = (:gray, 0.2),
          label = "error of the reference itself")
    subpixel = sort(filter(r -> r.smoothing === :subpixel, rows); by = r -> r.Nx)
    scatterlines!(ax, Float64[r.Nx for r in subpixel], Float64[r.error0 for r in subpixel];
                  color = COLORS[1], markersize = 12, label = "vFPSS-S, subpixel, θ = 0")
    scatterlines!(ax, Float64[r.Nx for r in subpixel], Float64[r.error45 for r in subpixel];
                  color = COLORS[1], markersize = 12, marker = :utriangle,
                  linestyle = :dash, label = "vFPSS-S, subpixel, θ = 45°")
    staircase = sort(filter(r -> r.smoothing === :staircase, rows); by = r -> r.Nx)
    scatterlines!(ax, Float64[r.Nx for r in staircase],
                  Float64[max(r.error0, r.error45) for r in staircase];
                  color = COLORS[2], markersize = 12, label = "vFPSS-S, staircase")
    for (k, (n, e)) in enumerate(sort(collect(fmmax_errors)))
        hlines!(ax, [e]; color = COLORS[k + 2], linestyle = :dash,
                label = "FMMAX, $n terms")
    end
    xlims!(ax, 17, 92)
    ylims!(ax, uncertainty / 5, 2)
    axislegend(ax; position = :lb)
    fig
end

"""Legend text of an angle in degrees."""
angle_label(θ) = iszero(θ) ? "θ = 0" : "θ = $(round(Int, θ))°"

"""Line style and marker of the two angles of the comparisons, 0 and 45°."""
angle_style(θ) = iszero(θ) ? (linestyle = :solid, marker = :circle) :
                 (linestyle = :dash, marker = :utriangle)

"""
Error against time per angle: one color per code, a solid line for θ = 0 and a dashed
one for θ = 45°, the points at θ = 0 labeled (terms or layers of FMMAX, pixels of FPSS);
gray band: estimated error of the reference itself; `legend`: position of the legend.
"""
function cost_figure(points, uncertainty; title, legend = :lb)
    fig = Figure(size = (900, 560))
    tmax = maximum(q.time for q in points) * 1.3
    ax = Axis(fig[1, 1]; ylabel = "max |T − T_ref|", yscale = log10, title,
              xlabel = "time per angle (s), CPU, $CORES cores for each code")
    band!(ax, [0.0, tmax], [1e-5, 1e-5], [uncertainty, uncertainty];
          color = (:gray, 0.2), label = "error of the reference itself")
    codes, angles = unique(q.code for q in points), unique(q.angle for q in points)
    for (k, code) in enumerate(codes), θ in angles
        s = sort(filter(q -> q.code == code && q.angle == θ, points); by = q -> q.time)
        isempty(s) && continue
        scatterlines!(ax, Float64[q.time for q in s], Float64[q.error for q in s];
                      color = COLORS[k], markersize = 12, angle_style(θ)...,
                      label = "$code, $(angle_label(θ))")
        if iszero(θ)
            for q in s
                text!(ax, q.time, q.error; text = q.label, fontsize = 16,
                      align = (:left, :bottom), offset = (7, 6), color = COLORS[k])
            end
        end
    end
    xlims!(ax, 0, tmax)
    ylims!(ax, uncertainty / 5, max(1e-1, 3maximum(q.error for q in points)))
    axislegend(ax; position = legend)
    fig
end

"""Tick values and plain labels (no powers of ten) for the values v of a log axis."""
plain_ticks(v) = (v, [isinteger(x) ? string(Int(x)) : string(x) for x in v])

"""
Validation of FDTDX on the straight pillar: error against the pixel size for FDTDX
(the smoothed tensor at the Yee positions, and its own smoothing) and for FPSS, one color
per code, a solid line for θ = 0 and a dashed one for θ = 45°.
"""
function fdtdx_figure(points, uncertainty)
    fig = Figure(size = (900, 560))
    ax = Axis(fig[1, 1]; xlabel = "pixel (nm)", ylabel = "max |T − T_ref|",
              xscale = log10, yscale = log10, title = "straight pillar",
              xreversed = true, xticks = plain_ticks(sort(unique(q.pixel for q in points))))
    band!(ax, [6.0, 32.0], [1e-5, 1e-5], [uncertainty, uncertainty];
          color = (:gray, 0.2), label = "error of the reference itself")
    codes, angles = unique(q.code for q in points), unique(q.angle for q in points)
    for (k, code) in enumerate(codes), θ in angles
        s = sort(filter(q -> q.code == code && q.angle == θ, points); by = q -> q.pixel)
        isempty(s) && continue
        scatterlines!(ax, Float64[q.pixel for q in s], Float64[q.error for q in s];
                      color = COLORS[k], markersize = 12, angle_style(θ)...,
                      label = "$code, $(angle_label(θ))")
    end
    xlims!(ax, 32, 6.5)
    ylims!(ax, uncertainty / 5, 2e-1)
    axislegend(ax; position = :lb)
    fig
end

# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------

"""|Txx|², |Tyy|² and the retardance at θ = 0, for a list of labeled Jones matrices."""
function jones_table(entries)
    @printf("%-28s %8s %8s %12s\n", "", "|Txx|²", "|Tyy|²", "arg Txx/Tyy")
    for (label, T) in entries
        @printf("%-28s %8.4f %8.4f %10.4fπ\n", label, abs2(T[1, 1]), abs2(T[2, 2]),
                retardance(T))
    end
end

"""Times, iterations and energy balance of runs of FPSS."""
function run_table(runs)
    println("time: wall time of all the solves of the run, $CORES solves at a time")
    @printf("%-26s %7s %6s %12s %11s %10s\n", "", "pixels", "slices", "iterations",
            "max|R+T-1|", "time (s)")
    for (label, num, res) in runs
        @printf("%-26s %7d %6d %6d to %3d %11.1e %10.1f\n", label, num.Nx, num.nz,
                extrema(res.niter)..., maximum(abs.(res.T_tot .+ res.R_tot .- 1)),
                res.wall)
    end
end
