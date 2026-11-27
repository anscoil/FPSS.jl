# References and figures of the pillar notebook (04), after pillars.jl and common.jl.

using CairoMakie
using Printf

const COLORS = Makie.wong_colors()

# ---------------------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------------------

"""Structure of a pillar for the reference scripts (the table of pillars.toml)."""
structure(p) = (; p.a, p.Dx, p.Dy, p.h, p.n_post, p.n_sub, p.n_air, p.lam)

"""
FMMAX on the pillar p (references/pillar_fmmax.py): angles in degrees, Fourier terms,
layers of the staircase (1 for the straight pillar). The process is pinned to `cores`
logical CPUs (Linux), by default as many as the Julia threads.
"""
function fmmax_pillar(p, thetas_deg, num_terms; layers = 1, cores = Threads.nthreads(),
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
    scalloped_reference(p; compute = false)

Reference of the scalloped pillar at θ = 0, T[1, out, in], and its uncertainty: the
values of the paper stored in pillars.toml, or, with compute = true, FMMAX with 793 terms
and 96 layers corrected to L → ∞ by the Richardson extrapolation (second order) of the
401-term results with 96 and 192 layers, as in the paper (about ten minutes on 6 cores).
"""
function scalloped_reference(p; compute::Bool = false)
    T, uncertainty = paper_reference("scalloped_0")
    compute || return T, uncertainty
    run(n, L) = jones(fmmax_pillar(p, [0.0], n; layers = L, batch = 1))
    T96, T192 = run(400, 96), run(400, 192)
    T_new = run(800, 96) .+ (4 .* T192 .- T96) ./ 3 .- T96
    @printf("FMMAX, 793 terms, 96 layers, extrapolated: max |ΔT| = %.1e from the stored " *
            "reference\n", jones_error(T_new, T))
    T_new, uncertainty
end

# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------

"""
The two pillars: cross-sections at θ = 0 (effective permittivity εyy of Kottke's
smoothing, 60 pixels) and their profiles along z (half-widths along the two axes).
"""
function structure_figure(straight, scalloped)
    fig = Figure(size = (1400, 430))
    num = pillar_numerics(straight; Nx = 60, nz = 1)
    x = ((1:(num.Nx)) .- 0.5) .* (straight.a / num.Nx)
    for (col, (p, title)) in enumerate(((straight, "straight pillar, θ = 0"),
                                        (scalloped, "scalloped pillar at its narrowest")))
        δ = isnothing(p.scallop) ? 0.0 : 2p.scallop.depth
        ε = [e.yy for e in pillar_section(p, num, 0.0, δ)]
        ax = Axis(fig[1, col]; xlabel = "x (µm)", ylabel = "y (µm)", title,
                  aspect = DataAspect())
        hm = heatmap!(ax, x, x, ε; colormap = :Blues, colorrange = (1, p.n_post^2))
        col == 2 && Colorbar(fig[1, 3], hm; label = "εyy (effective)")
    end
    ax = Axis(fig[1, 4]; xlabel = "half-width (µm)", ylabel = "z (µm)",
              title = "profiles (substrate at z = 0)")
    z = range(0, scalloped.h; length = 721)
    for (p, style, label) in ((straight, :dash, "straight"),
                              (scalloped, :solid, "scalloped"))
        for (D, c, axis) in ((p.Dx, COLORS[1], "x"), (p.Dy, COLORS[2], "y"))
            lines!(ax, [(D - shrink(p, zk)) / 2 for zk in z], z; color = c,
                   linestyle = style, label = "$label, along $axis")
        end
    end
    xlims!(ax, 0, 0.2)
    Legend(fig[1, 5], ax; framevisible = false)
    colsize!(fig.layout, 4, Relative(0.2))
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
with Kottke's smoothing and with the staircase; horizontal lines: errors of FMMAX with
the term counts of `fmmax_errors`; gray band: uncertainty of the reference.
"""
function convergence_figure(rows, fmmax_errors, uncertainty)
    fig = Figure(size = (900, 560))
    ax = Axis(fig[1, 1]; xlabel = "pixels per cell (side)", ylabel = "max |T − T_ref|",
              xscale = log10, yscale = log10, xticks = sort(unique(r.Nx for r in rows)),
              title = "straight pillar, θ = 0 and 45°")
    band!(ax, [15.0, 80.0], [1e-4, 1e-4], [uncertainty, uncertainty]; color = (:gray, 0.2),
          label = "uncertainty of the reference")
    for (k, (sm, label)) in enumerate(((:kottke, "vFPSS-S, Kottke"),
                                       (:staircase, "vFPSS-S, staircase")))
        s = sort(filter(r -> r.smoothing === sm, rows); by = r -> r.Nx)
        scatterlines!(ax, Float64[r.Nx for r in s], Float64[r.error for r in s];
                      color = COLORS[k], markersize = 12, label)
    end
    for (k, (n, e)) in enumerate(sort(collect(fmmax_errors)))
        hlines!(ax, [e]; color = COLORS[k + 2], linestyle = :dash,
                label = "FMMAX, $n terms")
    end
    xlims!(ax, 17, 70)
    ylims!(ax, 1e-3, 2)
    axislegend(ax; position = :lb)
    fig
end

"""
Error against time for the scalloped pillar at θ = 0: FMMAX with the layers of its
staircase, FPSS with its pixels per cell; gray band: uncertainty of the reference.
"""
function cost_figure(points, uncertainty; title = "scalloped pillar, θ = 0")
    fig = Figure(size = (900, 540))
    ax = Axis(fig[1, 1]; xlabel = "time (s)", ylabel = "max |T − T_ref|",
              xscale = log10, yscale = log10, title)
    tmin = minimum(q.time for q in points) / 2
    tmax = maximum(q.time for q in points) * 2
    band!(ax, [tmin, tmax], [1e-4, 1e-4], [uncertainty, uncertainty];
          color = (:gray, 0.2), label = "uncertainty of the reference")
    for (k, code) in enumerate(unique(q.code for q in points))
        s = sort(filter(q -> q.code == code, points); by = q -> q.time)
        scatterlines!(ax, Float64[q.time for q in s], Float64[q.error for q in s];
                      color = COLORS[k], markersize = 12, label = code)
        for q in s
            text!(ax, q.time, q.error; text = "  " * q.label, fontsize = 13,
                  align = (:left, :center), color = COLORS[k])
        end
    end
    xlims!(ax, tmin, tmax)
    ylims!(ax, 1e-3, 1e-1)
    axislegend(ax; position = :lb)
    fig
end

"""
Validation of FDTDX on the straight pillar: error against the pixel size for FDTDX
(Kottke's tensor at the Yee positions, and its own smoothing) and for FPSS.
"""
function fdtdx_figure(points, uncertainty)
    fig = Figure(size = (900, 540))
    ax = Axis(fig[1, 1]; xlabel = "pixel (nm)", ylabel = "max |T − T_ref|",
              xscale = log10, yscale = log10, title = "straight pillar, θ = 0 and 45°",
              xreversed = true)
    band!(ax, [8.0, 32.0], [1e-4, 1e-4], [uncertainty, uncertainty];
          color = (:gray, 0.2), label = "uncertainty of the reference")
    for (k, code) in enumerate(unique(q.code for q in points))
        s = sort(filter(q -> q.code == code, points); by = q -> q.pixel)
        scatterlines!(ax, Float64[q.pixel for q in s], Float64[q.error for q in s];
                      color = COLORS[k], markersize = 12, label = code)
    end
    xlims!(ax, 32, 8)
    ylims!(ax, 1e-3, 2e-1)
    axislegend(ax; position = :rt)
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
    @printf("%-26s %7s %6s %12s %11s %10s\n", "", "pixels", "slices", "iterations",
            "max|R+T-1|", "time (s)")
    for (label, num, res) in runs
        @printf("%-26s %7d %6d %6d to %3d %11.1e %10.1f\n", label, num.Nx, num.nz,
                extrema(res.niter)..., maximum(abs.(res.T_tot .+ res.R_tot .- 1)),
                res.wall)
    end
end
