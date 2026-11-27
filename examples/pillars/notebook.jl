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
Effective permittivity εyy (Kottke's smoothing, Nx pixels per side) of the pillar p at
θ = 0 on the plane y = a/2 (mean of the two middle rows of pixels), slice by slice over
nz slices, with `margin` µm of substrate below and of air above: x, z and the map.
"""
function xz_section(p, Nx, nz; margin = 0.12)
    num = pillar_numerics(p; Nx, nz)
    ε = pillar_eps(p, num, 0.0)
    mid = (Nx ÷ 2, Nx ÷ 2 + 1)
    cut = [(ε[i, mid[1], k].yy + ε[i, mid[2], k].yy) / 2 for i in 1:Nx, k in 1:nz]
    dz = p.h / nz
    nm = round(Int, margin / dz)
    map = hcat(fill(p.n_sub^2, Nx, nm), cut, fill(p.n_air^2, Nx, nm))
    x = ((1:Nx) .- 0.5) .* (p.a / Nx)
    z = ((1:(nz + 2nm)) .- nm .- 0.5) .* dz
    x, z, map
end

"""
The two pillars as FPSS sees them, effective permittivity εyy of Kottke's smoothing with
60 pixels per side: cross-sections at θ = 0 (the scalloped pillar at its narrowest, in the
middle of a scallop) and sections in the plane xz through the center of the pillar, with
the substrate below and the air above.
"""
function structure_figure(straight, scalloped; Nx = 60, nz = 144)
    fig = Figure(size = (1400, 560))
    num = pillar_numerics(straight; Nx, nz = 1)
    x = ((1:Nx) .- 0.5) .* (straight.a / Nx)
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
        xs, zs, map = xz_section(p, Nx, nz)
        ax = Axis(fig[1, col + 2]; xlabel = "x (µm)", ylabel = "z (µm)", title,
                  aspect = DataAspect())
        heatmap!(ax, xs, zs, map; colormap = :Blues, colorrange = crange)
        hlines!(ax, [0.0]; color = :gray40, linewidth = 0.8)
    end
    Colorbar(fig[1, 5], hm; label = "εyy (effective)")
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
the term counts of `fmmax_errors`; gray band: estimated error of the reference itself.
"""
function convergence_figure(rows, fmmax_errors, uncertainty)
    fig = Figure(size = (900, 560))
    ax = Axis(fig[1, 1]; xlabel = "pixels per cell (side)", ylabel = "max |T − T_ref|",
              xscale = log10, yscale = log10, xticks = sort(unique(r.Nx for r in rows)),
              title = "straight pillar, θ = 0 and 45°")
    band!(ax, [15.0, 80.0], [1e-4, 1e-4], [uncertainty, uncertainty]; color = (:gray, 0.2),
          label = "error of the reference itself")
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
staircase, FPSS with its pixels per cell; gray band: estimated error of the reference
itself.
"""
function cost_figure(points, uncertainty; title = "scalloped pillar, θ = 0")
    fig = Figure(size = (900, 540))
    ax = Axis(fig[1, 1]; xlabel = "time (s)", ylabel = "max |T − T_ref|",
              xscale = log10, yscale = log10, title)
    tmin = minimum(q.time for q in points) / 2
    tmax = maximum(q.time for q in points) * 2
    band!(ax, [tmin, tmax], [1e-4, 1e-4], [uncertainty, uncertainty];
          color = (:gray, 0.2), label = "error of the reference itself")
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
          color = (:gray, 0.2), label = "error of the reference itself")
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
