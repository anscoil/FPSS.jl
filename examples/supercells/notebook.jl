# FDTDX runs, figures and tables of the supercell notebook (05), after supercells.jl.

using CairoMakie
using Printf

const COLORS = PALETTE
const CODE_COLOR = Dict("FPSS" => COLORS[1], "FDTDX" => COLORS[2])

# ---------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------

"""Structure of a pillar for the reference scripts (the table of pillars.toml)."""
pillar_structure(p) = (; p.a, p.Dx, p.Dy, p.h, p.n_post, p.n_sub, p.n_air, p.lam)

"""
    fpss_unit(p; Nx_cell = 30, im, ntasks)

Unit cells of FPSS at the angle set, on the CPU (solve_angles of pillars.jl), with the
settings of the supercells: T[k, out, in].
"""
function fpss_unit(p; Nx_cell = 30, im = SUPERCELLS["fpss"]["im_n0"],
                   ntasks = Threads.nthreads())
    warm_up(p)
    res = solve_angles(p, unit_numerics(; Nx_cell, im), collect(angle_set()); ntasks)
    Dict{String, Any}("T" => res.T, "angles_deg" => rad2deg.(angle_set()),
                      "t_solve" => res.wall)
end

"""
    fdtdx_run(p, m, copy_angles, thetas; Nx_cell = 30, dft_tol, device = "gpu")

FDTDX (references/supercell_fdtdx.py) on an m × m supercell whose copies are turned by
copy_angles (radians), the whole supercell rotated by each angle of thetas.
"""
function fdtdx_run(p, m, angles, thetas; Nx_cell = 30,
                   dft_tol = SUPERCELLS["fdtdx"]["dft_tol"], device = "gpu", tag)
    run_reference("supercell_fdtdx.py",
                  (; structure = pillar_structure(p), scallop = p.scallop, m,
                   copy_angles_deg = rad2deg.(angles), thetas_deg = rad2deg.(thetas),
                   Nx_cell, dft_tol,
                   max_time_periods = SUPERCELLS["fdtdx"]["max_time_periods"],
                   dtype = "float32", device);
                  output = "supercell_fdtdx_$tag.npz")
end

"""Unit cells of FDTDX at the angle set: T[k, out, in]."""
function fdtdx_unit(p; Nx_cell = 30, dft_tol = SUPERCELLS["fdtdx"]["dft_tol"])
    f = fdtdx_run(p, 1, [0.0], collect(angle_set()); Nx_cell, dft_tol,
                  tag = "unit_Nx$(Nx_cell)_dft$(fmt(dft_tol))")
    Dict{String, Any}("T" => ComplexF64.(f["T"]),
                      "angles_deg" => rad2deg.(angle_set()), "t_solve" => sum(f["t_run"]))
end

"""A supercell with FDTDX, in the format of solve_supercell (transmitted orders, zero
order, powers, time of the runs without compilation, steps, change of the DFT, peak GPU
memory)."""
function fdtdx_supercell(p, layout, m; Nx_cell = 30,
                         dft_tol = SUPERCELLS["fdtdx"]["dft_tol"])
    f = fdtdx_run(p, m, copy_angles(layout, m), [0.0]; Nx_cell, dft_tol,
                  tag = fdtdx_name(layout, m, Nx_cell, dft_tol))
    (; layout, m, copy_index = layout_index(layout, m),
     T_field = ComplexF64.(f["T_field"][1, :, :, :, :]),
     T = ComplexF64.(f["T"][1, :, :]),
     T_tot = vec(f["T_tot"][1, :]), R_tot = vec(f["R_tot"][1, :]),
     t_solve = sum(f["t_run"]), steps = round.(Int, vec(f["steps"])),
     dft_change = vec(f["dft_change"]),
     gpu_GB = haskey(f, "gpu_peak_GB") ? Float64(first(f["gpu_peak_GB"])) : NaN)
end

# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------

"""Outline of an ellipse of diameters (Dx, Dy) centered at (x0, y0), turned by θ."""
function ellipse(x0, y0, Dx, Dy, θ; n = 48)
    sn, cs = sincos(θ)
    map(range(0, 2π; length = n)) do t
        u, v = Dx / 2 * cos(t), Dy / 2 * sin(t)
        Point2f(x0 + cs * u - sn * v, y0 + sn * u + cs * v)
    end
end

"""The two layouts of 10 × 10 copies, each pillar (its section at the mask) colored by
its geometric phase 2θ."""
function layout_figure(p; m = 10)
    fig = Figure(size = (1100, 560))
    for (c, layout) in enumerate((:diagonal, :random))
        θs = copy_angles(layout, m)
        ax = Axis(fig[1, c]; aspect = DataAspect(), title = "$layout layout",
                  xlabel = "x (µm)", ylabel = "y (µm)")
        for j in 1:m, i in 1:m
            θ = θs[(j - 1) * m + i]
            poly!(ax, ellipse((i - 0.5) * p.a, (j - 0.5) * p.a, p.Dx, p.Dy, θ);
                  color = mod(2θ, 2π), colormap = :twilight, colorrange = (0, 2π))
        end
        limits!(ax, 0, m * p.a, 0, m * p.a)
    end
    Colorbar(fig[1, 3]; colormap = :twilight, limits = (0, 360),
             label = "geometric phase 2θ (degrees)")
    fig
end

"""
Fitted local Jones elements of the copies against their angle, |Txx|² and |Tyx|² for an
input along x, FPSS (open circles) and FDTDX (dots), with the unit cells of each code
(lines); legend below the panels.
"""
function lpa_figure(fits::Dict, units::Dict)
    fig = Figure(size = (1200, 540))
    style = Dict("FPSS" => (; color = :transparent, strokecolor = CODE_COLOR["FPSS"],
                            strokewidth = 1.5, markersize = 11),
                 "FDTDX" => (; color = CODE_COLOR["FDTDX"], markersize = 6))
    for (c, (o, i, name)) in enumerate(((1, 1, "|Txx|²"), (2, 1, "|Tyx|²")))
        ax = Axis(fig[1, c]; xlabel = "angle of the pillar (degrees)", ylabel = name,
                  title = "$name, input along x", xticks = 0:36:180)
        for code in ("FPSS", "FDTDX")
            d, unit = fits[code], units[code]
            set = [rad2deg.(angle_set()); 180.0]
            u = abs2.(unit[:, o, i])
            lines!(ax, set, [u; u[1]]; color = CODE_COLOR[code],
                   label = "$code, unit cells")
            angles = 180 .* d["copy_index"] ./ n_angles()
            scatter!(ax, angles, abs2.(d["T_fit"][:, o, i]); style[code]...,
                     label = "$code, pillars of the supercell")
        end
        c == 1 && Legend(fig[2, 1:2], ax; orientation = :horizontal, framevisible = false)
    end
    fig
end

"""Deviation from the locally periodic approximation, FDTDX against FPSS: real and
imaginary parts of every Jones element of every copy, one panel per layout."""
function deviation_figure(pairs)
    fig = Figure(size = (1100, 520))
    for (c, (layout, (a, b))) in enumerate(pairs)
        Da, Db = vec(deviation(a)), vec(deviation(b))
        lim = 1.1 * maximum(abs, [real.(Da); imag.(Da); real.(Db); imag.(Db)])
        ax = Axis(fig[1, c]; aspect = 1, xlabel = "D, FPSS", ylabel = "D, FDTDX",
                  title = "$layout layout")
        lines!(ax, [-lim, lim], [-lim, lim]; color = :gray, linestyle = :dash)
        scatter!(ax, real.(Da), real.(Db); color = (COLORS[1], 0.6), markersize = 6,
                 label = "real parts")
        scatter!(ax, imag.(Da), imag.(Db); color = (COLORS[2], 0.6), markersize = 6,
                 label = "imaginary parts")
        limits!(ax, -lim, lim, -lim, lim)
        c == 1 && axislegend(ax; position = :lt)
    end
    fig
end

"""Diffraction efficiencies of the propagating orders of one supercell, FDTDX against
FPSS, for a circular input: one point per order."""
function efficiency_figure(a, b; title = "random layout, circular input", floor = 5e-6)
    fig = Figure(size = (620, 560))
    ax = Axis(fig[1, 1]; aspect = 1, xscale = log10, yscale = log10,
              xlabel = "efficiency of the order, FPSS",
              ylabel = "efficiency of the order, FDTDX", title)
    lines!(ax, [floor, 1.0], [floor, 1.0]; color = :gray, linestyle = :dash)
    scatter!(ax, max.(a["eff_circ"], floor), max.(b["eff_circ"], floor);
             color = (COLORS[1], 0.7), markersize = 8)
    limits!(ax, floor, 1, floor, 1)
    fig
end

"""
Residual estimate of GMRES-DR against the products, relative to the norm of the
right-hand side, for each imaginary part of the reference index (input along x), up to
its first arrival at the tolerance (the check of the true residual that follows is not
drawn; its products are in the table).
"""
function gauge_figure(cases)
    fig = Figure(size = (900, 520))
    ax = Axis(fig[1, 1]; xlabel = "products", ylabel = "relative residual estimate",
              yscale = log10, title = "diagonal supercell, input along x")
    for (k, (im0, d)) in enumerate(cases)
        h = d["history"][1] ./ d["history"][1][1]
        check = findfirst(j -> h[j] > 3h[j - 1], 2:length(h))
        n = isnothing(check) ? length(h) : check         # last estimate before the check
        lines!(ax, 0:(n - 1), h[1:n]; color = COLORS[k], linewidth = 2,
               label = "Im(n0) = $(fmt(im0))")
    end
    axislegend(ax; position = :rt)
    fig
end

"""
Products of GMRES-DR per input polarization (FPSS) and solve times of both codes against
the side m of the supercell (m × m copies). `series` maps (code, layout) to a Dict
m => vector of results (several random draws at a size: their mean, and their range as
an error bar, in the legend). Diagonal layout: solid lines, filled markers; random
layouts: dashed lines, open markers, small enough to leave the bars visible. Linear m
axis, logarithmic counts and times with plain ticks.
"""
function size_figure(series)
    ms = sort(unique(m for d in values(series) for m in keys(d)))
    fig = Figure(size = (1200, 560))
    ticks(v) = (v, string.(v))
    ax1 = Axis(fig[1, 1]; xlabel = "copies per side m",
               ylabel = "products per input polarization", yscale = log10,
               xticks = ticks(ms), yticks = ticks([50, 100, 200, 500, 1000, 2000]),
               title = "FPSS, products of GMRES-DR")
    ax2 = Axis(fig[1, 2]; xlabel = "copies per side m",
               ylabel = "time, both inputs (s)", yscale = log10,
               xticks = ticks(ms), yticks = ticks([3, 10, 30, 100, 300, 1000]),
               title = "solve time, GPU")
    for ((code, layout), d) in sort(collect(series); by = first)
        x = sort(collect(keys(d)))
        diagonal = layout === :diagonal
        style = (; color = CODE_COLOR[code], linewidth = 2,
                 linestyle = diagonal ? :solid : :dash)
        mark = (; marker = code == "FPSS" ? :circle : :rect, markersize = 9,
                color = diagonal ? CODE_COLOR[code] : :white,
                strokecolor = CODE_COLOR[code], strokewidth = 2)
        label = "$code, $(diagonal ? "diagonal" : "random") layout"
        time = (ax2, r -> r["t_solve"])
        quantities = code == "FPSS" ? ((ax1, r -> sum(r["products"]) / 2), time) : (time,)
        for (ax, f) in quantities
            draws = [f.(d[m]) for m in x]
            y = [sum(v) / length(v) for v in draws]
            spread = findall(v -> length(v) > 1, draws)
            isempty(spread) ||
                rangebars!(ax, x[spread], minimum.(draws[spread]),
                           maximum.(draws[spread]); color = CODE_COLOR[code],
                           whiskerwidth = 12, linewidth = 2,
                           label = "$code, range of $(maximum(length, draws)) random draws")
            lines!(ax, x, y; style..., label)
            scatter!(ax, x, y; mark..., label)
        end
    end
    for ax in (ax1, ax2)
        xlims!(ax, 0, maximum(ms) + 1)
    end
    Legend(fig[2, 1:2], ax2; orientation = :horizontal, nbanks = 2,
           framevisible = false, merge = true)
    fig
end

"""
Accuracy against solve time on the diagonal supercell, as a table: for each pixel and
tolerance, the time of each code, its largest error on the efficiencies (x input) and its
RMS error on D, against the mean of the two runs at 15 nm.
"""
function relax_table(points)
    @printf("%-7s %-9s | %-26s | %-26s\n", "", "", "FPSS", "FDTDX")
    @printf("%-7s %-9s | %8s %8s %8s | %8s %8s %8s\n", "pixel", "tolerance", "time (s)",
            "err. η", "err. D", "time (s)", "err. η", "err. D")
    for pixel in sort(unique(q.pixel for q in points); rev = true),
        strict in (true, false)
        row = Dict(q.code => q for q in points if q.pixel == pixel && q.strict == strict)
        isempty(row) && continue
        @printf("%-7s %-9s", "$pixel nm", strict ? "10⁻⁴" : "10⁻³")
        for code in ("FPSS", "FDTDX")
            q = get(row, code, nothing)
            if isnothing(q)
                @printf(" | %8s %8s %8s", "—", "—", "—")
            else
                @printf(" | %8.0f %8.1e %8.1e", q.time, q.η, q.D)
            end
        end
        println()
    end
end

# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------

"""Agreement of FPSS and FDTDX for each layout."""
function agreement_table(pairs)
    @printf("%-9s %8s %8s %8s %8s %7s %9s %9s\n", "", "RMS D", "RMS D", "RMS ΔD",
            "max ΔD", "corr.", "max Δη", "max Δη")
    @printf("%-9s %8s %8s %8s %8s %7s %9s %9s\n", "layout", "FPSS", "FDTDX", "", "", "",
            "x input", "circular")
    for (layout, (a, b)) in pairs
        g = agreement(a, b)
        @printf("%-9s %8.1e %8.1e %8.1e %8.1e %7.3f %9.1e %9.1e\n", layout, g.rms_D,
                g.rms_D_other, g.rms_ΔD, g.max_ΔD, g.corr, g.max_Δη_x, g.max_Δη_circ)
    end
end

"""
Times, iterations, energy balance and GPU memory of the supercell runs. Iterations: the
products of GMRES-DR for FPSS, the time steps for FDTDX, per input polarization. Memory:
the peak of FDTDX from nvidia-smi, the memory in use after the solve for FPSS (pool of
CUDA.jl included, equal to the peak from nvidia-smi in the runs of the paper).
"""
function cost_table(rows)
    @printf("%-28s %9s %22s %9s %14s\n", "", "time (s)", "iterations", "|R+T-1|",
            "GPU peak (GB)")
    for (label, d) in rows
        iterations = haskey(d, "products") ?
                     @sprintf("%d, %d products", d["products"]...) :
                     haskey(d, "steps") ? @sprintf("%d, %d steps", d["steps"]...) : "—"
        memory = get(d, "gpu_GB", get(d, "gpu_peak_GB", NaN))
        gpu = memory isa Real && isfinite(memory) ? @sprintf("%.1f", memory) : "—"
        @printf("%-28s %9.0f %22s %9.1e %14s\n", label, d["t_solve"], iterations,
                d["energy"], gpu)
    end
end
