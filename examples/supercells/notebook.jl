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
order, powers, time of the runs without compilation, steps, change of the DFT)."""
function fdtdx_supercell(p, layout, m; Nx_cell = 30,
                         dft_tol = SUPERCELLS["fdtdx"]["dft_tol"])
    f = fdtdx_run(p, m, copy_angles(layout, m), [0.0]; Nx_cell, dft_tol,
                  tag = fdtdx_name(layout, m, Nx_cell, dft_tol))
    (; layout, m, copy_index = layout_index(layout, m),
     T_field = ComplexF64.(f["T_field"][1, :, :, :, :]),
     T = ComplexF64.(f["T"][1, :, :]),
     T_tot = vec(f["T_tot"][1, :]), R_tot = vec(f["R_tot"][1, :]),
     t_solve = sum(f["t_run"]), steps = round.(Int, vec(f["steps"])),
     dft_change = vec(f["dft_change"]))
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
input along x, FPSS and FDTDX (markers, shifted by ∓1.5° so as not to overlap), with the
unit cells of each code (lines).
"""
function lpa_figure(fits::Dict, units::Dict)
    fig = Figure(size = (1200, 480))
    for (c, (o, i, name)) in enumerate(((1, 1, "|Txx|²"), (2, 1, "|Tyx|²")))
        ax = Axis(fig[1, c]; xlabel = "angle of the pillar (degrees)", ylabel = name,
                  title = "$name, input along x", xticks = 0:36:180)
        for (code, shift) in (("FPSS", -1.5), ("FDTDX", 1.5))
            d, unit = fits[code], units[code]
            set = [rad2deg.(angle_set()); 180.0]
            u = abs2.(unit[:, o, i])
            lines!(ax, set, [u; u[1]]; color = CODE_COLOR[code],
                   label = "$code, unit cells")
            angles = 180 .* d["copy_index"] ./ n_angles()
            scatter!(ax, angles .+ shift, abs2.(d["T_fit"][:, o, i]);
                     color = (CODE_COLOR[code], 0.6), markersize = 7,
                     label = "$code, copies of the supercell")
        end
        c == 1 && axislegend(ax; position = :lb)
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

"""Diffraction efficiencies of the propagating orders, FDTDX against FPSS (circular
input), one panel per layout."""
function efficiency_figure(pairs; floor = 1e-5)
    fig = Figure(size = (1100, 520))
    for (c, (layout, (a, b))) in enumerate(pairs)
        ax = Axis(fig[1, c]; aspect = 1, xscale = log10, yscale = log10,
                  xlabel = "efficiency, FPSS", ylabel = "efficiency, FDTDX",
                  title = "$layout layout, circular input")
        lines!(ax, [floor, 1.0], [floor, 1.0]; color = :gray, linestyle = :dash)
        scatter!(ax, max.(a["eff_circ"], floor), max.(b["eff_circ"], floor);
                 color = COLORS[1], markersize = 7)
        limits!(ax, floor, 1, floor, 1)
    end
    fig
end

"""Residual estimate of GMRES-DR against the products, relative to its first value, for
each imaginary part of the reference index (input along x)."""
function gauge_figure(cases)
    fig = Figure(size = (900, 520))
    ax = Axis(fig[1, 1]; xlabel = "products", ylabel = "relative residual estimate",
              yscale = log10, title = "diagonal supercell, input along x")
    for (k, (im0, d)) in enumerate(cases)
        h = d["history"][1]
        lines!(ax, 1:length(h), h ./ h[1]; color = COLORS[k], linewidth = 2,
               label = "Im(n0) = $(fmt(im0))")
    end
    axislegend(ax; position = :rt)
    fig
end

"""Products of GMRES-DR (FPSS) and solve times of both codes against the side m of the
supercell (m × m copies)."""
function size_figure(fpss, fdtdx)
    ms = sort(collect(keys(fpss)))
    ticks = (ms, string.(ms))
    fig = Figure(size = (1100, 460))
    ax1 = Axis(fig[1, 1]; xlabel = "copies per side m",
               ylabel = "products per polarization", xscale = log10, yscale = log10,
               xticks = ticks, title = "FPSS")
    scatterlines!(ax1, ms, [sum(fpss[m]["products"]) / 2 for m in ms]; color = COLORS[1],
                  markersize = 12)
    ax2 = Axis(fig[1, 2]; xlabel = "copies per side m", ylabel = "time, both inputs (s)",
               xscale = log10, yscale = log10, xticks = ticks, title = "solve time, GPU")
    for (code, d) in (("FPSS", fpss), ("FDTDX", fdtdx))
        scatterlines!(ax2, ms, [d[m]["t_solve"] for m in ms]; color = CODE_COLOR[code],
                      markersize = 12, label = code)
    end
    axislegend(ax2; position = :lt)
    fig
end

"""
Accuracy against solve time on the diagonal supercell: largest error on the efficiencies
(x input) and RMS error on D, against the mean of the two runs at 15 nm; filled markers
for the strict tolerances, open ones for the relaxed ones, labeled by the pixel.
"""
function relax_figure(points)
    fig = Figure(size = (1200, 500))
    for (c, (key, name)) in enumerate(((:η, "largest error on the efficiencies"),
                                       (:D, "RMS error on D")))
        ax = Axis(fig[1, c]; xlabel = "solve time, both inputs (s)", ylabel = name,
                  xscale = log10, yscale = log10, title = name)
        for code in ("FPSS", "FDTDX"), strict in (true, false)
            s = filter(q -> q.code == code && q.strict == strict, points)
            isempty(s) && continue
            scatter!(ax, [q.time for q in s], [getproperty(q, key) for q in s];
                     color = strict ? CODE_COLOR[code] : :white,
                     strokecolor = CODE_COLOR[code], strokewidth = 2, markersize = 13,
                     marker = code == "FPSS" ? :circle : :rect,
                     label = "$code, " * (strict ? "tolerance 10⁻⁴" : "tolerance 10⁻³"))
            for q in s
                text!(ax, q.time, getproperty(q, key); text = "$(q.pixel) nm",
                      fontsize = 14, align = (:left, :bottom), offset = (7, 5),
                      color = CODE_COLOR[code])
            end
        end
        c == 1 && axislegend(ax; position = :lb)
    end
    fig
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

"""Times, products, energy balance and memory of the supercell runs."""
function cost_table(rows)
    @printf("%-34s %10s %10s %10s %10s\n", "", "time (s)", "products", "|R+T-1|",
            "GPU (GB)")
    for (label, d) in rows
        products = haskey(d, "products") ? @sprintf("%d, %d", d["products"]...) : "—"
        gpu = haskey(d, "gpu_GB") ? @sprintf("%.1f", d["gpu_GB"]) : "—"
        @printf("%-34s %10.0f %10s %10.1e %10s\n", label, d["t_solve"], products,
                d["energy"], gpu)
    end
end
