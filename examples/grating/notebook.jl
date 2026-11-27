# Cache, reference and figures of the grating notebook (03), after grating.jl and
# common.jl.

using CairoMakie
using Printf
using Serialization

const COLORS = Makie.wong_colors()
const POL_COLOR = Dict(:TE => COLORS[1], :TM => COLORS[2])

# ---------------------------------------------------------------------------------------
# Cache and reference
# ---------------------------------------------------------------------------------------

"""
    cached(f, name, key; force = false)

The results of `f()`, kept in data/grating_<name>.jls with the settings `key`: a later
call with the same settings reads them back instead of computing them again.
"""
function cached(f, name, key; force::Bool = false)
    path = joinpath(DATA, "grating_$name.jls")
    text = repr((; key, format = 1))
    stored_key = path * ".txt"
    if !force && isfile(path) && isfile(stored_key) && read(stored_key, String) == text
        stored = try
            deserialize(path)
        catch
            nothing
        end
        if !isnothing(stored)
            println("$name: results of an earlier run with the same settings")
            return stored
        end
    end
    t = @elapsed res = f()
    @printf("%s: computed in %.1f s on %d threads\n", name, t, Threads.nthreads())
    mkpath(DATA)
    serialize(path, res)
    write(stored_key, text)
    res
end

"""FMMAX on the wavelengths `lams` with the orders -N..N (references/grating_fmmax.py)."""
function fmmax(lams, N; name)
    run_reference("grating_fmmax.py",
                  (; structure = ST, wavelengths = lams, orders = N,
                   nx_eps = GRATING["fmmax"]["nx_eps"], device = "cpu");
                  output = "grating_fmmax_$name.npz")
end

"""R of the reference at the wavelengths `lams` (which must be among its own)."""
function reference_at(ref, pol, lams)
    idx = [findfirst(l -> isapprox(l, λ; atol = 1e-9), ref["lambdas"]) for λ in lams]
    any(isnothing, idx) && error("wavelength missing from the reference")
    ref["R_$pol"][idx]
end

"""Results of one model and polarization, in the order of the wavelengths."""
select(res, model, pol) = sort(filter(r -> r.model === model && r.pol === pol, res);
                               by = r -> r.λ)

# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------

"""Grooves and lines of `periods` periods between z = 0 and h, on an axis."""
function draw_grating!(ax, periods; line_color = :gray35, groove_color = :white)
    Λ, h, w = ST["period"], ST["h"], groove_width()
    for k in 0:(periods - 1)
        poly!(ax, Rect2f(k * Λ, 0, w, h); color = groove_color)
        poly!(ax, Rect2f(k * Λ + w, 0, Λ - w, h); color = line_color)
    end
end

"""Two periods of the grating, with its media (vertical scale stretched)."""
function structure_figure()
    Λ, h = ST["period"], ST["h"]
    zt, zb = -0.2, h + 0.2
    fig = Figure(size = (1000, 420))
    ax = Axis(fig[1, 1]; xlabel = "x (µm)", ylabel = "z (µm)", yreversed = true,
              title = "two periods of the grating (vertical scale stretched)")
    poly!(ax, Rect2f(0, zt, 2Λ, -zt); color = (:lightskyblue, 0.25))
    poly!(ax, Rect2f(0, h, 2Λ, zb - h); color = (:steelblue, 0.4))
    draw_grating!(ax, 2)
    text!(ax, Λ, zt / 2; text = "air, n = $(ST["n1"]); incident plane wave along +z",
          align = (:center, :center))
    text!(ax, Λ, (h + zb) / 2; text = "substrate, n = $(ST["n3"])",
          align = (:center, :center))
    for k in 0:1
        text!(ax, k * Λ + (groove_width() + Λ) / 2, h / 2;
              text = "line, n = $(ST["n2"])", color = :white, align = (:center, :center))
        text!(ax, k * Λ + groove_width() / 2, h / 2; text = "groove", fontsize = 12,
              align = (:center, :center))
    end
    limits!(ax, 0, 2Λ, zt, zb)
    fig
end

"""
Reflectance of FMMAX (line) and FPSS (points), and the difference, in TE and TM: the
vectorial model in both (dots), the scalar one in TE (open circles), which solves the same
problem.
"""
function spectrum_figure(ref, res)
    fig = Figure(size = (1400, 760))
    for (j, pol) in enumerate((:TE, :TM))
        across = pol === :TE ? "along" : "across"
        ax = Axis(fig[1, j]; title = "$pol (E $across the lines)", ylabel = "reflectance R")
        ax2 = Axis(fig[2, j]; xlabel = "wavelength (µm)", ylabel = "|R − R_FMMAX|",
                   yscale = log10)
        lines!(ax, ref["lambdas"], ref["R_$pol"]; color = :black, linewidth = 1.5,
               label = "FMMAX")
        # sFPSS-S (TE) as open circles around the dots of vFPSS-S: the two coincide
        models = pol === :TE ? (:scalar, :vectorial) : (:vectorial,)
        for model in models
            s = select(res, model, pol)
            lams, R = Float64[r.λ for r in s], Float64[r.R for r in s]
            err = max.(abs.(R .- reference_at(ref, pol, lams)), 1e-7)
            if model === :scalar
                style = (; color = :transparent, strokecolor = COLORS[3], strokewidth = 1.5)
                scatter!(ax, lams, R; style..., markersize = 15, label = "sFPSS-S")
                scatter!(ax2, lams, err; style..., markersize = 12)
            else
                scatter!(ax, lams, R; color = POL_COLOR[pol], markersize = 7,
                         label = "vFPSS-S")
                scatter!(ax2, lams, err; color = POL_COLOR[pol], markersize = 5)
            end
        end
        axislegend(ax; position = :lt)
        ylims!(ax2, 1e-6, 1e-1)
        linkxaxes!(ax, ax2)
        hidexdecorations!(ax; grid = false)
    end
    rowsize!(fig.layout, 2, Relative(0.38))
    fig
end

"""Reflectance near a resonance: FMMAX and one model of FPSS on several grids."""
function zoom_figure(ref, runs, pol; model = :scalar)
    fig = Figure(size = (1000, 520))
    ax = Axis(fig[1, 1]; xlabel = "wavelength (µm)", ylabel = "reflectance R",
              title = "$pol resonance, 1 nm steps")
    lines!(ax, ref["lambdas"], ref["R_$pol"]; color = :black, linewidth = 2.5,
           label = "FMMAX")
    name = model === :scalar ? "sFPSS-S" : "vFPSS-S"
    for (k, (Nx, res)) in enumerate(runs)
        s = select(res, model, pol)
        scatterlines!(ax, Float64[r.λ for r in s], Float64[r.R for r in s];
                      color = COLORS[k + 3], markersize = 6, label = "$name, $Nx pixels")
    end
    axislegend(ax; position = :lt)
    fig
end

"""|E| above and below the grating for several solutions (one map each)."""
function near_field_figure(maps; titles)
    n = length(maps)
    fig = Figure(size = (1400, 330 * cld(n, 2)))
    h = ST["h"]
    for (k, m) in enumerate(maps)
        row, col = fldmod1(k, 2)
        ax = Axis(fig[row, 2col - 1]; xlabel = "x (µm)", ylabel = "z (µm)",
                  yreversed = true, title = titles[k])
        top = quantile_value(vcat(vec(m.above), vec(m.below)), 0.995)
        hm = heatmap!(ax, m.x, m.z_above, m.above; colormap = :viridis,
                      colorrange = (0, top))
        heatmap!(ax, m.x, m.z_below, m.below; colormap = :viridis, colorrange = (0, top))
        draw_grating!(ax, round(Int, (m.x[end] - m.x[1]) / ST["period"]))
        limits!(ax, m.x[1], m.x[end], m.z_above[1], m.z_below[end])
        Colorbar(fig[row, 2col], hm; label = "|E| / |E_inc|")
    end
    fig
end

"""The value below which a fraction q of the entries lie."""
quantile_value(v, q) = sort(v)[clamp(round(Int, q * length(v)), 1, length(v))]

"""Root-mean-square error of R against the number of pixels per period."""
function convergence_figure(table; guide = 1.7)
    fig = Figure(size = (800, 520))
    ax = Axis(fig[1, 1]; xlabel = "pixels per period", ylabel = "RMS error of R",
              xscale = log10, yscale = log10, xticks = table.Nx)
    for pol in (:TE, :TM)
        scatterlines!(ax, table.Nx, table.rms[pol]; color = POL_COLOR[pol],
                      markersize = 12, label = string(pol))
    end
    x = [table.Nx[1], table.Nx[end]]
    y0 = 1.3 * maximum(table.rms[pol][1] for pol in (:TE, :TM))
    lines!(ax, x, y0 .* (x ./ x[1]) .^ (-guide); color = :gray, linestyle = :dash,
           label = "∝ Δx^$guide")
    axislegend(ax; position = :rt)
    fig
end

"""
TM: (left) the GMRES iterations of every grid, pixels per period against slices, with
the stiffness value s = κmax·Δz·max|ε − εg|/√(ε·εg) of the grid under it; (right) the
same iterations against s, one line per number of pixels. Crosses: no convergence in
`itmax` iterations. Red: GMRES declared convergence, but R + T differs from 1 by more
than 10⁻³ (a wrong result).
"""
function stiffness_figure(res; itmax)
    tm = filter(r -> r.pol === :TM, res)
    Nxs, nzs = sort(unique(r.g.Nx for r in tm)), sort(unique(r.g.nz for r in tm))
    at(Nx, nz) = only(filter(r -> r.g.Nx == Nx && r.g.nz == nz, tm))
    failed(r) = r.niter >= itmax
    wrong(r) = !failed(r) && abs(r.R + r.T - 1) >= 1e-3
    fig = Figure(size = (1450, 560))
    ax = Axis(fig[1, 1]; xlabel = "slices nz", ylabel = "pixels per period Nx",
              xticks = (1:length(nzs), string.(nzs)),
              yticks = (1:length(Nxs), string.(Nxs)),
              title = "TM: GMRES iterations (s under each number)")
    its = Float64[at(Nx, nz).niter for nz in nzs, Nx in Nxs]
    hm = heatmap!(ax, 1:length(nzs), 1:length(Nxs), log10.(its); colormap = :viridis,
                  colorrange = (log10(20), log10(itmax)))
    for (a, nz) in enumerate(nzs), (b, Nx) in enumerate(Nxs)
        r = at(Nx, nz)
        label = failed(r) ? "> $itmax" : wrong(r) ? "$(r.niter), wrong" : string(r.niter)
        color = wrong(r) ? :red : failed(r) ? :black : :white
        text!(ax, a, b + 0.12; text = label, color, align = (:center, :center),
              fontsize = 15, font = :bold)
        text!(ax, a, b - 0.22; text = @sprintf("s = %.2f", stiffness(r.g)), color,
              align = (:center, :center), fontsize = 11)
    end
    Colorbar(fig[1, 2], hm; label = "log₁₀ iterations")
    bx = Axis(fig[1, 3]; xlabel = "stiffness value s", ylabel = "GMRES iterations (TM)",
              xscale = log10, yscale = log10, yticks = [20, 50, 100, 300],
              title = "the same against s")
    points(s, y = r -> r.niter) = (Float64[stiffness(r.g) for r in s],
                                   Float64[y(r) for r in s])
    handles, labels = Any[], String[]
    for (k, Nx) in enumerate(Nxs)
        line = sort(filter(r -> r.g.Nx == Nx, tm); by = r -> stiffness(r.g))
        ok = filter(r -> !failed(r) && !wrong(r), line)
        if !isempty(ok)
            push!(handles, scatterlines!(bx, points(ok)...; color = COLORS[k],
                                         markersize = 10))
            push!(labels, "$Nx pixels")
        end
        f = filter(failed, line)
        isempty(f) || scatter!(bx, points(f, r -> itmax)...; color = COLORS[k],
                               marker = :xcross, markersize = 16)
        w = filter(wrong, line)
        isempty(w) || scatter!(bx, points(w)...; color = :red, marker = :diamond,
                               markersize = 14)
    end
    vlines!(bx, [1]; color = :gray, linestyle = :dot)
    push!(handles, MarkerElement(marker = :xcross, color = :gray30, markersize = 16),
          MarkerElement(marker = :diamond, color = :red, markersize = 14))
    push!(labels, "no convergence in $itmax iterations", "declared converged, wrong result")
    Legend(fig[1, 4], handles, labels)
    fig
end

"""
(left) GMRES iterations against the real part of the reference index n0, TE and TM;
(right) the quasi-static reflection ρ² = ((ε − εg)/(ε + εg))² between each material of
the grating and the reference, εg = Re(n0)², and the largest of the two.
"""
function gauge_figure(res; itmax)
    fig = Figure(size = (1400, 520))
    ax = Axis(fig[1, 1]; xlabel = "Re(n0)", ylabel = "GMRES iterations", yscale = log10,
              yticks = [5, 10, 20, 50, 100, 300], title = "iterations against the gauge")
    for pol in (:TE, :TM)
        s = sort(filter(r -> r.pol === pol, res); by = r -> real(r.g.n0))
        scatterlines!(ax, Float64[real(r.g.n0) for r in s], Float64[r.niter for r in s];
                      color = POL_COLOR[pol], markersize = 10, label = string(pol))
    end
    n_opt = sqrt(ST["n1"] * ST["n2"])
    vlines!(ax, [n_opt]; color = :gray, linestyle = :dash)
    hlines!(ax, [itmax]; color = :gray70, linestyle = :dot)
    text!(ax, 1.05, itmax; text = "not converged", align = (:left, :bottom), fontsize = 12,
          color = :gray40)
    axislegend(ax; position = :ct)
    bx = Axis(fig[1, 2]; xlabel = "Re(n0)", ylabel = "ρ²",
              title = "quasi-static reflection between a material and the reference")
    n = range(1.0, 3.8; length = 300)
    ρ2(e, n) = ((e - n^2) / (e + n^2))^2
    e1, e2 = ST["n1"]^2, ST["n2"]^2
    lines!(bx, n, ρ2.(e1, n); color = COLORS[3], label = "air (grooves), n = $(ST["n1"])")
    lines!(bx, n, ρ2.(e2, n); color = COLORS[4], label = "lines, n = $(ST["n2"])")
    lines!(bx, n, max.(ρ2.(e1, n), ρ2.(e2, n)); color = :black, linewidth = 3,
           linestyle = :dash, label = "largest of the two")
    vlines!(bx, [n_opt]; color = :gray, linestyle = :dash)
    text!(bx, n_opt, 0.95; text = @sprintf(" √(n1·n2) = %.2f", n_opt), fontsize = 13,
          align = (:left, :top))
    ylims!(bx, 0, 1)
    axislegend(bx; position = :rc)
    fig
end

"""
Smoothing: (left) permittivity of the pixels around a wall for the three treatments,
(right) RMS error of R in TM with walls on pixel edges and walls cutting pixels.
"""
function smoothing_figure(table, g_demo)
    fig = Figure(size = (1400, 520))
    ax = Axis(fig[1, 1]; xlabel = "x (µm)", ylabel = "permittivity",
              title = @sprintf("%d pixels, grating shifted by %.1f pixel", g_demo.Nx,
                               g_demo.shift))
    dx = pixel(g_demo)
    x = range(dx / 2; step = dx, length = g_demo.Nx)
    stairs!(ax, x, grating_permittivity(merge(g_demo, (; smoothing = :none)));
            step = :center, color = :black, label = "staircase")
    stairs!(ax, x, grating_permittivity(merge(g_demo, (; smoothing = :iso)));
            step = :center, color = COLORS[3], label = "⟨ε⟩ (isotropic)")
    k = grating_permittivity(merge(g_demo, (; smoothing = :aniso)))
    stairs!(ax, x, [e.xx for e in k]; step = :center, color = COLORS[4], linewidth = 3,
            label = "Kottke, εxx = ⟨1/ε⟩⁻¹")
    axislegend(ax; position = :rc)
    bx = Axis(fig[1, 2]; xlabel = "pixels per period", ylabel = "RMS error of R (TM)",
              xscale = log10, yscale = log10, title = "TM")
    scatterlines!(bx, table.aligned.Nx, table.aligned.rms; color = :gray50,
                  linestyle = :dash, markersize = 10, label = "walls on pixel edges")
    for (mode, label, c) in ((:none, "cut walls, staircase", :black),
                             (:iso, "cut walls, ⟨ε⟩", COLORS[3]),
                             (:aniso, "cut walls, Kottke", COLORS[4]))
        scatterlines!(bx, table.cut.Nx, table.cut.rms[mode]; color = c, markersize = 12,
                      label)
    end
    axislegend(bx; position = :lb)
    fig
end

# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------

"""
Errors of the spectrum against FMMAX (RMS over the window of the paper and over the whole
spectrum, largest), energy balance, iterations and times.
"""
function spectrum_table(ref, res)
    lam_max = GRATING["scan"]["lam_max"]
    @printf("%-9s %14s %12s %10s %12s %12s %8s\n", "model", "RMS ΔR, paper",
            "RMS ΔR, all", "max |ΔR|", "max|R+T-1|", "iterations", "time")
    println(" "^10, @sprintf("(λ ≤ %.2f µm)", lam_max))
    for (model, pol) in ((:scalar, :TE), (:vectorial, :TE), (:vectorial, :TM))
        s = select(res, model, pol)
        lams = [r.λ for r in s]
        err = [r.R for r in s] .- reference_at(ref, pol, lams)
        its = sort([r.niter for r in s])
        @printf("%-9s %14.1e %12.1e %10.1e %12.1e %7d to %3d %7.1f s\n",
                "$(model == :scalar ? "sFPSS" : "vFPSS") $pol",
                rms(err[in_paper_window.(lams)]), rms(err), maximum(abs, err),
                maximum(r -> abs(r.R + r.T - 1), s), its[1], its[end], sum(r -> r.time, s))
    end
    sv, vv = select(res, :scalar, :TE), select(res, :vectorial, :TE)
    @printf("TE, sFPSS-S against vFPSS-S: max |ΔR| = %.1e, time ratio %.2f\n",
            maximum(abs(a.R - b.R) for (a, b) in zip(sv, vv)),
            sum(r -> r.time, sv) / sum(r -> r.time, vv))
end

"""Position of the largest sample, refined by a parabola through it and its neighbors."""
function peak_position(lams, R)
    k = clamp(argmax(R), 2, length(R) - 1)
    y0, y1, y2 = R[k - 1], R[k], R[k + 1]
    lams[k] + 0.5 * (y0 - y2) / (y0 - 2y1 + y2) * (lams[k + 1] - lams[k])
end

"""Position of the resonance for FMMAX and each grid (printed with its shift in nm), as a
Dict: :FMMAX and the numbers of pixels."""
function peak_table(ref, runs, pol; model = :scalar)
    peaks = Dict{Any, Float64}(:FMMAX => peak_position(ref["lambdas"], ref["R_$pol"]))
    @printf("FMMAX: peak at %.4f µm\n", peaks[:FMMAX])
    for (Nx, res) in runs
        s = select(res, model, pol)
        peaks[Nx] = peak_position([r.λ for r in s], [r.R for r in s])
        @printf("%3d pixels: peak at %.4f µm, shift %+.2f nm\n", Nx, peaks[Nx],
                1e3 * (peaks[Nx] - peaks[:FMMAX]))
    end
    peaks
end

"""RMS error of R against the reference, for each polarization and number of pixels."""
function convergence_table(ref, res, Nxs)
    out = Dict(pol => [rms([r.R for r in s] .- reference_at(ref, pol, [r.λ for r in s]))
                       for s in (select(filter(r -> r.g.Nx == Nx, res), :vectorial, pol)
                                 for Nx in Nxs)]
               for pol in (:TE, :TM))
    @printf("%8s %6s %12s %12s\n", "pixels", "slices", "RMS ΔR (TE)", "RMS ΔR (TM)")
    for (k, Nx) in enumerate(Nxs)
        @printf("%8d %6d %12.1e %12.1e\n", Nx, 3Nx ÷ 2, out[:TE][k], out[:TM][k])
    end
    (; Nx = Nxs, rms = out)
end

"""Iterations of each grid (rows: pixels, columns: slices), for one polarization."""
function iteration_table(res, pol; itmax)
    Nxs, nzs = sort(unique(r.g.Nx for r in res)), sort(unique(r.g.nz for r in res))
    println("$pol iterations (* : no convergence; ! : declared converged, |R+T-1| > 1e-3)")
    @printf("%8s", "pixels"); foreach(nz -> @printf("%8s", "nz=$nz"), nzs); println()
    for Nx in Nxs
        @printf("%8d", Nx)
        for nz in nzs
            r = only(filter(r -> r.pol === pol && r.g.Nx == Nx && r.g.nz == nz, res))
            mark = r.niter >= itmax ? "*" : abs(r.R + r.T - 1) > 1e-3 ? "!" : ""
            @printf("%8s", "$(r.niter)$mark")
        end
        println()
    end
end

"""RMS error of R in TM, walls cutting pixels (three treatments) and on pixel edges."""
function smoothing_table(ref, cut, aligned_res)
    Nx_cut = sort(unique(r.g.Nx for r in cut))
    err(s) = rms([r.R for r in s] .- reference_at(ref, :TM, [r.λ for r in s]))
    rms_cut = Dict(m => [err(select(filter(r -> r.g.Nx == Nx && r.g.smoothing === m, cut),
                                    :vectorial, :TM)) for Nx in Nx_cut]
                   for m in (:none, :iso, :aniso))
    Nx_al = filter(<(maximum(Nx_cut)), sort(unique(r.g.Nx for r in aligned_res)))
    rms_al = [err(select(filter(r -> r.g.Nx == Nx, aligned_res), :vectorial, :TM))
              for Nx in Nx_al]
    @printf("%8s %12s %12s %12s\n", "pixels", "staircase", "⟨ε⟩", "Kottke")
    for (k, Nx) in enumerate(Nx_cut)
        @printf("%8d %12.1e %12.1e %12.1e\n", Nx, rms_cut[:none][k], rms_cut[:iso][k],
                rms_cut[:aniso][k])
    end
    println("walls on pixel edges: ",
            join((@sprintf("%d pixels %.1e", n, e) for (n, e) in zip(Nx_al, rms_al)), ", "))
    (; cut = (; Nx = Nx_cut, rms = rms_cut), aligned = (; Nx = Nx_al, rms = rms_al))
end
