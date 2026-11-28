# Figures and tables of notebook 06 (warm start). Needs warmstart.jl and common.jl
# (PALETTE) included before.

const COLORS = PALETTE
const CODE_COLOR = Dict("FPSS" => COLORS[1], "FDTDX" => COLORS[2])

const CASE_LABEL = Dict(:unit => "unit cell", :diagonal => "diagonal 5 × 5",
                        :random => "random 10 × 10")

"""Ratio of the mean cold to the mean warm products over the steps of each sequence,
against the step, for each case (`results`: case => δ => result)."""
function gain_figure(results)
    δs = sort(unique(δ for r in values(results) for δ in keys(r)))
    fig = Figure(size = (800, 520))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10,
              xlabel = "δ, standard deviation of the turn of each pillar (degrees)",
              ylabel = "products, cold / warm", title = "gain of the warm start",
              xticks = (δs, [@sprintf("%g", δ) for δ in δs]),
              yticks = ([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]))
    for (k, case) in enumerate((:unit, :diagonal, :random))
        r = results[case]
        x = sort(collect(keys(r)))
        y = [step_mean(r[δ]["cold_products"]) / step_mean(r[δ]["warm_products"])
             for δ in x]
        scatterlines!(ax, x, y; color = COLORS[k], markersize = 12, linewidth = 2,
                      label = CASE_LABEL[case])
    end
    hlines!(ax, [1.0]; color = :gray, linestyle = :dash)
    ylims!(ax, 0.9, 20)
    axislegend(ax; position = :rt)
    fig
end

"""Time of a solve (input along x) on the random 10 × 10 supercell: FPSS from the
previous solution against the step, FPSS from a zero state and FDTDX as lines."""
function random_time_figure(r, t_fpss_cold, t_fdtdx)
    x = sort(collect(keys(r)))
    fig = Figure(size = (800, 520))
    ax = Axis(fig[1, 1]; xscale = log10,
              xlabel = "δ, standard deviation of the turn of each pillar (degrees)",
              ylabel = "time of a solve, one input polarization (s)",
              title = "random 10 × 10 supercell, GPU",
              xticks = (x, [@sprintf("%g", δ) for δ in x]))
    scatterlines!(ax, x, [step_mean(r[δ]["warm_time"]) for δ in x];
                  color = CODE_COLOR["FPSS"], markersize = 12, linewidth = 2,
                  label = "FPSS, from the previous solution")
    hlines!(ax, [t_fpss_cold]; color = CODE_COLOR["FPSS"], linestyle = :dash,
            label = "FPSS, from zero")
    hlines!(ax, [t_fdtdx]; color = CODE_COLOR["FDTDX"], linewidth = 2,
            label = "FDTDX, from zero")
    xlims!(ax, minimum(x) / 1.5, maximum(x) * 1.5)
    ylims!(ax, 0, 1.15 * t_fpss_cold)
    axislegend(ax; position = :lt)
    fig
end

"""Means over the steps of each sequence: products from zero and from the previous
solution, their ratio, time of a warm solve, and the largest difference of the zero
order with the cold solve."""
function warm_table(results)
    @printf("%-16s %7s %12s %12s %7s %14s %10s\n", "", "step", "products", "products",
            "gain", "time, warm", "max |ΔT|")
    @printf("%-16s %7s %12s %12s %7s %14s %10s\n", "", "(deg)", "from zero",
            "warm", "", "(s)", "")
    for case in (:unit, :diagonal, :random), δ in sort(collect(keys(results[case])))
        r = results[case][δ]
        cold, warm = step_mean(r["cold_products"]), step_mean(r["warm_products"])
        dT = filter(isfinite, r["dT"][2:end])
        @printf("%-16s %7g %12.0f %12.0f %7.1f %14.1f %10.0e\n", CASE_LABEL[case], δ,
                cold, warm, cold / warm, step_mean(r["warm_time"]),
                isempty(dT) ? NaN : maximum(dT))
    end
end
