# Computation, figures and tables of the tomography notebooks (01, 02), after
# tomography.jl. The notebook defines, before calling these functions:
#   DEVICE  (:cpu or :gpu), device (identity or CUDA.cu),
#   CASES   Dict id => (; phantom, window, models, settings...), see case_settings.

using CairoMakie
using JSON
using Markdown
using Printf
using Serialization

# ---------------------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------------------

"""
Settings of a case from its entry in CASES: phantom (with its mirror, mirror_gap µm above
it), window (index in phantoms.toml), incidence (tilt_deg, rounded to an order of the
window), models, and the numerical parameters (the other keys, see numerics). `overrides`,
a Dict model => settings, gives some models their own settings (gauge, filter, solver),
the absorber, the incidence and the pupil staying those of the case.
"""
function case_settings(id)
    spec = CASES[id]
    ph = load_phantom(spec.phantom)
    W, N = ph.windows[spec.window]
    gap = get(spec, :mirror_gap, nothing)
    isnothing(gap) || (ph = mirror_phantom(ph, gap))
    tilt = tilt_order(ph, W, get(spec, :tilt_deg, 0.0))
    own = (:phantom, :window, :mirror_gap, :tilt_deg, :models, :overrides)
    num = numerics(; NamedTuple{filter(k -> !(k in own), keys(spec))}(spec)..., device,
                   tilt, graph = DEVICE === :gpu)
    overrides = get(spec, :overrides, Dict{Symbol, Any}())
    for o in values(overrides)
        isempty(intersect(keys(o), (:absorber, :absorber_nepers, :tilt, :na))) ||
            error("overrides cannot change the absorber, the incidence or the pupil")
    end
    model_num = Dict(m => merge(num, get(overrides, m, (;))) for m in spec.models)
    (; id, ph, W, N, gap, tilt, num, model_num, models = spec.models)
end

const COMPUTED = Dict{Symbol, Any}()    # the cases computed by the notebook

"""
Reference and models of a case: (; settings..., ref, res, n_xz, n_xz_max, n_xy_max), with
n_xz the index on the plane y = 0 and n_xz_max, n_xy_max its largest values along y and
z. The results (arrays and numbers only, so that another session can read them) are kept
in data/ with the settings of the case; a file that cannot be read is recomputed.
"""
compute(id; force::Bool = false) = (COMPUTED[id] = compute_case(id; force))

function compute_case(id; force::Bool = false)
    c = case_settings(id)
    key = JSON.json((; id, spec = CASES[id], format = 6, c.num.graph))
    path = joinpath(DATA, "tomography_$id.jls")
    if !force && isfile(path) && isfile(path * ".json") && read(path * ".json", String) == key
        stored = try
            deserialize(path)
        catch
            nothing
        end
        if !isnothing(stored)
            println("$id: results of an earlier run with the same settings")
            return (; c..., stored...)
        end
    end
    println("\n=== $id")
    tag = @sprintf("%s_W%g_N%d_m%d%s", c.ph.name, c.W, c.N, c.tilt,
                   isnothing(c.gap) ? "" : "_mirror")
    ref = run_reference("tomo_mstm.py",
                        (; phantom = c.ph.name, c.W, c.N, c.tilt, mirror_gap = c.gap);
                        output = "tomo_mstm_$tag.npz")
    # Models grouped by settings; one voxelization per slice thickness
    voxels = Dict{Any, Any}()
    voxels_of(num) = get!(() -> voxelize(c.ph, c.W, c.N, num), voxels,
                          (num.dz, num.supersample))
    res = Dict{Symbol, Any}()
    for num in unique(values(c.model_num))
        models = [m for m in c.models if c.model_num[m] == num]
        ε = voxels_of(num)
        warm_up(c.ph, c.W, c.N, num, ε; models)
        merge!(res, run_models(c.ph, c.W, c.N, num, ε; models))
    end
    ε = voxels_of(c.num)
    n = sqrt.(ε)
    stored = (; ref, res, n_xz = n[:, c.N ÷ 2 + 1, :],
              n_xz_max = dropdims(maximum(n; dims = 2); dims = 2),
              n_xy_max = dropdims(maximum(n; dims = 3); dims = 3))
    mkpath(DATA)
    serialize(path, stored)
    write(path * ".json", key)
    (; c..., stored...)
end

# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------

const COLORS = Dict(:mstm => :black, :BPM => :steelblue, :BPMt => :dodgerblue,
                    :T1 => :darkorange, :sS => :goldenrod, :sSN => :goldenrod,
                    :S1 => :mediumpurple, :S2 => :seagreen, :S => :firebrick,
                    :SN => :firebrick)

theta(c) = asind(sin_tilt(c.ph, c.W, c.tilt))

"""
The sample and the planes of the comparison: the section y = 0 of the voxels, or with
`projection = true` the largest index along y (plane xz) and along z (plane xy), which
shows inclusions off the plane y = 0.
"""
function sample_section(c; projection::Bool = false)
    (; ph, W, N) = c
    x = collect(window_axis(W, N))
    n_xz = projection ? c.n_xz_max : c.n_xz
    nz = size(n_xz, 2)
    z = ph.z_in .+ ((1:nz) .- 0.5) .* ((ph.z_out - ph.z_in) / nz)
    half = ph.radius + 2
    top = is_mirror(ph) ? ph.z_out + 1.0 : ph.z_out + 0.8
    crange = (ph.n_medium, maximum(s.n for s in ph.spheres))
    fig = Figure(size = projection ? (1250, 560) : (720, 560))
    ax = Axis(fig[1, 1]; xlabel = "x (µm)", ylabel = "z (µm)", aspect = DataAspect(),
              title = projection ? "largest index along y" : "section y = 0 of the voxels")
    hm = heatmap!(ax, x, z, n_xz; colormap = :Blues, colorrange = crange)
    hlines!(ax, [ph.z_in]; color = :firebrick, linestyle = :dash, linewidth = 2)
    text!(ax, -half + 0.1, ph.z_in - 0.1; text = "R compared here", color = :firebrick,
          align = (:left, :top))
    if is_mirror(ph)
        poly!(ax, Rect2f(-half, ph.z_out, 2half, 0.4); color = :gray50)
        text!(ax, -half + 0.1, ph.z_out + 0.45; text = "perfect mirror", color = :gray30,
              align = (:left, :bottom))
    else
        hlines!(ax, [ph.z_out]; color = :firebrick, linestyle = :dash, linewidth = 2)
        text!(ax, -half + 0.1, ph.z_out + 0.1; text = "T compared here",
              color = :firebrick, align = (:left, :bottom))
    end
    θ = theta(c)
    text!(ax, 0, ph.z_in - 0.6;
          text = θ == 0 ? "incident plane wave ↑" :
                 @sprintf("incident plane wave, θ = %.0f° in the plane xz", θ),
          align = (:center, :top))
    xlims!(ax, -half, half)
    ylims!(ax, ph.z_in - 1.6, top)
    if projection
        ax2 = Axis(fig[1, 2]; xlabel = "x (µm)", ylabel = "y (µm)", aspect = DataAspect(),
                   title = "largest index along z")
        heatmap!(ax2, x, x, c.n_xy_max; colormap = :Blues, colorrange = crange)
        xlims!(ax2, -half, half)
        ylims!(ax2, -half, half)
    end
    Colorbar(fig[1, projection ? 3 : 2], hm; label = "refractive index")
    Label(fig[0, :], ph.description; fontsize = 17)
    fig
end

"""The x component of a field of the polarization x, seen through the pupil."""
main_field(c, A) = seen(A[1, 1, :, :], c.ph, c.W, c.N, c.num)

reference_field(c, which) = main_field(c, c.ref[which === :T ? "T" : "R"])
model_field(c, m, which) = main_field(c, getproperty(c.res[m], which))

"""Whether a model computes a reflected field (the forward ones do in front of a mirror)."""
reflects(c, m) = is_mirror(c.ph) || m in (:S1, :S2, :S, :SN, :sS, :sSN)

"""Errors of the models of a case (rms over the two polarizations), by model."""
case_errors(c) = Dict(m => rms_errors(c.res[m], c.ref, c.ph, c.W, c.N, c.num)
                      for m in c.models)

"""Incident amplitude of the main component (x) for the polarization x: cos θ."""
incident_amplitude(c) = polarization_vectors(sin_tilt(c.ph, c.W, c.tilt))[1, 1]

"""
The field shown for MSTM: the scattered part |T - E_inc| for T, |R| for R; the errors
are relative to its largest value.
"""
shown_field(c, which, E_ref) =
    which === :T ? abs.(E_ref .- incident_amplitude(c)) : abs.(E_ref)

const ERROR_RANGE = (1e-4, 1.0)    # relative errors shown, logarithmic scale

"""
Half-width (µm) of the maps: the object and its surroundings at normal incidence, the
whole compared region (inside the absorbing bands) at oblique incidence, where the
scattered light drifts sideways.
"""
map_half(c) = c.tilt == 0 ? c.ph.radius + 1.5 : c.W / 2 - c.num.absorber

"""
The field of MSTM (scattered part for T) and the relative error of each model,
|E − E_MSTM| / max |E_MSTM|, on a common logarithmic scale; the error in the pupil of each
model in its title.
"""
function field_maps(c; which = :T, models = c.models, half = map_half(c))
    (; W, N) = c
    x = collect(window_axis(W, N))
    keep = findall(abs.(x) .<= half)
    xs = x[keep]
    crop(F) = F[keep, keep]
    E_ref = crop(reference_field(c, which))
    shown = shown_field(c, which, E_ref)
    scale = maximum(shown)
    e = case_errors(c)
    ncol = 4
    nrow = cld(1 + length(models), ncol)
    fig = Figure(size = (1350, 320 * nrow + 30))
    cell(k) = fig[fldmod1(k, ncol)...]
    axis(k, title) = Axis(cell(k); title, aspect = DataAspect(),
                          xlabel = k > (nrow - 1) * ncol ? "x (µm)" : "",
                          ylabel = mod1(k, ncol) == 1 ? "y (µm)" : "")
    ax = axis(1, which === :T ? "MSTM: scattered field |T − E_inc|" :
                 "MSTM: reflected field |R|")
    hm = heatmap!(ax, xs, xs, shown; colormap = :viridis)
    hme = nothing
    for (k, m) in enumerate(models)
        err = abs.(crop(model_field(c, m, which)) .- E_ref) ./ scale
        v = getproperty(e[m], which)
        ax = axis(k + 1, @sprintf("%s: error %s", MODEL_LABELS[m], percent(v)))
        hme = heatmap!(ax, xs, xs, clamp.(err, ERROR_RANGE...); colormap = :inferno,
                       colorscale = log10, colorrange = ERROR_RANGE)
    end
    Colorbar(fig[1:nrow, ncol + 1], hm; label = "MSTM (incident amplitude 1)")
    Colorbar(fig[1:nrow, ncol + 2], hme; label = "|E − E_MSTM| / max |E_MSTM|",
             scale = log10)
    fig
end

"""
Along y = 0: the field of MSTM, and the relative error |E − E_MSTM| / max |E_MSTM| of each
model (complex: amplitude and phase).
"""
function profiles(c; which = :T, models = c.models)
    (; W, N, num) = c
    x = collect(window_axis(W, N))
    keep = findall(abs.(x) .<= W / 2 - num.absorber)
    xk = x[keep]
    j = N ÷ 2 + 1
    E_ref = reference_field(c, which)[keep, j]
    shown = shown_field(c, which, E_ref)
    scale = maximum(shown)
    fig = Figure(size = (1350, 450))
    ax1 = Axis(fig[1, 1]; xlabel = "x (µm)", title = "MSTM along y = 0",
               ylabel = which === :T ? "|T − E_inc|" : "|R|")
    ax2 = Axis(fig[1, 2]; xlabel = "x (µm)", yscale = log10,
               title = "relative error |E − E_MSTM| / max |E_MSTM| along y = 0")
    lines!(ax1, xk, shown; color = :black, linewidth = 3)
    for m in models
        E = model_field(c, m, which)[keep, j]
        err = max.(abs.(E .- E_ref) ./ scale, 1e-6)
        lines!(ax2, xk, err; color = COLORS[m], linewidth = 2, label = MODEL_LABELS[m])
    end
    Legend(fig[1, 3], ax2; framevisible = false)
    fig
end

# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------

function percent(v)
    !isfinite(v) || v > 10 ? "diverges" :
    v < 0.01 ? @sprintf("%.2f %%", 100v) : v < 0.1 ? @sprintf("%.1f %%", 100v) :
    @sprintf("%.0f %%", 100v)
end

"""Description of a model, with its reference index and filter when it has its own."""
function model_description(c, m)
    desc = is_mirror(c.ph) && m in (:BPM, :BPMt, :T1) ?
           MODEL_DESCRIPTIONS[m] * ", double pass" : MODEL_DESCRIPTIONS[m]
    num = c.model_num[m]
    m in (:BPM, :BPMt) && return desc
    n0 = m in (:S, :sS) ? string(gauge(c.ph, num)) : string(c.ph.n_medium)
    desc * ", n0 = $n0" * (num.kcut > 0 ? @sprintf(", filter %g k", num.kcut) : "")
end

"""Errors, iterations and times of the models of a case."""
function error_table(c; models = c.models)
    e = case_errors(c)
    mirror = is_mirror(c.ph)
    header = mirror ? "| model | what it is | error on R | iterations | time (s) |" :
             "| model | what it is | error on T | error on R | iterations | time (s) |"
    lines = [header, "|" * repeat(" --- |", mirror ? 5 : 6)]
    for m in models
        r = c.res[m]
        R = reflects(c, m) ? percent(e[m].R) : "none"
        cols = mirror ? [R] : [percent(e[m].T), R]
        push!(lines, "| $(MODEL_LABELS[m]) | $(model_description(c, m)) | " *
                     join(cols, " | ") * " | $(r.niter) | $(@sprintf("%.2f", r.time)) |")
    end
    Markdown.parse(join(lines, "\n"))
end

"""
Errors on the transmitted field for each incident polarization: x, which is p at oblique
incidence (in the plane of incidence), and y, which is s.
"""
function polarization_table(c; models = c.models)
    e = case_errors(c)
    lines = ["| model | p (in the plane of incidence) | s (perpendicular) |",
             "| --- | --- | --- |"]
    for m in models
        push!(lines, "| $(MODEL_LABELS[m]) | $(percent(e[m].T_p)) | $(percent(e[m].T_s)) |")
    end
    Markdown.parse(join(lines, "\n"))
end

"""
Errors of the converged vectorial solution (vFPSS-S) against the lateral pixel, for the
computed cases among `ids`, in this order.
"""
function pixel_table(ids)
    lines = ["| case | pixel (nm) | error on T | error on R |", "| --- | --- | --- | --- |"]
    for id in filter(in(keys(COMPUTED)), ids)
        c = COMPUTED[id]
        m = :SN in c.models ? :SN : :S
        e = case_errors(c)[m]
        pixel = round(Int, 1000 * c.W / c.N)
        push!(lines, "| $(c.ph.description) | $pixel | $(percent(e.T)) | $(percent(e.R)) |")
    end
    Markdown.parse(join(lines, "\n"))
end

"""
Errors of every computed case of `order`: T relative to the scattered field, R relative
to itself ("none": the model has no reflected field); `columns`: the models, :SN standing
for the converged vFPSS-S (Neumann or Krylov) and :sSN for sFPSS-S.
"""
function summary_table(order; columns = (:BPM, :T1, :sSN, :S1, :S2, :SN))
    lines = ["| case | " * join((MODEL_LABELS[m] for m in columns), " | ") * " |",
             "|" * repeat(" --- |", 1 + length(columns))]
    for id in filter(in(keys(COMPUTED)), order)
        c = COMPUTED[id]
        e = case_errors(c)
        mirror = is_mirror(c.ph)
        function cell(m)
            k = m === :SN && !(m in c.models) ? :S :
                m === :sSN && !(m in c.models) ? :sS : m
            k in c.models || return "—"
            T = "T " * percent(e[k].T)
            R = reflects(c, k) ? "R " * percent(e[k].R) : "R none"
            mirror ? R : "$T, $R"
        end
        θ = theta(c)
        name = c.ph.description * (θ > 0 ? @sprintf(", θ = %.0f°", θ) : "") *
               (mirror ? ", below the mirror" : "")
        push!(lines, "| $name | " * join((cell(m) for m in columns), " | ") * " |")
    end
    Markdown.parse(join(lines, "\n"))
end
