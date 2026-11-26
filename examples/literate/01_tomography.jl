# # Samples of optical diffraction tomography
#
# The tomography samples of the paper: spheres in water (n = 1.33) at λ0 = 532 nm, a
# homogeneous sphere, a model cell, a polystyrene bead and a cluster of beads, alone or
# 0.25 µm below a perfect mirror. Each is solved by the models of the hierarchy (the
# truncations vFPSS-S0 and S1, the converged solution vFPSS-S), by the forward SSNP and
# by the beam propagation method, and their fields on the planes 1 µm before and behind
# the object are compared with the multiple-sphere T-matrix solution of MSTM.
#
# Every row of the tables of the paper is defined below with its settings. By default,
# the notebook computes the sphere at normal incidence, alone and below the mirror, which
# a CPU handles; `ROWS = :all` computes every row, which is meant for a GPU (the large
# windows at oblique incidence need several GB of memory). The results are kept in
# `data/` with their settings: a later run reads them back.
#
# Differences with the runs of the paper: the mirror is the `Mirror` of FPSS (reflection
# exactly -1) instead of a medium of permittivity -10⁸ (-1 to 3×10⁻⁴), and the voxels are
# painted by the smoothing of FPSS, which may differ from the paper on a few sub-samples
# that fall exactly on a sphere. Both change the errors far below their own size.

const DEVICE = :cpu       # :gpu with a CUDA GPU (add CUDA to examples/Project.toml)
const ROWS = :default     # :all: every row of the tables of the paper
const WARMUP = false      # true: each model runs twice, for times without compilation

using CairoMakie
using Markdown
using Printf
using Serialization
include("common.jl")
include(joinpath("tomography", "tomography.jl"))
if DEVICE === :gpu
    using CUDA
end
device = DEVICE === :gpu ? CUDA.cu : identity

set_theme!(fontsize = 9, Axis = (; xgridvisible = false, ygridvisible = false,
                                 titlefont = :regular, titlesize = 9))
const WIDTH = 453.6       # width of the figures, points (6.3 in)
mkpath(joinpath(EXAMPLES, "figures"))
save_figure(name, fig) = save(joinpath(EXAMPLES, "figures", "$name.pdf"), fig;
                              pt_per_unit = 1)

# ## The samples
#
# Outlines of the spheres projected on the plane y = 0, shaded by index; the planes
# z_in and z_out where the fields are compared (dashed); the incident wave (arrow). (e)
# The sphere below the mirror at oblique incidence, with the absorbing bands of the
# window (gray).

function draw_sample!(ax, ph; mirror_gap = nothing, tilt_deg = 0.0, bands = 0.0)
    shade(n) = cgrad(:Blues)[0.15 + 0.85 * (n - ph.n_medium) / (1.6 - ph.n_medium)]
    half = ph.radius + 0.8
    for s in sort(ph.spheres; by = s -> -s.r)
        poly!(ax, Circle(Point2f(s.c[1], s.c[3]), s.r); color = shade(s.n),
              strokecolor = :gray25, strokewidth = 0.6)
    end
    lines!(ax, [-half, half], fill(ph.z_in, 2); color = :firebrick, linestyle = :dash,
           linewidth = 0.8)
    if isnothing(mirror_gap)
        lines!(ax, [-half, half], fill(ph.z_out, 2); color = :firebrick,
               linestyle = :dash, linewidth = 0.8)
    else
        z_m = maximum(s.c[3] + s.r for s in ph.spheres) + mirror_gap
        poly!(ax, Rect2f(-half, z_m, 2half, 0.45); color = :gray45)
    end
    for x0 in (-half, half - bands)
        bands > 0 && poly!(ax, Rect2f(x0, -7.4, bands, 14.0); color = (:gray60, 0.35))
    end
    θ = deg2rad(tilt_deg)
    tip = Point2f(tilt_deg == 0 ? 0 : -1.0, ph.z_in - 0.2)
    tail = tip - 1.6f0 * Point2f(sin(θ), cos(θ))
    lines!(ax, [tail, tip]; color = :black, linewidth = 1.0)
    scatter!(ax, tip; marker = :utriangle, markersize = 7, rotation = -θ,
             color = :black)
    xlims!(ax, -half, half)
    ylims!(ax, -7.4, 6.6)
    half
end

let names = ("sphere", "cell", "bead", "beads"),
    titles = ("Sphere", "Cell", "Bead", "Cluster")
    phs = [load_phantom(n) for n in names]
    widths = [2 * (ph.radius + 0.8) for ph in (phs..., phs[1])]
    fig = Figure(size = (WIDTH, 175))
    for (k, (ph, title)) in enumerate(zip(phs, titles))
        ax = Axis(fig[1, k]; title, xlabel = "x (µm)", ylabel = k == 1 ? "z (µm)" : "",
                  yticklabelsvisible = k == 1, aspect = DataAspect())
        draw_sample!(ax, ph)
        text!(ax, 0.05, 0.02; text = "($('a' + k - 1))", space = :relative,
              font = :bold, fontsize = 8)
    end
    ax = Axis(fig[1, 5]; title = "On a mirror", xlabel = "x (µm)",
              yticklabelsvisible = false, aspect = DataAspect())
    draw_sample!(ax, mirror_phantom(phs[1], 0.25); mirror_gap = 0.25, tilt_deg = 30,
                 bands = 0.5)
    text!(ax, 0.05, 0.02; text = "(e)", space = :relative, font = :bold, fontsize = 8)
    for (k, w) in enumerate(widths)
        colsize!(fig.layout, k, Auto(w))
    end
    colgap!(fig.layout, 6)
    save_figure("tomo_samples", fig)
    fig
end

# ## Runs
#
# Each run solves one sample in one configuration with some models. Its settings
# override the defaults of `numerics` (tomography/tomography.jl): slices of 20 nm, every
# plane stored, Strang splitting, real gauge n0 = 1.33, no filter, GMRES-DR(40) with
# its basis in half precision, relative tolerance 10⁻⁴, Neumann iterations to 10⁻³, pupil
# of numerical aperture 1.2. `window` is the index of the window (W, N) of the sample in
# phantoms.toml, `absorber` the width (µm) of the absorbing bands, `kcut` the filter
# |k⊥| ≤ kcut·k of the truncations in the real gauge.

const BEAD = (; n0_re = 1.33, gauge_im = 0.1, dz = 0.01, step = 2, solver = "bicgstab",
              itmax = 1500)
const KRYLOV = (; n0_re = 1.33, gauge_im = 0.02, solver = "bicgstab", itmax = 1500)
const RUNS = Dict(
    ## Transmission, normal incidence
    :sphere => (; phantom = "sphere", window = 2, absorber = 2.0,
                models = [:SN, :S1, :S0, :T0, :BPM]),
    :cell => (; phantom = "cell", window = 3, absorber = 3.0, kcut = 1.0,
              models = [:S1, :S0, :T0, :BPM]),
    :cell_S => (; phantom = "cell", window = 3, absorber = 3.0, step = 2, KRYLOV...,
                models = [:S]),
    :bead => (; phantom = "bead", window = 4, absorber = 2.0, BEAD...,
              models = [:S, :T0, :BPM]),
    :beads => (; phantom = "beads", window = 1, absorber = 2.0, BEAD...,
               models = [:S, :T0, :BPM]),
    ## Transmission, oblique incidence
    :sphere40 => (; phantom = "sphere", window = 3, tilt_deg = 40, absorber = 3.0,
                  kcut = 1.0, models = [:S1, :S0, :sSN, :T0, :BPMt]),
    :sphere40_S => (; phantom = "sphere", window = 3, tilt_deg = 40, absorber = 3.0,
                    KRYLOV..., models = [:S]),
    :sphere60 => (; phantom = "sphere", window = 4, tilt_deg = 60, absorber = 3.0,
                  kcut = 1.0, models = [:SN, :S1, :S0, :sSN, :T0, :BPMt]),
    :cell30 => (; phantom = "cell", window = 4, tilt_deg = 30, dz = 0.04, absorber = 3.0,
                kcut = 1.0, models = [:S1, :S0, :sSN, :T0, :BPMt]),
    :cell60 => (; phantom = "cell", window = 5, tilt_deg = 60, dz = 0.04, absorber = 3.0,
                kcut = 0.99, models = [:S1, :S0, :T0, :BPMt]),
    :cell60_S => (; phantom = "cell", window = 5, tilt_deg = 60, dz = 0.04, step = 2,
                  absorber = 3.0, KRYLOV..., models = [:S]),
    :bead30 => (; phantom = "bead", window = 2, tilt_deg = 30, absorber = 2.0, BEAD...,
                models = [:S, :T0, :BPMt]),
    ## In front of a mirror
    :sphere_mirror => (; phantom = "sphere", window = 2, mirror_gap = 0.25,
                       absorber = 2.0, models = [:SN, :S1, :S0, :T0, :BPM]),
    :sphere30_mirror => (; phantom = "sphere", window = 4, tilt_deg = 30,
                         mirror_gap = 0.25, absorber = 3.0, kcut = 1.0,
                         models = [:S1, :S0, :T0, :BPMt]),
    :cell_mirror => (; phantom = "cell", window = 3, mirror_gap = 0.25, absorber = 3.0,
                     kcut = 1.0, models = [:S1, :S0, :T0, :BPM]),
    :cell_mirror_S => (; phantom = "cell", window = 3, mirror_gap = 0.25, absorber = 3.0,
                       step = 2, KRYLOV..., models = [:S]),
    :bead_mirror => (; phantom = "bead", window = 4, mirror_gap = 0.25, absorber = 3.0,
                     BEAD..., solver = "gmresdr40_f16", itmax = 1000,
                     models = [:S, :BPM]),
    :bead_mirror_T0 => (; phantom = "bead", window = 4, mirror_gap = 0.25,
                        absorber = 2.0, BEAD..., models = [:T0]),
    :bead30_mirror => (; phantom = "bead", window = 2, tilt_deg = 30, mirror_gap = 0.25,
                       absorber = 2.0, BEAD..., models = [:S, :T0, :BPMt]),
    :beads_mirror => (; phantom = "beads", window = 1, mirror_gap = 0.25,
                      absorber = 2.0, BEAD..., models = [:S, :T0, :BPM]),
)

# The rows of the tables: the run and the model of each column. Transmission: S0, S1, S,
# SSNP, BPM, then the run of the reflected field; mirror: S0, S1, S, SSNP, rMSBP;
# polarization: BPM, SSNP, sFPSS-S, vFPSS-S1, each for p and s.

const TRANSMISSION = [
    ("Sphere", (:sphere, :S0), (:sphere, :S1), (:sphere, :SN), (:sphere, :T0),
     (:sphere, :BPM), (:sphere, :SN)),
    ("Sphere", (:sphere40, :S0), (:sphere40, :S1), (:sphere40_S, :S), (:sphere40, :T0),
     (:sphere40, :BPMt), (:sphere40_S, :S)),
    ("Sphere", (:sphere60, :S0), (:sphere60, :S1), (:sphere60, :SN), (:sphere60, :T0),
     (:sphere60, :BPMt), (:sphere60, :SN)),
    ("Cell", (:cell, :S0), (:cell, :S1), (:cell_S, :S), (:cell, :T0), (:cell, :BPM),
     (:cell_S, :S)),
    ("Cell", (:cell30, :S0), (:cell30, :S1), nothing, (:cell30, :T0), (:cell30, :BPMt),
     (:cell30, :S1)),
    ("Cell", (:cell60, :S0), (:cell60, :S1), (:cell60_S, :S), (:cell60, :T0),
     (:cell60, :BPMt), (:cell60_S, :S)),
    ("Bead", nothing, nothing, (:bead, :S), (:bead, :T0), (:bead, :BPM), (:bead, :S)),
    ("Bead", nothing, nothing, (:bead30, :S), (:bead30, :T0), (:bead30, :BPMt),
     (:bead30, :S)),
    ("Beads", nothing, nothing, (:beads, :S), (:beads, :T0), (:beads, :BPM),
     (:beads, :S)),
]
const MIRROR = [
    ("Sphere", (:sphere_mirror, :S0), (:sphere_mirror, :S1), (:sphere_mirror, :SN),
     (:sphere_mirror, :T0), (:sphere_mirror, :BPM)),
    ("Sphere", (:sphere30_mirror, :S0), (:sphere30_mirror, :S1), nothing,
     (:sphere30_mirror, :T0), (:sphere30_mirror, :BPMt)),
    ("Cell", (:cell_mirror, :S0), (:cell_mirror, :S1), (:cell_mirror_S, :S),
     (:cell_mirror, :T0), (:cell_mirror, :BPM)),
    ("Bead", nothing, nothing, (:bead_mirror, :S), (:bead_mirror_T0, :T0),
     (:bead_mirror, :BPM)),
    ("Bead", nothing, nothing, (:bead30_mirror, :S), (:bead30_mirror, :T0),
     (:bead30_mirror, :BPMt)),
    ("Beads", nothing, nothing, (:beads_mirror, :S), (:beads_mirror, :T0),
     (:beads_mirror, :BPM)),
]
const POLARIZATION = [
    ("Sphere", (:sphere40, :BPMt), (:sphere40, :T0), (:sphere40, :sSN), (:sphere40, :S1)),
    ("Sphere", (:sphere60, :BPMt), (:sphere60, :T0), (:sphere60, :sSN), (:sphere60, :S1)),
    ("Cell", (:cell30, :BPMt), (:cell30, :T0), (:cell30, :sSN), (:cell30, :S1)),
    ("Cell", (:cell60, :BPMt), (:cell60, :T0), nothing, (:cell60, :S1)),
]

cells(rows) = [c for row in rows for c in row[2:end] if !isnothing(c)]
selected = ROWS === :all ? sort(collect(keys(RUNS))) : [:sphere, :sphere_mirror]
println("runs: ", join(selected, ", "))

# One run: the MSTM reference (computed once by `references/tomo_mstm.py`), the models,
# and a summary of the results (errors, times, profiles and spectra of the errors),
# kept in `data/` with the settings of the run.

function run_settings(id)
    spec = RUNS[id]
    ph = load_phantom(spec.phantom)
    W, N = ph.windows[spec.window]
    tilt = tilt_order(ph, W, get(spec, :tilt_deg, 0.0))
    gap = get(spec, :mirror_gap, nothing)
    isnothing(gap) || (ph = mirror_phantom(ph, gap))
    own = (:phantom, :window, :tilt_deg, :mirror_gap, :models)
    num = numerics(; NamedTuple{filter(k -> !(k in own), keys(spec))}(spec)..., device, tilt)
    (; ph, W, N, tilt, gap, num, models = spec.models)
end

function summarize(id, res, ref, s)
    (; ph, W, N, num) = s
    j = N ÷ 2 + 1
    models = Dict{Symbol, Any}()
    k = nothing
    for (m, r) in res
        k, spec_R = error_spectrum(r, ref, ph, W, N, num; which = :R)
        spec_T = haskey(ref, "T") ? last(error_spectrum(r, ref, ph, W, N, num)) : nothing
        models[m] = (; rms_errors(r, ref, ph, W, N, num)..., time = r.time,
                     niter = r.niter, T_line = r.T[1, 1, :, j], R_line = r.R[1, 1, :, j],
                     spec_T, spec_R)
    end
    (; id, phantom = ph.name, W, N, nz = n_slices(ph, num),
     theta = asind(sin_tilt(ph, W, num.tilt)), mirror = is_mirror(ph),
     settings = Base.structdiff(num, (; device = nothing)), gauge = string(gauge(ph, num)),
     x = collect(window_axis(W, N)), k,
     mstm_T = haskey(ref, "T") ? ref["T"][1, 1, :, j] : nothing,
     mstm_R = ref["R"][1, 1, :, j], models)
end

function compute_run(id; force::Bool = false)
    s = run_settings(id)
    key = JSON.json((; id, spec = RUNS[id], T = string(s.num.T)))
    path = joinpath(DATA, "tomography_$id.jls")
    if !force && isfile(path) && isfile(path * ".json") && read(path * ".json", String) == key
        println("$id: results of an earlier run with the same settings")
        return deserialize(path)
    end
    println("\n=== $id")
    tag = @sprintf("%s_W%g_N%d_m%d%s", s.ph.name, s.W, s.N, s.tilt,
                   isnothing(s.gap) ? "" : "_mirror")
    ref = run_reference("tomo_mstm.py",
                        (; phantom = s.ph.name, s.W, s.N, s.tilt, mirror_gap = s.gap);
                        output = "tomo_mstm_$tag.npz")
    res = run_models(s.ph, s.W, s.N, s.num; s.models, warmup = WARMUP)
    summary = summarize(id, res, ref, s)
    mkpath(DATA)
    serialize(path, summary)
    write(path * ".json", key)
    summary
end

results = Dict(id => compute_run(id) for id in selected);

# ## Tables
#
# Errors in units of 10⁻³ in the pupil, root mean square over the two incident
# polarizations (x and y, which are p and s at oblique incidence): transmitted field
# relative to the scattered field, ‖T - T_ref‖/‖T_ref - 1‖, reflected field relative to
# the reference. A row appears once its runs are computed; best value in bold.

function value(c, key)
    isnothing(c) && return nothing
    run, model = c
    haskey(results, run) || return missing
    getproperty(results[run].models[model], key)
end

function fmt(v)
    isnothing(v) && return ""
    !isfinite(v) || v > 10 ? "div." : v > 1 ? ">10³" :
        (x = 1e3 * v; x < 10 ? @sprintf("%.1f", x) : @sprintf("%.0f", x))
end

function bold_best(values)
    finite = [v for v in values if !isnothing(v) && isfinite(v)]
    best = isempty(finite) ? nothing : minimum(finite)
    [v === best ? "**$(fmt(v))**" : fmt(v) for v in values]
end

angle_of(row) = round(Int, results[first(first(c for c in row[2:end] if !isnothing(c)))].theta)
complete(row) = all(c -> isnothing(c) || haskey(results, first(c)), row[2:end])

function markdown_table(header, rows)
    lines = ["| " * join(header, " | ") * " |", "|" * repeat(" --- |", length(header))]
    append!(lines, ["| " * join(r, " | ") * " |" for r in rows])
    Markdown.parse(join(lines, "\n"))
end

let rows = [[label, string(angle_of(row)),
             bold_best([value(c, :T) for c in row[2:6]])...,
             fmt(value(row[7], :R))]
            for (label, row) in ((r[1], r) for r in TRANSMISSION) if complete(row)]
    markdown_table(["Object", "θ (°)", "vFPSS-S0", "vFPSS-S1", "vFPSS-S", "SSNP", "BPM",
                    "Reflected (vFPSS)"], rows)
end

#-

let rows = [[label, string(angle_of(row)), bold_best([value(c, :R) for c in row[2:6]])...]
            for (label, row) in ((r[1], r) for r in MIRROR) if complete(row)]
    markdown_table(["Object", "θ (°)", "vFPSS-S0", "vFPSS-S1", "vFPSS-S", "SSNP",
                    "rMSBP"], rows)
end

# Errors on the transmitted field at oblique incidence for each incident polarization,
# in the plane of incidence (p) and perpendicular to it (s).

let rows = [[label, string(angle_of(row)),
             (fmt(value(c, k)) for c in row[2:5] for k in (:T_p, :T_s))...]
            for (label, row) in ((r[1], r) for r in POLARIZATION) if complete(row)]
    markdown_table(["Object", "θ (°)", "BPM p", "BPM s", "SSNP p", "SSNP s", "sFPSS-S p",
                    "sFPSS-S s", "vFPSS-S1 p", "vFPSS-S1 s"], rows)
end

# Settings and costs of the runs: grid, slices, gauge, filter, iterations and time of
# each model.

let rows = String[]
    for id in sort(collect(keys(results)))
        r = results[id]
        st = r.settings
        for (m, e) in sort(collect(r.models); by = first)
            push!(rows, join([string(id), r.phantom, @sprintf("%.0f", r.theta),
                              @sprintf("%g", r.W), string(r.N),
                              @sprintf("%.0f", 1e3 * r.W / r.N),
                              @sprintf("%.0f", 1e3 * st.dz), string(st.step),
                              @sprintf("%g", st.absorber), r.gauge,
                              st.kcut > 0 ? @sprintf("%g", st.kcut) : "–",
                              MODEL_LABELS[m], string(e.niter),
                              @sprintf("%.2f", e.time)], " | "))
        end
    end
    Markdown.parse(join(["| run | object | θ | W (µm) | N | Δx (nm) | dz (nm) | step | absorber (µm) | n0 | kcut | model | iterations | time (s) |",
                         "|" * repeat(" --- |", 14), ("| $r |" for r in rows)...], "\n"))
end

# ## The polystyrene bead
#
# (a) Modulus of the transmitted field on the line y = 0 of the plane 1 µm behind the
# bead, at normal incidence. (b) The same for the field reflected by the bead below the
# mirror, minus the reflection of the mirror alone, on the plane 1 µm before it, with the
# double-pass BPM (rMSBP). (c), (d) Power of the error on these fields against the
# transverse wavevector, normalized so that the error of the BPM integrates to one in the
# pupil (dotted line); solid line: |k⊥| = k. Raw fields, without the pupil. Needs the runs
# `bead`, `bead_mirror` and `bead_mirror_T0` (`ROWS = :all`).

const STYLE = Dict(:mstm => ("MSTM", :black, :solid, 1.6), :S => ("vFPSS-S", :firebrick, :dash, 1.0),
                   :T0 => ("SSNP", :orange, :solid, 1.0), :BPM => ("BPM", :steelblue, :solid, 1.0))

function bead_figure(tr, mi, mi_T0)
    na_rel = 1.2 / 1.33
    fig = Figure(size = (WIDTH, 300))
    cases = ((tr, :T, "Transmitted, |Eₓ/E_inc| on z_out"),
             (mi, :R, "Reflected (mirror), |Eₓ - Eₓ^mirror| on z_in"))
    for (j, (d, which, title)) in enumerate(cases)
        line(m) = m === :mstm ? (which === :T ? d.mstm_T : d.mstm_R) :
                  m === :T0 && d === mi ? mi_T0.models[:T0].R_line :
                  getproperty(d.models[m], which === :T ? :T_line : :R_line)
        ax = Axis(fig[1, j]; title, xlabel = "x (µm)", ylabel = j == 1 ? "Field modulus" : "")
        for m in (:mstm, :BPM, :T0, :S)
            lab, c, ls, lw = STYLE[m]
            lines!(ax, d.x, abs.(line(m)); color = c, linestyle = ls, linewidth = lw,
                   label = lab)
        end
        xlims!(ax, -4, 4)
        j == 1 && axislegend(ax; position = :rt, framevisible = false, labelsize = 8)
        spec(m) = m === :T0 && d === mi ? mi_T0.models[:T0].spec_R :
                  getproperty(d.models[m], which === :T ? :spec_T : :spec_R)
        ax = Axis(fig[2, j]; yscale = log10, xlabel = "|k⊥|/k",
                  ylabel = j == 1 ? "Error power (BPM = 1)" : "")
        inside = d.k .< na_rel
        norm_bpm = sum(spec(:BPM)[inside])
        for m in (:BPM, :T0, :S)
            lab, c, ls, _ = STYLE[m]
            lines!(ax, d.k, max.(spec(m) ./ norm_bpm, 1e-12); color = c, linestyle = ls,
                   linewidth = 1.0)
        end
        vlines!(ax, [na_rel]; color = :gray40, linestyle = :dot, linewidth = 0.7)
        vlines!(ax, [1.0]; color = :gray40, linewidth = 0.7)
        xlims!(ax, 0, 1.3)
        ylims!(ax, 1e-8, 1e2)
    end
    for (k, pos) in enumerate(((1, 1), (1, 2), (2, 1), (2, 2)))
        Label(fig[pos..., TopLeft()], "($('a' + k - 1))"; font = :bold, padding = (0, 4, 0, 0))
    end
    save_figure("tomo", fig)
    fig
end

if all(haskey(results, id) for id in (:bead, :bead_mirror, :bead_mirror_T0))
    bead_figure(results[:bead], results[:bead_mirror], results[:bead_mirror_T0])
else
    println("The figure of the bead needs the runs bead, bead_mirror and bead_mirror_T0.")
end

# ## Error against cost
#
# Error on the transmitted field against the time of the solution, for every model of
# the computed runs in transmission (the truncations of the strong objects diverge and
# are not shown). Times of the solutions; with `WARMUP = false`, the first run of each
# model includes the compilation.

let fig = Figure(size = (WIDTH, 230))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = "time (s)",
              ylabel = "error on the transmitted field")
    markers = Dict(:BPM => :circle, :BPMt => :circle, :T0 => :diamond, :S0 => :dtriangle,
                   :S1 => :utriangle, :S => :star5, :SN => :star5)
    colors = Dict("sphere" => :steelblue, "cell" => :seagreen, "bead" => :firebrick,
                  "beads" => :darkorange)
    for (_, r) in results
        r.mirror && continue
        for (m, e) in r.models
            m === :sSN && continue
            isfinite(e.T) && e.T < 1 || continue
            scatter!(ax, [e.time], [e.T]; marker = markers[m], color = colors[r.phantom],
                     markersize = 8)
        end
    end
    elements = [MarkerElement(marker = markers[m], color = :gray30) for m in (:BPM, :T0, :S0, :S1, :S)]
    Legend(fig[1, 2], [elements, [MarkerElement(marker = :rect, color = c) for c in values(colors)]],
           [["BPM", "SSNP", "vFPSS-S0", "vFPSS-S1", "vFPSS-S"], collect(keys(colors))],
           ["Model", "Sample"]; framevisible = false, labelsize = 8)
    save_figure("tomo_cost", fig)
    fig
end
