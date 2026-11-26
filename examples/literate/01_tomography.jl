# # Spheres in water: transmitted and reflected fields against an exact solution
#
# Optical diffraction tomography reconstructs a sample from the fields that it transmits
# or reflects; the reconstruction is only as good as the model that predicts these fields.
# This notebook compares several such models with an exact solution, on spheres in water
# illuminated by a plane wave (λ0 = 532 nm, water n = 1.33):
#
# - a weak sphere, 4 µm in diameter, n = 1.37 (Δn = 0.04), the regime of most cells;
# - the same sphere 0.25 µm below a perfect mirror, the geometry of reflection-mode
#   tomography on a reflective substrate, where the light crosses the sample twice;
# - a polystyrene bead, 3 µm in diameter, n = 1.59 (Δn = 0.26), the usual calibration
#   object, whose phase delay of about 9 rad defeats the forward models.
#
# **Reference.** For spheres, the scattered field is known exactly: the multiple-sphere
# T-matrix code MSTM computes it as a series of vector spherical harmonics, converged to
# 10⁻¹². It is computed once by `references/tomo_mstm.py` and kept in `data/`.
#
# **Models.** All of them work on the same voxel map of the sample, on a periodic window
# with absorbing bands at its edges (the reference is a single isolated case_sphere):
#
# | model | what it computes |
# | --- | --- |
# | BPM | beam propagation method: angular-spectrum propagation and phase screens, scalar, forward only |
# | SSNP | split-step non-paraxial method: scalar wave equation, second order in z, forward only |
# | vFPSS-S0 | vectorial split-step of FPSS, forward pass only |
# | vFPSS-S1 | the same with the single reflections: one round trip of the fixed point |
# | vFPSS-S | the converged fixed point: all multiple reflections |
#
# The forward models have no reflected field. In front of the mirror, the BPM and SSNP go
# down to the mirror and back up (double pass, as rMSBP), with no reflection by the
# sphere itself.
#
# **What is compared.** The x component of the field, for an incident wave polarized
# along x, on two planes 1 µm away from the object:
#
# - the transmitted field T, on the plane behind the object;
# - the reflected field R, on the plane in front of it: the light sent back toward the
#   source. In front of the mirror, R is what returns minus what the mirror alone would
#   return, i.e. the part due to the sphere.
#
# Both are seen through a microscope objective of numerical aperture 1.2 (the plane waves
# that it collects). The error of a model is the norm of its difference with MSTM:
#
# - for T, relative to the scattered field, ‖T − T_MSTM‖ / ‖T_MSTM − E_inc‖: a model that
#   ignored the sphere would score 100 %;
# - for R, relative to the reflected field, ‖R − R_MSTM‖ / ‖R_MSTM‖: a model without
#   reflection scores 100 %.
#
# The tables give the root mean square of the errors for the two incident polarizations;
# the maps show the polarization x.
#
# The first run computes the MSTM references and the models, a few minutes on a CPU for
# the spheres, longer for the case_bead; the results are kept in `data/` with their settings,
# and a later run reads them back.

const DEVICE = Symbol(get(ENV, "FPSS_DEVICE", "cpu"))   # :gpu: FPSS_DEVICE=gpu, see make_notebooks.jl
const BEAD_MIRROR = DEVICE === :gpu   # the bead below the mirror: by default on GPU only

using FPSS
using CairoMakie
using LinearAlgebra
using Markdown
using Printf
using Serialization
include("common.jl")
include(joinpath("tomography", "tomography.jl"))
if DEVICE === :gpu
    using CUDA
end
device = DEVICE === :gpu ? CUDA.cu : identity
set_theme!(fontsize = 15, Axis = (; titlefont = :regular))
nothing #hide

# ## Cases and their computation
#
# The settings of each case: window (side W and number of pixels N, from
# `tomography/phantoms.toml`), width of the absorbing bands (µm), models. The defaults of
# `numerics` (tomography/tomography.jl) give slices of 20 nm and the reference index of
# the split-step models equal to that of the water. The bead needs finer slices and, for
# the converged solution, a complex reference index 1.33 + 0.1i, with which the Krylov
# solver (BiCGStab) converges despite the contrast.

const BEAD = (; n0_re = 1.33, gauge_im = 0.1, dz = 0.01, step = 2, solver = "bicgstab",
              itmax = 1500)
const CASES = Dict(
    :sphere => (; phantom = "sphere", window = 2, absorber = 2.0,
                models = [:BPM, :T0, :S0, :S1, :SN]),
    :sphere_mirror => (; phantom = "sphere", window = 2, absorber = 2.0, mirror_gap = 0.25,
                       models = [:BPM, :T0, :S0, :S1, :SN]),
    :bead => (; phantom = "bead", window = 4, absorber = 2.0, BEAD...,
              models = [:BPM, :T0, :S]),
    :bead_mirror => (; phantom = "bead", window = 4, absorber = 2.0, mirror_gap = 0.25,
                     BEAD..., models = [:BPM, :T0, :S]),
)

"""Settings of a case: phantom (with its mirror), window, numerical parameters."""
function case_settings(id)
    spec = CASES[id]
    ph = load_phantom(spec.phantom)
    W, N = ph.windows[spec.window]
    gap = get(spec, :mirror_gap, nothing)
    isnothing(gap) || (ph = mirror_phantom(ph, gap))
    own = (:phantom, :window, :mirror_gap, :models)
    num = numerics(; NamedTuple{filter(k -> !(k in own), keys(spec))}(spec)..., device)
    (; id, ph, W, N, gap, num, models = spec.models)
end

const COMPUTED = Dict{Symbol, Any}()    # the cases computed by this notebook

"""
Reference and models of a case: (; settings..., ref, res, n_xz), with n_xz the index on
the plane y = 0. The results (ref, res, n_xz: arrays and numbers only, so that another
session can read them) are kept in data/ with the settings of the case; a file that cannot
be read is recomputed.
"""
compute(id; force::Bool = false) = (COMPUTED[id] = compute_case(id; force))

function compute_case(id; force::Bool = false)
    c = case_settings(id)
    key = JSON.json((; id, spec = CASES[id], format = 2))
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
    tag = @sprintf("%s_W%g_N%d%s", c.ph.name, c.W, c.N, isnothing(c.gap) ? "" : "_mirror")
    ref = run_reference("tomo_mstm.py",
                        (; phantom = c.ph.name, c.W, c.N, tilt = 0, mirror_gap = c.gap);
                        output = "tomo_mstm_$tag.npz")
    ε = voxelize(c.ph, c.W, c.N, c.num)
    warm_up(c.ph, c.W, c.num; c.models)
    res = run_models(c.ph, c.W, c.N, c.num, ε; c.models)
    stored = (; ref, res, n_xz = sqrt.(ε[:, c.N ÷ 2 + 1, :]))
    mkpath(DATA)
    serialize(path, stored)
    write(path * ".json", key)
    (; c..., stored...)
end
nothing #hide

# ## Figures and tables
#
# The functions below draw, for one case: the section of the sample; the field of MSTM
# next to the error of each model, |E − E_MSTM|, all on the same color scale; the
# profiles of the fields along the line y = 0; and the table of the errors, iterations and
# times. The maps cover the object and its surroundings, inside the absorbing bands.

const COLORS = Dict(:mstm => :black, :BPM => :steelblue, :BPMt => :steelblue,
                    :T0 => :darkorange, :S0 => :mediumpurple, :S1 => :seagreen,
                    :S => :firebrick, :SN => :firebrick)

"""Section y = 0 of the voxelized sample, with the planes of the comparison."""
function sample_section(c)
    (; ph, W, N, n_xz) = c
    x = collect(window_axis(W, N))
    nz = size(n_xz, 2)
    z = ph.z_in .+ ((1:nz) .- 0.5) .* ((ph.z_out - ph.z_in) / nz)
    half = ph.radius + 2
    top = is_mirror(ph) ? ph.z_out + 1.0 : ph.z_out + 0.8
    fig = Figure(size = (720, 560))
    ax = Axis(fig[1, 1]; xlabel = "x (µm)", ylabel = "z (µm)", aspect = DataAspect(),
              title = "$(ph.description): section y = 0 of the voxels")
    hm = heatmap!(ax, x, z, n_xz; colormap = :Blues,
                  colorrange = (ph.n_medium, maximum(s.n for s in ph.spheres)))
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
    text!(ax, 0, ph.z_in - 0.6; text = "incident plane wave ↑", align = (:center, :top))
    xlims!(ax, -half, half)
    ylims!(ax, ph.z_in - 1.4, top)
    Colorbar(fig[1, 2], hm; label = "refractive index")
    fig
end

"""The x component of a field of the polarization x, seen through the pupil."""
main_field(c, A) = seen(A[1, 1, :, :], c.ph, c.W, c.N, c.num)

reference_field(c, which) = main_field(c, c.ref[which === :T ? "T" : "R"])
model_field(c, m, which) = main_field(c, getproperty(c.res[m], which))

"""Whether a model computes a reflected field (the forward ones do in front of a mirror)."""
reflects(c, m) = is_mirror(c.ph) || m in (:S0, :S1, :S, :SN, :sSN)

"""Errors of the models of a case (rms over the two polarizations), by model."""
case_errors(c) = Dict(m => rms_errors(c.res[m], c.ref, c.ph, c.W, c.N, c.num)
                      for m in c.models)

"""
The field of MSTM (scattered part for T: E − E_inc) and the error |E − E_MSTM| of each
model, on a common color scale for the errors; the error of each model in its title.
"""
function field_maps(c; which = :T, models = c.models)
    (; ph, W, N) = c
    x = collect(window_axis(W, N))
    keep = findall(abs.(x) .<= ph.radius + 1.5)
    xs = x[keep]
    crop(F) = F[keep, keep]
    E_ref = crop(reference_field(c, which))
    shown = which === :T ? abs.(E_ref .- 1) : abs.(E_ref)
    errs = [abs.(crop(model_field(c, m, which)) .- E_ref) for m in models]
    e = case_errors(c)
    ncol = 3
    nrow = cld(1 + length(models), ncol)
    fig = Figure(size = (1200, 330 * nrow + 30))
    cell(k) = fig[fldmod1(k, ncol)...]
    axis(k, title) = Axis(cell(k); title, aspect = DataAspect(),
                          xlabel = k > (nrow - 1) * ncol ? "x (µm)" : "",
                          ylabel = mod1(k, ncol) == 1 ? "y (µm)" : "")
    ax = axis(1, which === :T ? "MSTM: scattered field |T − E_inc|" :
                 "MSTM: reflected field |R|")
    hm = heatmap!(ax, xs, xs, shown; colormap = :inferno)
    emax = maximum(maximum, errs)
    hme = nothing
    for (k, (m, err)) in enumerate(zip(models, errs))
        v = getproperty(e[m], which)
        ax = axis(k + 1, @sprintf("%s: error %s", MODEL_LABELS[m], percent(v)))
        hme = heatmap!(ax, xs, xs, err; colormap = :inferno, colorrange = (0, emax))
    end
    Colorbar(fig[1:nrow, ncol + 1], hm; label = "MSTM (incident amplitude 1)")
    Colorbar(fig[1:nrow, ncol + 2], hme; label = "error |E − E_MSTM|")
    fig
end

"""Modulus and phase of the field along y = 0, MSTM and the models."""
function profiles(c; which = :T, models = c.models)
    (; ph, W, N, num) = c
    x = collect(window_axis(W, N))
    keep = findall(abs.(x) .<= W / 2 - num.absorber)
    j = N ÷ 2 + 1
    fig = Figure(size = (1100, 430))
    name = which === :T ? "T" : "R"
    ax1 = Axis(fig[1, 1]; xlabel = "x (µm)", ylabel = "|$name|",
               title = "modulus of $name along y = 0")
    ax2 = Axis(fig[1, 2]; xlabel = "x (µm)", ylabel = "phase (rad)",
               title = "phase of $name along y = 0")
    for m in (:mstm, models...)
        F = m === :mstm ? reference_field(c, which) : model_field(c, m, which)
        f = F[keep, j]
        label = m === :mstm ? "MSTM" : MODEL_LABELS[m]
        lw = m === :mstm ? 3.5 : 1.8
        lines!(ax1, x[keep], abs.(f); color = COLORS[m], linewidth = lw, label)
        lines!(ax2, x[keep], angle.(f); color = COLORS[m], linewidth = lw)
    end
    Legend(fig[2, 1:2], ax1; orientation = :horizontal, framevisible = false)
    fig
end

function percent(v)
    !isfinite(v) || v > 10 ? "diverges" :
    v < 0.01 ? @sprintf("%.2f %%", 100v) : v < 0.1 ? @sprintf("%.1f %%", 100v) :
    @sprintf("%.0f %%", 100v)
end

"""Errors, iterations and times of the models of a case."""
function error_table(c)
    e = case_errors(c)
    mirror = is_mirror(c.ph)
    header = mirror ? "| model | what it is | error on R | iterations | time (s) |" :
             "| model | what it is | error on T | error on R | iterations | time (s) |"
    lines = [header, "|" * repeat(" --- |", mirror ? 5 : 6)]
    for m in c.models
        r = c.res[m]
        R = reflects(c, m) ? percent(e[m].R) : "none (forward only)"
        desc = mirror && m in (:BPM, :BPMt, :T0) ? MODEL_DESCRIPTIONS[m] * ", double pass" :
               MODEL_DESCRIPTIONS[m]
        cols = mirror ? [R] : [percent(e[m].T), R]
        push!(lines, "| $(MODEL_LABELS[m]) | $desc | " * join(cols, " | ") *
                     " | $(r.niter) | $(@sprintf("%.2f", r.time)) |")
    end
    Markdown.parse(join(lines, "\n"))
end
nothing #hide

# ## The weak sphere
#
# A sphere of 4 µm, Δn = 0.04, at normal incidence. The phase delay through its center is
# about 1.9 rad: all the models should transmit it well. They differ on the fine
# structure of the scattered field, and above all on the reflected field, which only the
# split-step models with reflections compute.

case_sphere = compute(:sphere);
sample_section(case_sphere)

# The transmitted field. Top left, the field scattered by the sphere according to MSTM;
# the other maps show the error of each model with respect to it, all on the same scale.
# Expected (runs of the paper): about 1.6 % for the BPM, 2 % for SSNP and vFPSS-S0, and
# 0.15 % for vFPSS-S1 and S, ten times closer to MSTM.

field_maps(case_sphere; which = :T)

#-

profiles(case_sphere; which = :T)

# The reflected field, much weaker than the transmitted one (compare the color bars):
# only the vectorial split-step models compute it, the BPM and SSNP propagate forward
# only. Expected: an error of 7 to 9 %, larger than on T for this small quantity.

field_maps(case_sphere; which = :R, models = [:S0, :S1, :SN])

#-

profiles(case_sphere; which = :R, models = [:S0, :S1, :SN])

#-

error_table(case_sphere)

# ## The sphere below a mirror
#
# The same sphere 0.25 µm below a perfect mirror: the light crosses it, reflects on the
# mirror, and crosses it again on its way back. All the models now give a returned field.
# Expected: about 2.3 % for the BPM, 1.6 % for SSNP, 2.5 % for vFPSS-S0, 0.15 % for
# vFPSS-S1 and 0.12 % for vFPSS-S.

case_mirror = compute(:sphere_mirror);
sample_section(case_mirror)

#-

field_maps(case_mirror; which = :R)

#-

profiles(case_mirror; which = :R)

#-

error_table(case_mirror)

# ## The polystyrene bead
#
# A bead of 3 µm, Δn = 0.26, with a phase delay of about 9 rad through its center. The
# truncations vFPSS-S0 and S1, in the real reference index, diverge on such a contrast
# and are not computed; vFPSS-S is the converged solution, with the complex reference
# index. Expected: about 21 % for the BPM and 27 % for SSNP, against 1.1 % for vFPSS-S.

case_bead = compute(:bead);
sample_section(case_bead)

#-

field_maps(case_bead; which = :T)

#-

profiles(case_bead; which = :T)

#-

error_table(case_bead)

# The bead below the mirror, computed by default on GPU only (`BEAD_MIRROR`): the
# converged solution needs a few hundred iterations of BiCGStab, about two minutes on a
# GPU, many times longer on a CPU.

if BEAD_MIRROR
    case_bead_mirror = compute(:bead_mirror)
    field_maps(case_bead_mirror; which = :R)
end

#-

BEAD_MIRROR ? error_table(case_bead_mirror) : nothing

# ## Summary
#
# Errors in the pupil against MSTM, for every computed case: transmitted field T relative
# to the scattered field, reflected field R relative to itself ("none": the model has no
# reflected field).

let order = [:sphere, :sphere_mirror, :bead, :bead_mirror]
    lines = ["| case | " * join((MODEL_LABELS[m] for m in (:BPM, :T0, :S0, :S1, :SN)), " | ") * " |",
             "|" * repeat(" --- |", 6)]
    for id in filter(in(keys(COMPUTED)), order)
        c = COMPUTED[id]
        e = case_errors(c)
        mirror = is_mirror(c.ph)
        cell(m) = begin
            k = m === :SN && !(m in c.models) ? :S : m
            k in c.models || return "—"
            T = mirror ? "" : "T " * percent(e[k].T)
            R = reflects(c, k) ? "R " * percent(e[k].R) : "R none"
            mirror ? R : "$T, $R"
        end
        push!(lines, "| $(c.ph.description)$(mirror ? ", below the mirror" : "") | " *
                     join((cell(m) for m in (:BPM, :T0, :S0, :S1, :SN)), " | ") * " |")
    end
    Markdown.parse(join(lines, "\n"))
end
