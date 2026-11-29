# # Check of the installation
#
# This notebook checks, in a few minutes, that the examples have what they need: FPSS
# in Julia, the Python environment of the reference codes (FMMAX, FDTDX and miepython),
# and MSTM. It computes the reflection of a homogeneous slab at normal incidence with the
# scalar and vectorial models of FPSS and with FMMAX, and compares the results with the
# Airy formula. It then checks MSTM, the reference of the tomography examples, against
# the Mie theory on single spheres.
#
# The README describes the installation of the conda environment, of the Julia
# environment and kernel, and of MSTM. Jupyter should be started from the activated conda
# environment, so that the reference scripts find its Python; otherwise, FPSS_PYTHON
# gives the Python to use.

const DEVICE = Symbol(get(ENV, "FPSS_DEVICE", "cpu"))   # :gpu: FPSS_DEVICE=gpu, see make_notebooks.jl

using FPSS
using CairoMakie
include("common.jl")
println("Julia $(VERSION), $(Threads.nthreads()) threads, FPSS $(pkgversion(FPSS))")

# ## The Python environment
#
# The script `check_python.py` prints the versions of the reference codes and computes
# the slab with FMMAX, with one Fourier order and both polarizations, over a range of
# wavelengths. Its output appears below as it runs, and its results come back as Julia
# arrays.

slab = (; n_in = 1.0, n_slab = 1.5, n_out = 1.0, thickness = 0.3)    # lengths in µm
wavelengths = collect(range(0.5, 1.0; length = 21))
ref = run_reference("check_python.py",
                    (; device = String(DEVICE), wavelengths, slab...);
                    output = "setup_slab_fmmax.npz", force = true)

# ## The slab with FPSS
#
# A plane wave at normal incidence needs a single pixel. The slab is described as a free
# propagation in its own medium between two sources. The system places the interfaces
# with the outer media, and the fixed point sums the reflections inside the slab.

function fpss_slab(λ; vectorial = false, pol = :TE)
    (; n_in, n_slab, n_out, thickness) = slab
    E, ds = ones(ComplexF64, 1, 1), (1.0, 1.0)
    if vectorial
        Z = zero(E)
        u0 = pol === :TE ? VectorialField(Z, E, ds, λ, n_in^2) :
                           VectorialField(E, Z, ds, λ, n_in^2)
        s = BidirectionalSystem(VectorialSource(u0, n_in^2),
                                VectorialSource(zero(u0), n_out^2),
                                VectorialPropagator(u0, thickness, n_slab^2))
        out = propagate(s, GmresSolver(s); rtol = 1e-12)
        _, r = split_field(out.reflected, n_in^2)
        a(u) = pol === :TE ? u.Ey[1] : u.Ex[1]
        abs2(a(r)), abs2(a(out.transmitted)) * n_out / n_in
    else
        u0 = ScalarWaveField(E, ds, λ, n_in)
        s = BidirectionalSystem(ScalarWaveSource(u0, n_in), ScalarWaveSource(zero(u0), n_out),
                                ScalarWavePropagator(u0, thickness, n_slab))
        out = propagate(s, GmresSolver(s); rtol = 1e-12)
        _, r = split_field(out.reflected, n_in)
        abs2(r.E[1]), abs2(out.transmitted.E[1]) * n_out / n_in
    end
end

# The Airy formula gives the reflection of the slab between two equal media; at normal
# incidence, it is the same in TE and TM.

function airy(λ)
    (; n_in, n_slab, thickness) = slab
    r12 = (n_in - n_slab) / (n_in + n_slab)
    P2 = cis(2 * 2π / λ * n_slab * thickness)
    r = r12 * (1 - P2) / (1 - r12^2 * P2)
    abs2(r)
end

R_airy = airy.(wavelengths)
R_scalar = first.(fpss_slab.(wavelengths))
R_te = first.(fpss_slab.(wavelengths; vectorial = true, pol = :TE))
R_tm = first.(fpss_slab.(wavelengths; vectorial = true, pol = :TM))
errors = (; FPSS_scalar = maximum(abs, R_scalar - R_airy),
          FPSS_TE = maximum(abs, R_te - R_airy), FPSS_TM = maximum(abs, R_tm - R_airy),
          FMMAX_TE = maximum(abs, ref["R_TE"] - R_airy),
          FMMAX_TM = maximum(abs, ref["R_TM"] - R_airy))
foreach(((k, v),) -> println(rpad(k, 14), " largest error on R: ", v), pairs(errors))
all(<(1e-10), values(errors)) ? println("FPSS and FMMAX agree with the Airy formula") :
    @warn "FPSS or FMMAX does not agree with the Airy formula"

# The three computations agree with the Airy formula, as the errors printed above show, so
# that their markers fall on top of each other. They are drawn hollow and of different
# sizes, so that each one remains visible.

fig = Figure(size = (600, 320))
ax = Axis(fig[1, 1]; xlabel = "wavelength (µm)", ylabel = "reflection",
          title = "Slab n = $(slab.n_slab), $(slab.thickness) µm, normal incidence")
λs = range(0.5, 1.0; length = 400)
lines!(ax, λs, airy.(λs); color = :gray60, label = "Airy")
scatter!(ax, wavelengths, R_scalar; marker = :circle, markersize = 16,
         color = :transparent, strokecolor = :steelblue, strokewidth = 1.5,
         label = "FPSS scalar")
scatter!(ax, ref["wavelengths"], ref["R_TE"]; marker = :rect, markersize = 9,
         color = :transparent, strokecolor = :firebrick, strokewidth = 1.5, label = "FMMAX")
scatter!(ax, wavelengths, R_te; marker = :cross, markersize = 7, color = :black,
         label = "FPSS vectorial")
axislegend(ax; position = :rt)
fig

# ## MSTM
#
# MSTM is the reference of the tomography examples. It is built by
# `references/build_mstm.py`.

status = mstm_status()
mstm_ready = status.built && status.tag == "fmt16+order_host"
if mstm_ready
    println("MSTM built: ", relpath(status.exe))
else
    @warn "MSTM is not built: run `python examples/references/build_mstm.py` from the \
           activated conda environment"
end

# ## MSTM against the Mie theory
#
# MSTM computes the field of several spheres, nested or not, as a series of vector
# spherical waves. For a single sphere, the Mie theory gives the same field
# independently, and miepython computes it. The script `mie_check.py` compares the two on
# the planes where the tomography examples compare their models, 1 µm in front of the
# sphere (the reflected field) and 1 µm behind it (the transmitted field), for the
# scattered field, the total field minus the incident wave. The spheres are the weak
# sphere and the polystyrene bead of notebook 01, and the cytoplasm of the cell of
# notebook 02 alone, the largest sphere of the examples.
#
# This check matters most for the reflected field, which is much weaker than the field
# scattered forward and needs many terms of the series. The Mie order of a
# sphere in MSTM is chosen by a rule on its size parameter in the vacuum, whereas the
# series converges on the size parameter in the medium. In water, the rule stops the
# series of the cytoplasm at the order 80 instead of 101, which spoils its backscattered
# near field. The build of `build_mstm.py` patches the rule to use the index
# of the medium, and the comparison below is made with the patched build.

using Printf
mie_spheres = [("sphere", 8.7, 64), ("bead", 8.7, 64), ("cytoplasm", 15.49, 96)]
if mstm_ready
    mie = [run_reference("mie_check.py", (; phantom, W, N);
                         output = "setup_mie_$phantom.npz")
           for (phantom, W, N) in mie_spheres]
    println("\nRelative difference of the scattered field, MSTM against Mie:")
    println(rpad("case", 12), rpad("reflected", 12), "transmitted")
    for ((phantom, _, _), m) in zip(mie_spheres, mie)
        println(rpad(phantom, 12), rpad(@sprintf("%.1e", only(m["dR"])), 12),
                @sprintf("%.1e", only(m["dT"])))
    end
    worst = maximum(max(only(m["dR"]), only(m["dT"])) for m in mie)
    if worst < 1e-3
        println("MSTM agrees with the Mie theory")
    else
        @warn "MSTM departs from the Mie theory by $(round(worst; sigdigits = 2))"
    end
end
