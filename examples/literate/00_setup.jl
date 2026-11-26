# # Check of the installation
#
# This notebook checks, in about a minute, that the examples have what they need: FPSS
# in Julia, the Python environment of the reference codes (FMMAX, FDTDX, miepython) and
# MSTM. It computes the reflection of a homogeneous slab at normal incidence with FPSS,
# scalar and vectorial, and with FMMAX, and compares both with the Airy formula.
#
# Installation: see the README (conda environment, Julia environment and kernel, MSTM).
# Start Jupyter from the activated conda environment, so that the reference scripts find
# its Python (or set FPSS_PYTHON to the Python to use).

const DEVICE = Symbol(get(ENV, "FPSS_DEVICE", "cpu"))   # :gpu: FPSS_DEVICE=gpu, see make_notebooks.jl

using FPSS
using CairoMakie
include("common.jl")
println("Julia $(VERSION), $(Threads.nthreads()) threads, FPSS $(pkgversion(FPSS))")

# ## The Python environment
#
# `check_python.py` prints the versions of the reference codes and computes the slab
# with FMMAX (one Fourier order, both polarizations), over a range of wavelengths. Its
# output appears below as it runs; its results come back as Julia arrays.

slab = (; n_in = 1.0, n_slab = 1.5, n_out = 1.0, thickness = 0.3)    # lengths in µm
wavelengths = collect(range(0.5, 1.0; length = 21))
ref = run_reference("check_python.py",
                    (; device = String(DEVICE), wavelengths, slab...);
                    output = "setup_slab_fmmax.npz", force = true)

# ## The slab with FPSS
#
# A plane wave at normal incidence needs a single pixel. The slab is a free propagation
# in the medium of the slab between two sources: the system puts the interfaces, and the
# fixed point sums the reflections inside the slab.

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

# The Airy formula (equal media on both sides, normal incidence: the same for TE and TM)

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

#-

fig = Figure(size = (600, 320))
ax = Axis(fig[1, 1]; xlabel = "wavelength (µm)", ylabel = "reflection",
          title = "Slab n = $(slab.n_slab), $(slab.thickness) µm, normal incidence")
λs = range(0.5, 1.0; length = 400)
lines!(ax, λs, airy.(λs); color = :gray60, label = "Airy")
# The three agree to 1e-10: hollow markers of different sizes, so that each is visible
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
# The reference of the tomography examples, built by `references/build_mstm.py`.

status = mstm_status()
if status.built && status.tag == "fmt16+order_host"
    println("MSTM built: ", status.exe)
else
    @warn "MSTM is not built: run `python examples/references/build_mstm.py` from the \
           activated conda environment"
end
