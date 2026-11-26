# Double pass on a mirror (rMSBP): FPSS against the procedure of the tomography notebook
# with FluxOptics, step by step, on the case of test/reference_cases.jl. Same environment
# as bpm_benchmark.jl:
#     julia --project=bench bench/rmsbp_check.jl
import FluxOptics as FO
import FPSS
using Random
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "..", "test", "reference_cases.jl"))

rel(a, b) = norm(a - b) / norm(b)
report(name, a, b) = @printf("%-48s %.2e\n", name, rel(Array(a), Array(b)))

rng = Random.Xoshiro(20261128)
nm, nz, d = 1.33, 12, 1.2
dn = ref_index(rng, 1.36, 0.04, nz) .- nm
dr = reverse(dn; dims = 3)
x = (0:(REF_N - 1)) .* REF_DS[1]
E = ComplexF64[cis(2π * xi / (REF_N * REF_DS[1])) for xi in x, _ in 1:REF_N]

function fo_pass(E, dn; use_cache = true)
    u = FO.ScalarField(copy(E), REF_DS, REF_λ)
    FO.propagate!(u, FO.AS_BPM(u, d, nm, dn; use_cache))
    copy(u.electric)
end

u0 = FPSS.ScalarField(E, REF_DS, REF_λ)
p = FPSS.ASBPM(u0, d, dn, nm)
q = FPSS.ASBPM(u0, d, dr, nm)
pass(E, c, dir) = FPSS.electric_field(FPSS.propagate!(FPSS.ScalarField(copy(E), REF_DS,
                                                                       REF_λ),
                                                      nothing, c, dir))

x_fo = fo_pass(E, dn)
report("first pass, FPSS / FluxOptics", pass(E, p, FPSS.Forward()), x_fo)
report("first pass, FluxOptics without cache / with", fo_pass(E, dn; use_cache = false),
       x_fo)
y_fo = fo_pass(-x_fo, dr)
report("second pass on the same input, FPSS / FluxOptics", pass(-x_fo, q, FPSS.Forward()),
       y_fo)
report("second pass, FluxOptics without cache / with",
       fo_pass(-x_fo, dr; use_cache = false), y_fo)
report("Backward of the layer / Forward of the reversed one",
       pass(-x_fo, p, FPSS.Backward()), pass(-x_fo, q, FPSS.Forward()))
s = FPSS.BidirectionalSystem(FPSS.ScalarSource(u0), p, FPSS.Mirror(u0))
r = FPSS.electric_field(FPSS.propagate(s, nothing).reflected)
report("system / FluxOptics double pass", r, y_fo)
report("system / FPSS by hand", r, pass(-pass(E, p, FPSS.Forward()), q, FPSS.Forward()))
ref = joinpath(@__DIR__, "..", "test", "data", "unidirectional_reference.jls")
if isfile(ref)
    using Serialization
    report("stored reference / FluxOptics double pass", deserialize(ref)["rmsbp"].E, y_fo)
end
