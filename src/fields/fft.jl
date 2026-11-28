# In-place FFT plans over the dimensions dims of u. The backward transform is
# unnormalized (bfft): the factor 1/prod(size(u)[dims]) of a round trip is folded into
# the kernels of the components that use the plans.
#
# On the CPU the plans are made with FFTW.MEASURE, which overwrites u while planning:
# plan on a buffer before filling it. A plan applies to any array of the same size,
# strides and alignment (e.g. another buffer made by similar), so buffers of one shape
# can share their plans.

plan_kwargs(::AbstractArray) = (;)
plan_kwargs(::Array) = (; flags = FFTW.MEASURE)

"""
    fft_plan(u, dims), bfft_plan(u, dims)

In-place forward and unnormalized backward FFT plans over the dimensions dims of u
(FFTW.MEASURE on the CPU, which overwrites u while planning).
"""
fft_plan(u::AbstractArray{<:Complex}, dims) = plan_fft!(u, dims; plan_kwargs(u)...)

"""
    bfft_plan(u, dims)

In-place unnormalized backward FFT plan over the dimensions dims of u, see
[`fft_plan`](@ref).
"""
bfft_plan(u::AbstractArray{<:Complex}, dims) = plan_bfft!(u, dims; plan_kwargs(u)...)

"""
    make_fft_plans(u, dims) -> (; ft, bft)

Both plans of [`fft_plan`](@ref) and [`bfft_plan`](@ref). A plan applies to any array of
the size, strides and alignment of u, so that buffers of one shape can share them.
"""
make_fft_plans(u::AbstractArray{<:Complex}, dims) = (; ft = fft_plan(u, dims),
                                                      bft = bfft_plan(u, dims))

function compute_ft!(p, u::ScalarWaveField)
    p.ft * u.E
    p.ft * u.dzE
    u
end

function compute_bft!(p, u::ScalarWaveField)
    p.bft * u.E
    p.bft * u.dzE
    u
end
