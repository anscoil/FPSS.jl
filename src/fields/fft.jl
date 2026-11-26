"""
    make_fft_plans(u, dims; normalize = true) -> ((; ft, ift), nrm)

In-place FFT plans on the first `length(dims)` dimensions of arrays like `u`. With
`normalize = false`, the inverse is unnormalized (`bfft`) and `nrm` is the number of
points by which a round trip multiplies the data; otherwise `nrm` is `nothing`. CPU plans
use `FFTW.MEASURE`; the CUDA extension provides the plans for `CuArray`.
"""
function make_fft_plans(u::AbstractArray{<:Complex}, dims::NTuple{N, Integer};
                        normalize::Bool = true) where {N}
    ns = size(u)[1:N]
    flags = FFTW.MEASURE
    p_ft = plan_fft!(u, dims; flags)
    p_ift = normalize ? plan_ifft!(u, dims; flags) : plan_bfft!(u, dims; flags)
    ((; ft = p_ft, ift = p_ift), normalize ? nothing : prod(ns))
end
