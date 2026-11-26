module CUDAExt

using AbstractFFTs
using CUDA
using FPSS
using FPSS.Fields: set_field_data

CUDA.cu(u::ScalarWaveField) = set_field_data(u, cu(u.E), cu(u.dzE))

CUDA.cu(u::VectorialField) = set_field_data(u, cu(u.Ex), cu(u.Ey), cu(u.Hx), cu(u.Hy))

function FPSS.Fields.make_fft_plans(u::CuArray{<:Complex}, dims::NTuple{N, Integer};
                                    normalize::Bool = true) where {N}
    ns = size(u)[1:N]
    p_ft = plan_fft!(u, dims)
    p_ift = normalize ? plan_ifft!(u, dims) : plan_bfft!(u, dims)
    ((; ft = p_ft, ift = p_ift), normalize ? nothing : prod(ns))
end

end
