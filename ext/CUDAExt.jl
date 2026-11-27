module CUDAExt

using CUDA
using FPSS
using FPSS.Fields: set_field_data

CUDA.cu(u::ScalarField) = set_field_data(u, cu(u.E))

CUDA.cu(u::ScalarWaveField) = set_field_data(u, cu(u.E), cu(u.dzE))

CUDA.cu(u::VectorialField) = set_field_data(u, cu(u.Ex), cu(u.Ey), cu(u.Hx), cu(u.Hy))

# CUFFT plans take no planning flags: the generic fft_plan and bfft_plan apply as they are

include("cuda/graphs.jl")

end
