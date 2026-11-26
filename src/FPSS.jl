# FPSS.jl - fixed-point split-step method
# Copyright (c) 2025-2026 Nicolas Barré
# MIT License - see LICENSE file for details
module FPSS

using LinearAlgebra

include("fields/Fields.jl")
using .Fields

export AbstractField, ScalarWaveField, VectorialField
export Direction, Forward, Backward, isforward, isbackward
export Permittivity, ZDecEpsilon, Epsilon, permittivity
export MediumModes, ScalarMediumModes, VectorialMediumModes
export split_field, electric_field, power, normalize_power!, poynting_flux,
       normalize_poynting!
export compute_fresnel, transmission, reflection
export make_fft_plans, fft_plan, bfft_plan

end
