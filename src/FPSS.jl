# FPSS.jl - fixed-point split-step method
# Copyright (c) 2025-2026 Nicolas Barré
# MIT License - see LICENSE file for details
module FPSS

using LinearAlgebra
using StaticArrays
using StructArrays
using Functors
using Adapt
using KernelAbstractions
using AbstractFFTs: fftfreq
import ComponentArrays
using ComponentArrays: ComponentArray, getdata
using LinearOperators: LinearOperator
using Krylov
import ChainRulesCore
using ChainRulesCore: @ignore_derivatives, NoTangent, ZeroTangent, AbstractZero, Tangent,
                      unthunk
using IterativeSolvers: idrs!

include("fields/Fields.jl")
using .Fields

export AbstractField, ScalarField, ScalarWaveField, VectorialField
export Direction, Forward, Backward, isforward, isbackward
export Permittivity, ZDecEpsilon, Epsilon, permittivity
export MediumModes, ScalarMediumModes, VectorialMediumModes
export split_field, electric_field, power, normalize_power!, poynting_flux,
       normalize_poynting!
export compute_fresnel, transmission, reflection
export make_fft_plans, fft_plan, bfft_plan

include("components/interface.jl")
include("components/kernels.jl")
include("components/modal.jl")
include("components/absorber.jl")
include("components/sources.jl")
include("components/propagators.jl")
include("components/interfaces.jl")
include("components/scalar_wave_bpm.jl")
include("components/vectorial_bpm.jl")
include("components/unidirectional.jl")

export Static, Trainable, AbstractBidirectionalComponent, AbstractBidirectionalSource
export propagate!, propagate_adjoint!, emit, get_source
export ScalarSource, ScalarWaveSource, VectorialSource
export ASProp, ASBPM, ScalarWavePropagator, VectorialPropagator
export FlatInterface, NoInterface, Mirror
export ScalarWaveBPM, VectorialBPM

include("system/system.jl")

include("solvers/Solvers.jl")
using .Solvers
using .Solvers: IterativeStats, record!

include("system/solvers.jl")
include("system/chainrules.jl")

include("geometry/smoothing.jl")

export planar_fill, PlanarFill, Supersample, SmoothingMap, paint!, smoothed_tensor
export smoothed_permittivity

export BidirectionalSystem, propagate, fp_solve!, fp_solve_adjoint!, test_adjoint
export GmresSolver, BicgstabSolver, IdrsSolver, GmresDRSolver, GcrotSolver

end
