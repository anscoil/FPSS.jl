struct FlatInterface{M, E1, E2, F} <: AbstractBidirectionalComponent{M}
    trainability::Val{M}
    m1::E1
    m2::E2
    fresnel::F
end

Functors.@functor FlatInterface ()

"""
    FlatInterface(m1, m2)
    FlatInterface(m1, m2, fresnel)

Flat interface between the media m1 (left) and m2 (right), with the Fresnel
coefficients of the two media, or given ones (an array of FresnelCoefficients on the
Fourier grid, see Mirror). Its state holds the amplitudes arriving in each pass, which
the opposite pass reflects.
"""
function FlatInterface(m1::MediumModes{B}, m2::MediumModes{B}) where {B}
    FlatInterface(m1, m2, compute_fresnel(m1, m2))
end

function FlatInterface(m1::MediumModes{B}, m2::MediumModes{B},
                       fresnel::AbstractArray{<:FresnelCoefficients}) where {B}
    size(fresnel) == size(m1.modes) == size(m2.modes) ||
        throw(ArgumentError("the Fresnel coefficients must be given on the Fourier grid"))
    FlatInterface(Val(Static), m1, m2, fresnel)
end

FlatInterface(m1::MediumModes, ::Nothing) = FlatInterface(m1, m1)
FlatInterface(::Nothing, m2::MediumModes) = FlatInterface(m2, m2)

reference_medium_left(p::FlatInterface) = p.m1
reference_medium_right(p::FlatInterface) = p.m2

interface_media(p::FlatInterface, ::Forward) = (p.m1.modes, p.m2.modes)
interface_media(p::FlatInterface, ::Backward) = (p.m2.modes, p.m1.modes)

alloc_fp_state(u::ScalarWaveField, p::FlatInterface) = (; amp = similar(u.E))
function alloc_fp_state(u::VectorialField, p::FlatInterface)
    (; amp1 = similar(u.Ex), amp2 = similar(u.Ex))
end

function cross_interface(m_in, m_out, f::FresnelCoefficients, direction::Direction,
                         ψ::Tuple, stored::Tuple)
    a_in = decompose(m_in, SVector(ψ), direction)
    a_st = SVector(stored)
    a_out = transmission(f, direction) * a_in + reflection(f, direction) * a_st
    Ψ = recompose(m_out, a_out, direction) + recompose(m_out, a_st, reverse(direction))
    Tuple(Ψ), Tuple(a_in)
end

function cross_interface_adjoint(m_in, m_out, f::FresnelCoefficients, direction::Direction,
                                 ∂ψ::Tuple, ∂stored::Tuple)
    ∂Ψ_out = SVector(∂ψ)
    ∂a_out = recompose_adjoint(m_out, ∂Ψ_out, direction)
    ∂a_st = reflection(f, direction)' * ∂a_out + recompose_adjoint(m_out, ∂Ψ_out, reverse(direction))
    ∂Ψ = decompose_adjoint(m_in, transmission(f, direction)' * ∂a_out + SVector(∂stored), direction)
    Tuple(∂Ψ), Tuple(∂a_st)
end

function propagate!(u::ScalarWaveField, state, ::Nothing,
                    p::FlatInterface, direction::Direction)
    m_in, m_out = interface_media(p, direction)
    launch_modal!(cross_interface, (u.E, u.dzE), (state.amp,),
                  (m_in, m_out, p.fresnel), direction)
    u
end

function propagate_adjoint!(u::ScalarWaveField, ::Nothing, state, ::Nothing,
                            p::FlatInterface, direction::Direction)
    m_in, m_out = interface_media(p, direction)
    launch_modal!(cross_interface_adjoint, (u.E, u.dzE), (state.amp,),
                  (m_in, m_out, p.fresnel), direction)
    u
end

function propagate!(u::VectorialField, state, ::Nothing,
                    p::FlatInterface, direction::Direction)
    m_in, m_out = interface_media(p, direction)
    launch_modal!(cross_interface, (u.Ex, u.Ey, u.Hx, u.Hy),
                  (state.amp1, state.amp2), (m_in, m_out, p.fresnel), direction)
    u
end

function propagate_adjoint!(u::VectorialField, ::Nothing, state, ::Nothing,
                            p::FlatInterface, direction::Direction)
    m_in, m_out = interface_media(p, direction)
    launch_modal!(cross_interface_adjoint, (u.Ex, u.Ey, u.Hx, u.Hy),
                  (state.amp1, state.amp2), (m_in, m_out, p.fresnel), direction)
    u
end

"""
    Mirror(medium; r = -1)

Mirror in the medium on its left: reflection coefficient r on every mode amplitude,
from both sides, no transmission. The amplitudes are those of E (scalar) or E⊥
(vectorial, both polarizations), so r = -1 is a perfect conductor. The system ends on
it with a source of output field zero in the same medium.
"""
function Mirror(medium::MediumModes; r::Number = -1)
    n = mode_count(eltype(medium.modes))
    C = eltype(medium.modes.kz)
    R = SMatrix{n, n, C}(C(r) * I)
    Z = zero(R)
    f = FresnelCoefficients(R, Z, Z, R)
    fresnel = StructArray(fill(f, size(medium.modes)))
    fresnel = adapt(get_backend(medium.modes.kz), fresnel)
    FlatInterface(medium, medium, fresnel)
end

function Mirror(u::ScalarWaveField, medium::Union{Number, ScalarMediumModes} = 1.0;
                r::Number = -1)
    Mirror(ScalarMediumModes(u, medium); r)
end

function Mirror(u::VectorialField, medium::Union{Permittivity, VectorialMediumModes} = 1.0;
                r::Number = -1)
    Mirror(VectorialMediumModes(u, medium); r)
end

"""
    Mirror(u::ScalarField; r = -1)

Mirror for a ScalarField: the amplitude reaching it in one pass is sent back in the
opposite pass, times r; nothing is transmitted.
"""
function Mirror(u::ScalarField; r::Number = -1)
    C = eltype(u.E)
    R = SMatrix{1, 1, C}(C(r))
    Z = zero(R)
    f = FresnelCoefficients(R, Z, Z, R)
    fresnel = StructArray(fill(f, size(u.E)[1:2]))
    FlatInterface(Val(Static), nothing, nothing, adapt(get_backend(u.E), fresnel))
end

# Interfaces between unidirectional amplitudes (ScalarField): no mode decomposition, the
# amplitude of the pass is transmitted, the stored opposite one reflected
function cross_amplitude(f::FresnelCoefficients, direction::Direction, ψ::Tuple,
                         stored::Tuple)
    a_in = SVector(ψ)
    a_out = transmission(f, direction) * a_in + reflection(f, direction) * SVector(stored)
    Tuple(a_out), Tuple(a_in)
end

function cross_amplitude_adjoint(f::FresnelCoefficients, direction::Direction,
                                 ∂ψ::Tuple, ∂stored::Tuple)
    ∂a_out = SVector(∂ψ)
    ∂a_st = reflection(f, direction)' * ∂a_out
    ∂a_in = transmission(f, direction)' * ∂a_out + SVector(∂stored)
    Tuple(∂a_in), Tuple(∂a_st)
end

alloc_fp_state(u::ScalarField, p::FlatInterface) = (; amp = similar(u.E))

function propagate!(u::ScalarField, state, ::Nothing, p::FlatInterface,
                    direction::Direction)
    launch_modal!(cross_amplitude, (u.E,), (state.amp,), (p.fresnel,), direction)
    u
end

function propagate_adjoint!(u::ScalarField, ::Nothing, state, ::Nothing, p::FlatInterface,
                            direction::Direction)
    launch_modal!(cross_amplitude_adjoint, (u.E,), (state.amp,), (p.fresnel,), direction)
    u
end

# Amplitudes per direction: 1 in scalar, 2 (polarizations) in vectorial
mode_count(::Type{<:ScalarModeBasis}) = 1
mode_count(::Type{<:AbstractModeBasis}) = 2

"""
    NoInterface()

Identity: what a system puts between two neighbors without reference media
(unidirectional components).
"""
struct NoInterface{M} <: AbstractBidirectionalComponent{M}
    trainability::Val{M}
end

NoInterface() = NoInterface(Val(Static))

alloc_fp_state(u::AbstractField, p::NoInterface) = nothing

propagate!(u::AbstractField, state, ::Nothing, p::NoInterface, ::Direction) = u

propagate_adjoint!(u::AbstractField, ::Nothing, state, ::Nothing,
                   p::NoInterface, ::Direction) = u

FlatInterface(::Nothing, ::Nothing) = NoInterface()
