# Sources: inject a given field at a face of the system (see AbstractBidirectionalSource)

function inject_source(m::AbstractModeBasis, direction::Direction, ψ::Tuple, ψ_src::Tuple)
    Tuple(project(m, SVector(ψ), direction) +
        project(m, SVector(ψ_src), reverse(direction)))
end

function inject_source_adjoint(m::AbstractModeBasis, direction::Direction,
                               ∂ψ::Tuple, ::Tuple{})
    Tuple(project_adjoint(m, SVector(∂ψ), direction))
end

"""
    ScalarWaveSource(u, n = 1.0)

Source of a [`ScalarWaveField`](@ref) at one end of a system, in the medium of
refractive index n (or its [`ScalarMediumModes`](@ref)): it emits the modes of u that
enter the system, and keeps of the field that reaches it the modes that leave the system
through it. See [`VectorialSource`](@ref).
"""
struct ScalarWaveSource{U, M} <: AbstractBidirectionalSource{U}
    u0::ScalarWaveField{U}
    uf::ScalarWaveField{U}
    medium::M
end

Functors.@functor ScalarWaveSource ()

function ScalarWaveSource(u::ScalarWaveField,
                          medium::Union{Number, ScalarMediumModes} = 1.0)
    ScalarWaveSource(copy(u), similar(u), ScalarMediumModes(u, medium))
end

Base.size(p::ScalarWaveSource) = size(p.u0)
Base.size(p::ScalarWaveSource, k::Integer) = size(p.u0, k)

reference_medium(p::ScalarWaveSource) = p.medium

function propagate!(u::ScalarWaveField, p::ScalarWaveSource, direction::Direction)
    launch_combine!(inject_source, (u.E, u.dzE), (p.u0.E, p.u0.dzE), (p.medium.modes,),
                    direction)
    u
end

function propagate_adjoint!(u::ScalarWaveField, p::ScalarWaveSource, direction::Direction)
    launch_combine!(inject_source_adjoint, (u.E, u.dzE), (), (p.medium.modes,), direction)
    u
end

emit(p::ScalarWaveSource) = copyto!(p.uf, p.u0)

function Base.zero(p::ScalarWaveSource;
                   medium::Union{Number, ScalarMediumModes} = p.medium)
    ScalarWaveSource(zero(p.u0), similar(p.u0), ScalarMediumModes(p.u0, medium))
end

Base.copy(p::ScalarWaveSource) = ScalarWaveSource(copy(p.u0), similar(p.u0), p.medium)
Base.fill!(p::ScalarWaveSource, u0::ScalarWaveField) = copyto!(p.u0, u0)

get_source(p::ScalarWaveSource) = p.u0

"""
    VectorialSource(u, ε = 1.0)

Source of a [`VectorialField`](@ref) at one end of a system, in the medium of
permittivity ε (or its [`VectorialMediumModes`](@ref)). At the input, it emits the
forward modes of u and keeps the backward modes of the field that reaches it, which
make the reflected field. At the output, it emits the backward modes of u (zero for a
field incident from the input only) and keeps the forward modes that reach it, the
transmitted field.
"""
struct VectorialSource{U, M} <: AbstractBidirectionalSource{U}
    u0::VectorialField{U}
    uf::VectorialField{U}
    medium::M
end

Functors.@functor VectorialSource ()

function VectorialSource(u::VectorialField,
                         medium::Union{Permittivity, VectorialMediumModes} = 1.0)
    VectorialSource(copy(u), similar(u), VectorialMediumModes(u, medium))
end

Base.size(p::VectorialSource) = size(p.u0)
Base.size(p::VectorialSource, k::Integer) = size(p.u0, k)

reference_medium(p::VectorialSource) = p.medium

function propagate!(u::VectorialField, p::VectorialSource, direction::Direction)
    launch_combine!(inject_source, (u.Ex, u.Ey, u.Hx, u.Hy),
                    (p.u0.Ex, p.u0.Ey, p.u0.Hx, p.u0.Hy), (p.medium.modes,), direction)
    u
end

function propagate_adjoint!(u::VectorialField, p::VectorialSource, direction::Direction)
    launch_combine!(inject_source_adjoint, (u.Ex, u.Ey, u.Hx, u.Hy), (),
                    (p.medium.modes,), direction)
    u
end

emit(p::VectorialSource) = copyto!(p.uf, p.u0)

function Base.zero(p::VectorialSource;
                   medium::Union{Permittivity, VectorialMediumModes} = p.medium)
    VectorialSource(zero(p.u0), similar(p.u0), VectorialMediumModes(p.u0, medium))
end

Base.copy(p::VectorialSource) = VectorialSource(copy(p.u0), similar(p.u0), p.medium)
Base.fill!(p::VectorialSource, u0::VectorialField) = copyto!(p.u0, u0)

get_source(p::VectorialSource) = p.u0

"""
    ScalarSource(u)

Source of a ScalarField at a face of a system of unidirectional components: emits u,
and passes the field that reaches it through unchanged (no medium, no projection).
"""
struct ScalarSource{U} <: AbstractBidirectionalSource{U}
    u0::ScalarField{U}
    uf::ScalarField{U}
end

Functors.@functor ScalarSource ()

ScalarSource(u::ScalarField) = ScalarSource(copy(u), similar(u))

Base.size(p::ScalarSource) = size(p.u0)
Base.size(p::ScalarSource, k::Integer) = size(p.u0, k)

reference_medium(::ScalarSource) = nothing

propagate!(u::ScalarField, ::ScalarSource, ::Direction) = u
propagate_adjoint!(u::ScalarField, ::ScalarSource, ::Direction) = u

emit(p::ScalarSource) = copyto!(p.uf, p.u0)

Base.zero(p::ScalarSource; medium = nothing) = ScalarSource(zero(p.u0), similar(p.u0))
Base.copy(p::ScalarSource) = ScalarSource(copy(p.u0), similar(p.u0))
Base.fill!(p::ScalarSource, u0::ScalarField) = copyto!(p.u0, u0)

get_source(p::ScalarSource) = p.u0

# A source that emits nothing: its pass can be skipped in a system without state
is_silent(::AbstractBidirectionalSource) = false
is_silent(p::ScalarSource) = iszero(p.u0.E)
