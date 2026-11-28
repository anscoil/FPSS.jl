# Interface of the components of a bidirectional system.
#
# A component maps the field at its entrance to the field at its exit, in either
# direction: Forward propagates along +z from its left face, Backward along -z from its
# right face. Its state, if any, holds the amplitudes that it needs from the opposite
# pass (the unknowns of the fixed point). Its activations, if trainable, hold what its
# adjoint needs to compute the gradient of its parameters.

abstract type Trainability end

"""Trainability of a component without parameters to optimize (no activations stored)."""
struct Static <: Trainability end

"""Trainability of a component whose parameters get a gradient (activations stored)."""
struct Trainable <: Trainability end

"""
    AbstractBidirectionalComponent{M}

Supertype of the components of a [`BidirectionalSystem`](@ref), M being
[`Static`](@ref) or [`Trainable`](@ref). A component implements [`propagate!`](@ref)
and [`propagate_adjoint!`](@ref) in both directions. A component with a state (the
amplitudes that it needs from the opposite pass, unknowns of the fixed point) also
implements `FPSS.alloc_fp_state`, and a component bounded by homogeneous media
`FPSS.reference_medium` (or its left and right versions), so that the system inserts
the flat interfaces between neighbors.
"""
abstract type AbstractBidirectionalComponent{M <: Trainability} end

"""Parameters of a trainable component, as a NamedTuple of arrays."""
trainable(p::AbstractBidirectionalComponent{Static}) = NamedTuple()

function trainable(p::AbstractBidirectionalComponent{Trainable})
    error("$(nameof(typeof(p))) does not define its trainable parameters")
end

# Media on each face, nothing for a component without one: the system puts a flat
# interface between the media of two neighbors (see FlatInterface)
reference_medium(p::AbstractBidirectionalComponent) = nothing

reference_medium_left(p::AbstractBidirectionalComponent) = reference_medium(p)

reference_medium_right(p::AbstractBidirectionalComponent) = reference_medium(p)

state_arrays(::Nothing) = ()
state_arrays(state::NamedTuple) = Tuple(state)

"""State of the fixed point held by the component (a NamedTuple of arrays), or nothing."""
alloc_fp_state(u, p::AbstractBidirectionalComponent) = nothing

function alloc_activations(u, p::AbstractBidirectionalComponent{Static},
                           direction::Direction)
    nothing
end

function alloc_activations(u, p::AbstractBidirectionalComponent{Trainable},
                           direction::Direction)
    error("$(nameof(typeof(p))) does not define its activations")
end

function alloc_gradient(p::AbstractBidirectionalComponent{Trainable})
    map(similar, trainable(p))
end

"""
    propagate!(u, state, activations, p, direction)

Propagate the field u through the component p in the given direction, in place, reading
and updating its state; with activations, store what the gradient needs.
"""
function propagate!(u, state, activations, p::AbstractBidirectionalComponent,
                    direction::Direction)
    error("$(nameof(typeof(p))) does not implement propagate!")
end

function propagate!(u, state, p::AbstractBidirectionalComponent, direction::Direction)
    propagate!(u, state, nothing, p, direction)
end

"""
    propagate_adjoint!(∂v, ∂p, state, activations, p, direction)

Adjoint of propagate! with the same arguments, in place on the cotangent ∂v; with
activations, accumulate the gradient of the parameters into ∂p.
"""
function propagate_adjoint!(∂v, ∂p, state, activations, p::AbstractBidirectionalComponent,
                            direction::Direction)
    error("$(nameof(typeof(p))) does not implement propagate_adjoint!")
end

function propagate_adjoint!(u, state, p::AbstractBidirectionalComponent,
                            direction::Direction)
    propagate_adjoint!(u, nothing, state, nothing, p, direction)
end

# Sources inside components (the background of an absorber of the scattered field):
# switched off for the round trips of the linear operator, which must be linear
set_sources!(::Any, ::Bool) = nothing

# Sources at both ends of a system: the affine terms of the fixed point. A source emits
# a given field into the system, and combines it with the field that reaches it.
#
# Projection. A source with a medium (ScalarWaveSource, VectorialSource) keeps only the
# modes that leave the system through it: the output source keeps the forward modes of
# the field arriving at the exit face (and adds the backward modes of its own field), the
# input source the backward modes of the field arriving at the entrance face (and adds the
# forward modes of its own field). Its adjoint applies the adjoint projection, which
# annihilates the adjoint fields of the other direction in the same medium:
# decompose(m, ·, Backward) ∘ recompose(m, ·, Forward) = 0 (biorthogonality of the modes),
# so recompose_adjoint(m, ·, Forward) ∘ decompose_adjoint(m, ·, Backward) = 0. A source
# without medium (ScalarSource) has nothing to project: its field has one direction, and
# it passes the arriving field through unchanged.
#
# The gradient of FluxOptics relies on the projection (see system/chainrules.jl); the one
# of FPSS does not.

"""
    AbstractBidirectionalSource{U}

Supertype of the sources at the two ends of a [`BidirectionalSystem`](@ref): a source
[`emit`](@ref)s a given field into the system and combines it with the field that
reaches it (see [`VectorialSource`](@ref)).
"""
abstract type AbstractBidirectionalSource{U} end

function reference_medium(p::AbstractBidirectionalSource)
    error("$(nameof(typeof(p))) does not define its medium")
end

reference_medium_left(p::AbstractBidirectionalSource) = reference_medium(p)

reference_medium_right(p::AbstractBidirectionalSource) = reference_medium(p)

function propagate!(u, p::AbstractBidirectionalSource, direction::Direction)
    error("$(nameof(typeof(p))) does not implement propagate!")
end

function propagate_adjoint!(u, p::AbstractBidirectionalSource, direction::Direction)
    error("$(nameof(typeof(p))) does not implement propagate_adjoint!")
end

"""
    emit(source)

Field emitted by the source into the system, at the start of a pass.
"""
function emit(p::AbstractBidirectionalSource)
    error("$(nameof(typeof(p))) does not implement emit")
end

"""
    get_source(source)

Field given to the source at its construction.
"""
function get_source(p::AbstractBidirectionalSource)
    error("$(nameof(typeof(p))) does not implement get_source")
end

# Plane k of an array stacked along its last dimension
function slice_at(a::AbstractArray{T, N}, k::Integer) where {T, N}
    view(a, ntuple(_ -> Colon(), Val(N - 1))..., k)
end
