# Gradient of a system by the implicit function theorem. The round trip of propagate is
# differentiated through the rules of its components (propagate! and propagate_adjoint!,
# with the activations of the trainable ones); the state arrays carry the cotangents of
# the stored amplitudes from one adjoint pass to the other. The pullback of
# apply_implicit, which runs before the one of the round trip, sets them to the adjoint
# fixed point λ (solved with the same solver, sourced by the cotangents of the outputs):
# the adjoint round trip then gives, with the cotangents of the outputs and λ for the
# final state, out_pᴴ·∂out + G_pᴴ·λ, the whole gradient. Nothing to do without state.
# Scalar fields only (VectorialBPM has no adjoint).

copy_tangent!(dest::AbstractArray, src::AbstractArray) = copyto!(dest, src)
copy_tangent!(dest::AbstractArray, src) = fill!(dest, 0)

tangent_component(∂u, name::Symbol) = unthunk(getproperty(∂u, name))
tangent_component(::AbstractZero, ::Symbol) = ZeroTangent()

# Cotangent of a field as a field of the shape of v: a NamedTuple or a Tangent from the
# loss (missing or zero components as zero arrays), copied since the adjoints work in
# place
cotangent_field(v::AbstractField, ∂v::AbstractField) = ∂v

function cotangent_field(v::AbstractField, ∂v)
    data, rebuild = Functors.functor(v)
    names = keys(data)
    arrays = map(names, values(data)) do name, a
        c = tangent_component(∂v, name)
        c isa AbstractArray ? copy(c) : zero(a)
    end
    rebuild(NamedTuple{names}(arrays))
end

function set_adjoint_source!(p::ScalarSource, ∂u)
    copy_tangent!(p.u0.E, tangent_component(∂u, :E))
    p.u0
end

function set_adjoint_source!(p::ScalarWaveSource, ∂u)
    copy_tangent!(p.u0.E, tangent_component(∂u, :E))
    copy_tangent!(p.u0.dzE, tangent_component(∂u, :dzE))
    p.u0
end

# The cotangents pass from one adjoint pass to the other through the state, out of sight of
# Zygote, which skips the pullbacks of an output without cotangent: with a state, the
# pullback gives zero fields to both outputs, so that both adjoint passes run.
#
# FluxOptics gives them instead the two fields of one more adjoint round trip from λ (the
# adjoint of the backward pass at the exit face for uf, of the forward pass at the
# entrance face for ur). They are never empty, which also makes both adjoint passes run,
# but they are not zero: they reach the pullbacks of the sources, whose adjoint
# projection annihilates them, each being an adjoint field of the other direction in the
# medium of the source (see Projection in components/interface.jl). This holds for every
# source of FluxOptics; with a source without projection (ScalarSource), the fields would
# enter the components and the gradient would be wrong. The zero fields need no
# projection, and spare that round trip.
function ChainRulesCore.rrule(::typeof(apply_implicit), ufr, s, solver; kwargs...)
    function pullback(∂u_out)
        isempty(s.fp_state) && return NoTangent(), ZeroTangent(), NoTangent(), NoTangent()
        ∂uf, ∂ur = ∂u_out isa AbstractZero ? (∂u_out, ∂u_out) : ∂u_out
        set_adjoint_source!(s.s_in_adj, ∂ur)
        set_adjoint_source!(s.s_out_adj, ∂uf)
        copyto!(s.tmp_state, fp_solve_adjoint!(s, solver; kwargs...))
        return NoTangent(), map(zero, ufr), NoTangent(), NoTangent()
    end
    return ufr, pullback
end

function ChainRulesCore.rrule(::typeof(combine_implicit), ufr, ufri)
    pullback(∂ufr) = NoTangent(), ∂ufr, ∂ufr
    return ufr, pullback
end

function ChainRulesCore.rrule(::typeof(propagate!), u, state, activations,
                              p::P, direction::Direction
                              ) where {P <: AbstractBidirectionalComponent{Trainable}}
    activations = isnothing(activations) ? alloc_activations(u, p, direction) : activations
    v = propagate!(u, state, activations, p, direction)
    function pullback(∂v)
        ∂p = alloc_gradient(p)
        ∂u = propagate_adjoint!(∂v, ∂p, state, activations, p, direction)
        return (NoTangent(), ∂u, NoTangent(), NoTangent(), Tangent{P}(; ∂p...), NoTangent())
    end
    return v, pullback
end

function ChainRulesCore.rrule(::typeof(propagate!), u, state, ::Nothing,
                              p::P, direction::Direction
                              ) where {P <: AbstractBidirectionalComponent{Static}}
    v = propagate!(u, state, p, direction)
    function pullback(∂v)
        ∂u = propagate_adjoint!(∂v, state, p, direction)
        return (NoTangent(), ∂u, NoTangent(), NoTangent(), NoTangent(), NoTangent())
    end
    return v, pullback
end

function ChainRulesCore.rrule(::typeof(propagate!), u, p::P, direction::Direction
                              ) where {P <: AbstractBidirectionalSource}
    v = propagate!(u, p, direction)
    function pullback(∂v)
        ∂u = propagate_adjoint!(cotangent_field(v, ∂v), p, direction)
        return NoTangent(), ∂u, NoTangent(), NoTangent()
    end
    return v, pullback
end

function ChainRulesCore.rrule(::typeof(emit), p::AbstractBidirectionalSource)
    pullback(∂u) = NoTangent(), NoTangent()
    return emit(p), pullback
end
