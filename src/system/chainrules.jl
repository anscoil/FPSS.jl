# Gradient of a system by the implicit function theorem. The round trip of propagate is
# differentiated through the rules of its components (propagate! and propagate_adjoint!,
# with the activations of the trainable ones), the fixed point it starts from being held
# constant; apply_implicit adds the dependence of the fixed point on the parameters: the
# adjoint fixed point, solved with the same solver, sourced by the cotangents of the
# outputs, and one adjoint round trip from it; nothing without state. Scalar fields only
# (VectorialBPM has no adjoint).

copy_tangent!(dest::AbstractArray, src::AbstractArray) = copyto!(dest, src)
copy_tangent!(dest::AbstractArray, src) = fill!(dest, 0)

tangent_component(∂u, name::Symbol) = getproperty(∂u, name)
tangent_component(::AbstractZero, ::Symbol) = ZeroTangent()

function set_adjoint_source!(p::ScalarSource, ∂u)
    copy_tangent!(p.u0.E, tangent_component(∂u, :E))
    p.u0
end

function set_adjoint_source!(p::ScalarWaveSource, ∂u)
    copy_tangent!(p.u0.E, tangent_component(∂u, :E))
    copy_tangent!(p.u0.dzE, tangent_component(∂u, :dzE))
    p.u0
end

function ChainRulesCore.rrule(::typeof(apply_implicit), ufr, s, solver; kwargs...)
    # Without state, the outputs do not depend on a fixed point
    isempty(s.fp_state) &&
        return ufr, _ -> (NoTangent(), ZeroTangent(), NoTangent(), NoTangent())
    function pullback(∂u_out)
        ∂uf, ∂ur = ∂u_out
        s_in, s_out = s.s_in_adj, s.s_out_adj
        set_adjoint_source!(s_in, ∂ur)
        set_adjoint_source!(s_out, ∂uf)
        fp_state_adj = fp_solve_adjoint!(s, solver; kwargs...)
        copyto!(s.tmp_state, fp_state_adj)
        ∂ufr = compute_roundtrip_adjoint!(s, s_in, s_out, s.tmp_state)
        return NoTangent(), ∂ufr, NoTangent(), NoTangent()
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
    pullback(∂v) = (NoTangent(), propagate_adjoint!(∂v, p, direction), NoTangent(),
                    NoTangent())
    return v, pullback
end

function ChainRulesCore.rrule(::typeof(emit), p::AbstractBidirectionalSource)
    pullback(∂u) = NoTangent(), NoTangent()
    return emit(p), pullback
end
