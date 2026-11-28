# New components

```@meta
CurrentModule = FPSS
```

A component is a subtype of [`AbstractBidirectionalComponent`](@ref) that implements
[`propagate!`](@ref) and [`propagate_adjoint!`](@ref) in both directions. A component
that needs amplitudes from the opposite pass keeps them in a state, which it allocates
with `FPSS.alloc_fp_state(u, p)` (a NamedTuple of arrays): the states of all the
components are the unknowns of the fixed point, gathered by the system. A component
bounded by homogeneous media returns them with `FPSS.reference_medium(p)` (or
`FPSS.reference_medium_left` and `FPSS.reference_medium_right`), so that the system
inserts the interfaces with its neighbors. A [`Trainable`](@ref) component also defines
`FPSS.trainable(p)`, its parameters, and `FPSS.alloc_activations`, what its adjoint
needs to compute their gradient.

The adjoint must be the exact adjoint of the propagation: [`test_adjoint`](@ref) checks
it on the linear operator of a system.

```@docs
AbstractBidirectionalComponent
Static
Trainable
propagate!
propagate_adjoint!
AbstractBidirectionalSource
emit
get_source
```
