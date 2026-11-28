# Components

```@meta
CurrentModule = FPSS
```

A system is a sequence of components between two sources. Each component bounded by
homogeneous media declares them, and the system inserts the flat interfaces between
neighbors. The bidirectional components act on [`ScalarWaveField`](@ref) or
[`VectorialField`](@ref), and the unidirectional ones act on [`ScalarField`](@ref), in
one direction only.

## Sources

```@docs
VectorialSource
ScalarWaveSource
ScalarSource
```

## Split-step propagation in structured layers

```@docs
VectorialBPM
ScalarWaveBPM
```

## Homogeneous layers and interfaces

```@docs
VectorialPropagator
ScalarWavePropagator
FlatInterface
Mirror
NoInterface
```

## Unidirectional components

```@docs
ASProp
ASBPM
```
