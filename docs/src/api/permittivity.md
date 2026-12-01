# Permittivity

```@meta
CurrentModule = FPSS
```

The vectorial components take, in each pixel of each slice, an isotropic permittivity or
a tensor decoupled from z. A structure is painted into a [`SmoothingMap`](@ref), one
medium after the other, and the pixels crossed by a wall then take the anisotropic smoothing
of Farjadpour et al., the mean of ε along the wall and its harmonic mean across it. A shape
is a function of a point `p` (a tuple of coordinates) returning `(d, n, κ)`: the signed
distance to its wall (negative inside), the outward normal of the nearest wall, and the
curvature of that wall.

## Tensors

```@docs
Permittivity
ZDecEpsilon
Epsilon
permittivity
```

## Smoothing of the walls

```@docs
SmoothingMap
paint!
smoothed_permittivity
PlanarFill
Supersample
planar_fill
smoothed_tensor
```
