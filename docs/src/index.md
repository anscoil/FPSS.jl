# FPSS.jl

*The fixed-point split-step method: from the beam propagation method to full-wave
vectorial solutions.*

FPSS.jl propagates scalar and vectorial optical fields through structures sampled in
slices, in both directions, and closes the propagation by a fixed point. The same
computation spans a hierarchy of models: one forward pass is a multislice method in the
manner of the beam propagation method (BPM), a few round trips add the first
reflections, and the converged fixed point is the full-wave solution of Maxwell's
equations in the slices.

## The method in brief

- **State.** The field is propagated as a first-order system for a state continuous
  across the slices: (E, ∂zE) for scalar fields, the transverse components
  (Ex, Ey, Hx, Hy) for vectorial fields, stored in Fourier space over a periodic
  transverse grid.
- **Splitting.** The permittivity is split around a homogeneous reference medium, the
  gauge, in which the propagation is exact and diagonal in Fourier space, and the local
  corrections are applied slice by slice. The pixels crossed by a wall take the
  anisotropic smoothing of Farjadpour et al.
- **Fixed point.** The amplitudes travelling against each pass are stored along the
  domain, and they are the unknowns of the fixed point of a round trip, each pass
  propagating every component in the direction in which it decays. The fixed point is
  solved by Krylov methods, GMRES with deflated restarting (GMRES-DR) for the hard
  problems.
- **Hierarchy.** From a zero state, n round trips give the truncation Sn, and the
  converged solution S keeps every reflection.
- **Hardware.** The kernels run unchanged on the CPU and on CUDA GPUs. On the GPU, the
  round trip is replayed from a CUDA graph, and the Krylov basis can be stored in half
  precision.
- **Gradients.** The scalar components are differentiable: the gradient of a loss with
  respect to their index is computed through the adjoint fixed point (ChainRulesCore,
  e.g. with Zygote).

## Installation

Julia 1.12 or later:

```julia
using Pkg
Pkg.add(url = "https://github.com/anscoil/FPSS.jl")
```

For the GPU, add CUDA.jl to the environment, and the extension of FPSS.jl loads with it.

## Where to start

- [Getting started](getting_started.md): a slab against the Airy formula, the
  truncations of the fixed point, and a periodic array of pillars.
- [Tutorials](tutorials/index.md): the notebooks of the paper, from tomography of
  biological samples to supercells of 100 nanopillars, with their results.
- Reference: the [fields and media](api/fields.md), the [components](api/components.md),
  the [permittivity](api/permittivity.md), the [system and its solvers](api/system.md),
  and how to write [new components](api/extending.md).

## The paper

FPSS.jl is the companion code of the paper *From the beam propagation method to
full-wave vectorial solutions: a fixed-point split-step formulation for tomography and
nanophotonics*, whose results the tutorials reproduce.

FPSS.jl generalizes to bidirectional propagation the unidirectional split-step
components of [FluxOptics.jl](https://github.com/anscoil/FluxOptics.jl), a library of
differentiable optical simulation, and is meant to be integrated into it.
