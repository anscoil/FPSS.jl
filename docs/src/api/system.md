# System and solvers

```@meta
CurrentModule = FPSS
```

[`propagate`](@ref) solves the fixed point of a system and returns its reflected and
transmitted fields. With a Krylov solver, the fixed point is solved to a tolerance
(`rtol`, relative to the norm of its right-hand side, or `atol`). With
`solver = nothing`, it is replaced by a number of plain round trips, the truncations of
the hierarchy. A solver is built for a system, and it can be reused for other systems
of the same size.

The cost of a Krylov solver is counted in products, each an application of the round
trip to a vector: GMRES and GMRES-DR make one per iteration, BiCGStab two. GMRES-DR is
the solver of the hard problems (resonances, supercells). Its memory is that of its
basis, `memory` vectors of the size of the state, which can be stored in reduced
precision.

## System

```@docs
BidirectionalSystem
propagate
fp_solve!
fp_solve_adjoint!
test_adjoint
```

## Krylov solvers

```@docs
GmresDRSolver
GmresSolver
BicgstabSolver
IdrsSolver
GcrotSolver
```
