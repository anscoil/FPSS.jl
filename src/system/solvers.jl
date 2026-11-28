# Solvers of the fixed point of a system: adapters of the workspaces of Krylov.jl
# (GMRES, BiCGSTAB), of IterativeSolvers.jl (IDR(s)) and of the Solvers module (GMRES-DR,
# GCROT) to the linear operator of the system (see compute_linear_operator).

function FixedPointSolver(s::BidirectionalSystem, Workspace; kwargs...)
    r = similar(s.fp_state)
    v = getdata(r)
    n = length(v)
    S = typeof(v)
    ws = Workspace(n, n, S; kwargs...)
    T = real(eltype(v))
    BidirectionalSolver(ws, r, Ref(T(0.0)))
end

"""
    GmresSolver(system; memory = 20)

Restarted GMRES of Krylov.jl for the fixed point of the system, with a Krylov basis of
`memory` vectors in the working precision.
"""
function GmresSolver(s::BidirectionalSystem; memory = 20)
    FixedPointSolver(s, GmresWorkspace; memory)
end

"""
    BicgstabSolver(system)

BiCGStab of Krylov.jl for the fixed point of the system: two products per iteration,
little memory, but no convergence guarantee on the hard problems.
"""
function BicgstabSolver(s::BidirectionalSystem)
    FixedPointSolver(s, BicgstabWorkspace)
end

function krylov_solve!(solver::BidirectionalSolver{<:GmresWorkspace},
                       op::LinearOperator; kwargs...)
    gmres!(solver.workspace, op, getdata(solver.r); kwargs...)
end

function krylov_solve!(solver::BidirectionalSolver{<:BicgstabWorkspace},
                       op::LinearOperator; kwargs...)
    bicgstab!(solver.workspace, op, getdata(solver.r); kwargs...)
end

# Keywords of Krylov.jl (atol, rtol, itmax) for the other solvers; itmax = 0 sets no bound
# beyond the size of the problem
max_products(op, itmax) = itmax > 0 ? itmax : size(op, 2)
default_rtol(::BidirectionalSolver{W, P, T}) where {W, P, T} = sqrt(eps(T))

# IDR(s) of IterativeSolvers.jl

"""Workspace of IDR(s), with s the dimension of the shadow space."""
struct IdrsWorkspace{S}
    x::S
    s::Int
    stats::IterativeStats
end

IdrsWorkspace(m, n, S::Type; s = 4) = IdrsWorkspace(S(undef, n), s, IterativeStats())

Krylov.solution(ws::IdrsWorkspace) = ws.x

"""
    IdrsSolver(system; s = 4)

IDR(s) of IterativeSolvers.jl for the fixed point of the system, with a shadow space of
dimension s.
"""
IdrsSolver(system::BidirectionalSystem; s = 4) = FixedPointSolver(system, IdrsWorkspace; s)

function krylov_solve!(solver::BidirectionalSolver{<:IdrsWorkspace},
                       op::LinearOperator; atol = 0, rtol = default_rtol(solver),
                       itmax = 0, kwargs...)
    ws = solver.workspace
    fill!(ws.x, zero(eltype(ws.x)))
    # idrs! has no initial_zero: one more product for the initial residual, not counted
    _, history = idrs!(ws.x, op, getdata(solver.r); s = ws.s, abstol = atol,
                       reltol = rtol, maxiter = max_products(op, itmax), log = true,
                       kwargs...)
    record!(ws.stats, history)
end

# GMRES-DR

Krylov.solution(ws::GmresDRWorkspace) = ws.x

"""
    GmresDRSolver(system; memory = 40, deflation = 20, chunk = 2^12,
                  check_residual = true, storage = nothing, n_tasks = 1)

GMRES with deflated restarting for the fixed point of the system: a Krylov basis of at
most `memory` vectors, of which `deflation` harmonic Ritz vectors, approximations of the
slowest modes, are kept at each restart (0: restarted GMRES). `storage` is the element
type in which the basis is kept, e.g. `Complex{Float16}`, every product with it being
computed in the working precision, and `nothing` keeps the working precision. With
`check_residual`, the true residual b - A·x is computed when the residual estimated by
the solver reaches the tolerance, and the solve restarts from it if it is still too
large (the estimate drifts from it with a basis in reduced precision). `chunk` is the
number of rows of the basis processed at once at a restart, and `n_tasks` the number of
Julia tasks for the products with the basis on the host.

The dimensions of the fields after the first two are batch dimensions: their elements
are solved independently, each with its own basis, iterations and convergence, and every
array of the state must then start with the dimensions of the fields. Without batch
dimension, the state is a single problem, whatever its arrays.

After a solve, `solver.workspace` holds per element the products made
(`element_niter`), the convergence (`converged`) and the residual estimates
(`residuals`). A solve stopped by `itmax` can be continued with `resume = true` (see
[`fp_solve!`](@ref)).
"""
function GmresDRSolver(system::BidirectionalSystem; memory = 40, deflation = 20,
                       chunk = 2^12, check_residual = true, storage = nothing,
                       n_tasks = 1)
    FixedPointSolver(system, GmresDRWorkspace; memory, deflation, chunk, check_residual,
                     storage, n_tasks, layout = batch_layout(system))
end

state_leaves(::Nothing) = ()
state_leaves(a::AbstractArray) = (a,)
function state_leaves(t::Union{Tuple, NamedTuple})
    mapreduce(state_leaves, (a, b) -> (a..., b...), values(t); init = ())
end

# Blocks of the fields (P = Nx·Ny) and batch size B, checked against the state; nothing
# (single problem) without batch dimension
function batch_layout(s::BidirectionalSystem)
    dims = size(s.s_in)
    length(dims) ≥ 2 || throw(ArgumentError("fields of at least two dimensions required"))
    B = prod(dims[3:end]; init = 1)
    B == 1 && return nothing
    leaves = state_leaves(ca_views(s.fp_state, ComponentArrays.valkeys(s.fp_state)))
    for a in leaves
        ndims(a) ≥ length(dims) && size(a)[1:length(dims)] == dims ||
            throw(ArgumentError("state array of size $(size(a)) does not start with " *
                                "the dimensions $dims of the fields"))
    end
    BatchLayout(dims[1] * dims[2], B)
end

supports_resume(::GmresDRWorkspace) = true

function krylov_solve!(solver::BidirectionalSolver{<:GmresDRWorkspace},
                       op::LinearOperator; atol = 0, rtol = default_rtol(solver),
                       itmax = 0, resume::Bool = false, kwargs...)
    gmresdr!(solver.workspace, op, getdata(solver.r); atol, rtol,
             maxit = max_products(op, itmax), resume)
end

# GCROT

Krylov.solution(ws::GcrotWorkspace) = ws.x

"""
    GcrotSolver(system; inner = 30, outer = 30, truncation = :usage, decay = 0.5,
                storage = nothing)

GCROT for the fixed point of the system: `inner` GMRES steps on the projected operator
per outer iteration, an outer space of `outer` directions, from which the direction
least used by the recent corrections (`truncation = :usage`, with a memory `decay`
between 0 and 1) or the oldest one (`:oldest`) is dropped when it is full. `storage`:
element type of the stored vectors (e.g. `Complex{Float16}`), the working precision by
default. With `recycle = true` (keyword of [`fp_solve!`](@ref)), a solve starts from the
outer space of the previous one, its images recomputed with the new operator.
"""
function GcrotSolver(system::BidirectionalSystem; inner = 30, outer = 30,
                     truncation = :usage, decay = 0.5, storage = nothing)
    FixedPointSolver(system, GcrotWorkspace; inner, outer, truncation, decay, storage)
end

function krylov_solve!(solver::BidirectionalSolver{<:GcrotWorkspace},
                       op::LinearOperator; atol = 0, rtol = default_rtol(solver),
                       itmax = 0, recycle::Bool = false, kwargs...)
    gcrot!(solver.workspace, op, getdata(solver.r); atol, rtol,
           maxit = max_products(op, itmax), recycle)
end
