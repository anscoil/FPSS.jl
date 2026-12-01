# System: the components between two sources, with a flat interface between the media of
# every two neighbors; its fixed point, solved by plain iterations or by a Krylov solver.

"""
    BidirectionalSystem(s_in, s_out, components...)
    BidirectionalSystem(s_in, components...)

Optical system of the components between the source `s_in`, at the input (left), and the
source `s_out`, at the output (right). Without `s_out`, a source of field zero in the
reference medium on the right of the last component. Between every two neighbors, the
system inserts the [`FlatInterface`](@ref) between their reference media. Its fixed
point, the amplitudes held in the states of the components, is solved by
[`propagate`](@ref) or [`fp_solve!`](@ref).
"""
struct BidirectionalSystem{S1, S2, C, P, A, K}
    s_in::S1
    s_out::S2
    s_in_adj::S1
    s_out_adj::S2
    s_in_zero::S1
    s_out_zero::S2
    components::C
    fp_state::P
    fp_state_adj::P
    tmp_state::P
    activations_fwd::A
    activations_bwd::A
    keys::K
end

Functors.@functor BidirectionalSystem (components,)

_interleave(ifaces::Tuple{T}, ::Tuple{}) where {T} = ifaces
_interleave(ifaces, comps) =
    (first(ifaces), first(comps), _interleave(Base.tail(ifaces), Base.tail(comps))...)

# Arrays held by the components (fixed-point states, activations), gathered in one
# ComponentArray of element type T on the device of u0; a component without any holds an
# empty array
function system_array(u0, keys::Tuple, parts::Tuple)
    T = eltype(u0)
    flat = map(p -> fmap(x -> isnothing(x) ? T[] : collect(T, x), p), parts)
    backend = get_backend(first(Functors.children(u0)))
    adapt(backend, ComponentArray(NamedTuple{keys}(flat)))
end

function ca_view(ca::ComponentArray, k::Val)
    v = getproperty(ca, k)
    if Functors.isleaf(v) && isempty(v)
        nothing
    else
        fmap(x -> isempty(x) ? nothing : x, NamedTuple(v))
    end
end

ca_view(ca::ComponentArray, k::Symbol) = ca_view(ca, Val(k))

ca_views(ca::ComponentArray, ks::Tuple) = map(k -> ca_view(ca, k), ks)
ca_views(::Nothing, ks::Tuple) = map(_ -> nothing, ks)

function BidirectionalSystem(s_in::AbstractBidirectionalSource{U},
                             s_out::AbstractBidirectionalSource{U},
                             components::Vararg{AbstractBidirectionalComponent}) where {U}
    s_in_adj = zero(s_in)
    s_out_adj = zero(s_out)
    s_in_zero = zero(s_in)
    s_out_zero = zero(s_out)
    u0 = get_source(s_in)
    all_nodes = (s_in, components..., s_out)
    flat_interfaces = map(
        (l, r) -> FlatInterface(reference_medium_right(l), reference_medium_left(r)),
        Base.front(all_nodes),
        Base.tail(all_nodes)
    )
    all_components = _interleave(flat_interfaces, components)
    keys = ntuple(i -> Symbol(:c, i), length(all_components))
    fp_state = system_array(u0, keys, map(c -> alloc_fp_state(u0, c), all_components))
    fp_state .= 0
    fp_state_adj = copy(fp_state)
    tmp_state = copy(fp_state)
    activations_fwd = system_array(
        u0, keys, map(c -> alloc_activations(u0, c, Forward()), all_components))
    activations_bwd = system_array(
        u0, keys, map(c -> alloc_activations(u0, c, Backward()), all_components))
    BidirectionalSystem(s_in, s_out, s_in_adj, s_out_adj, s_in_zero, s_out_zero,
                        all_components, fp_state, fp_state_adj, tmp_state,
                        activations_fwd, activations_bwd, keys)
end

function BidirectionalSystem(s_in::AbstractBidirectionalSource,
                             components::Vararg{AbstractBidirectionalComponent})
    medium = reference_medium_right(last(components))
    isnothing(medium) && !isnothing(reference_medium(s_in)) && throw(ArgumentError(
        "the last component must define a reference medium on its right side"))
    s_out = zero(s_in; medium)
    BidirectionalSystem(s_in, s_out, components...)
end

function compute_roundtrip!(s::BidirectionalSystem,
                            s_in::AbstractBidirectionalSource,
                            s_out::AbstractBidirectionalSource,
                            fp_state::ComponentArray,
                            activations_fwd::Union{Nothing, ComponentArray},
                            activations_bwd::Union{Nothing, ComponentArray})
    fp_states = @ignore_derivatives map(k -> ca_view(fp_state, k), s.keys)
    activations_fwd = @ignore_derivatives map(k -> ca_view(activations_fwd, k), s.keys)
    activations_bwd = @ignore_derivatives map(k -> ca_view(activations_bwd, k), s.keys)
    u = emit(s_in)
    if !(@ignore_derivatives skip_pass(fp_state, s_in))
        for (p, state, activations) in zip(s.components, fp_states, activations_fwd)
            u = propagate!(u, state, activations, p, Forward())
        end
    end
    uf = propagate!(u, s_out, Forward())
    u = emit(s_out)
    if !(@ignore_derivatives skip_pass(fp_state, s_out))
        for (p, state, activations) in zip(s.components[end:-1:1],
                                           reverse(fp_states),
                                           reverse(activations_bwd))
            u = propagate!(u, state, activations, p, Backward())
        end
    end
    ur = propagate!(u, s_in, Backward())
    (uf, ur)
end

# Without state, the two passes are independent: the pass of a source that emits nothing
# gives a zero field, which reaches the other source without going through the components
skip_pass(fp_state, source) = isempty(fp_state) && is_silent(source)

fold_components(f, u, ::Tuple{}, ::Tuple{}) = u
function fold_components(f, u, components::Tuple, states::Tuple)
    fold_components(f, f(u, first(components), first(states)),
                    Base.tail(components), Base.tail(states))
end

fold_components_reverse(f, u, ::Tuple{}, ::Tuple{}) = u
function fold_components_reverse(f, u, components::Tuple, states::Tuple)
    fold_components_reverse(f, f(u, last(components), last(states)),
                            Base.front(components), Base.front(states))
end

function compute_roundtrip!(s::BidirectionalSystem,
                            s_in::AbstractBidirectionalSource,
                            s_out::AbstractBidirectionalSource,
                            fp_state::ComponentArray)
    fp_states = ca_views(fp_state, ComponentArrays.valkeys(fp_state))
    fwd(u, p, state) = propagate!(u, state, nothing, p, Forward())
    bwd(u, p, state) = propagate!(u, state, nothing, p, Backward())
    u = fold_components(fwd, emit(s_in), s.components, fp_states)
    uf = propagate!(u, s_out, Forward())
    u = fold_components_reverse(bwd, emit(s_out), s.components, fp_states)
    ur = propagate!(u, s_in, Backward())
    (uf, ur)
end

function compute_roundtrip_adjoint!(s::BidirectionalSystem,
                                    s_in_adj::AbstractBidirectionalSource,
                                    s_out_adj::AbstractBidirectionalSource,
                                    fp_state::ComponentArray)
    fp_states = ca_views(fp_state, ComponentArrays.valkeys(fp_state))
    bwd(u, p, state) = propagate_adjoint!(u, state, p, Backward())
    fwd(u, p, state) = propagate_adjoint!(u, state, p, Forward())
    u = propagate_adjoint!(emit(s_in_adj), s_in_adj, Backward())
    ∂uf = fold_components(bwd, u, s.components, fp_states)
    u = propagate_adjoint!(emit(s_out_adj), s_out_adj, Forward())
    ∂ur = fold_components_reverse(fwd, u, s.components, fp_states)
    (∂uf, ∂ur)
end

function without_sources(f, s::BidirectionalSystem)
    foreach(c -> set_sources!(c, false), s.components)
    try
        f()
    finally
        foreach(c -> set_sources!(c, true), s.components)
    end
end

# Round trip of a linear operator replayed from a recording of its kernels (a CUDA graph,
# in the CUDA extension): the generic method runs it directly
recorded_roundtrip(roundtrip!, backend) = roundtrip!

# Linear operator v -> v - G·v of the fixed point, G the round trip without sources, run
# on tmp_state. With graph = true, the round trips may be replayed from a graph recorded
# once per operator (see recorded_roundtrip): on a GPU, the launches of the many small
# kernels of a round trip are then made once, by the recording.
function compute_linear_operator(s::BidirectionalSystem; adjoint::Bool = false,
                                 graph::Bool = false)
    s_in, s_out, state = s.s_in_zero, s.s_out_zero, s.tmp_state
    roundtrip!() = without_sources(() -> compute_roundtrip!(s, s_in, s_out, state), s)
    roundtrip_adjoint!() = without_sources(
        () -> compute_roundtrip_adjoint!(s, s_in, s_out, state), s)
    if graph
        backend = get_backend(getdata(state))
        linear_operator(getdata(state), recorded_roundtrip(roundtrip!, backend),
                        recorded_roundtrip(roundtrip_adjoint!, backend), adjoint)
    else
        linear_operator(getdata(state), roundtrip!, roundtrip_adjoint!, adjoint)
    end
end

# res = α·(v - G·v) + β·res, the round trip G running on state
function apply_roundtrip!(res, v, α, β, state, roundtrip!)
    @. state = v
    roundtrip!()
    if iszero(β)
        @. res = α * (v - state)
    else
        @. res = α * (v - state) + β * res
    end
    res
end

function linear_operator(state, roundtrip!, roundtrip_adjoint!, adjoint::Bool)
    T, n, S = eltype(state), length(state), typeof(state)
    prod!(res, v, α, β) = apply_roundtrip!(res, v, α, β, state, roundtrip!)
    ctprod!(res, v, α, β) = apply_roundtrip!(res, v, α, β, state, roundtrip_adjoint!)
    if adjoint
        LinearOperator(T, n, n, false, false, ctprod!, nothing, prod!; S)
    else
        LinearOperator(T, n, n, false, false, prod!, nothing, ctprod!; S)
    end
end

# Solver of the fixed point: a workspace (see solvers.jl), the right-hand side r of the
# correction, and the absolute tolerance, set by the first converged solve
struct BidirectionalSolver{W, P, T}
    workspace::W
    r::P
    atol::Ref{T}
end

# Whether a solver can continue a solve stopped by itmax (resume = true)
supports_resume(::Any) = false

# Correction of the last solve, as the data vector of the state
function fp_correction(solver::BidirectionalSolver)
    res = getdata(Krylov.solution(solver.workspace))
    res isa Tuple ? first(res) : res
end

"""
    fp_solve!(s, solver; n_warm_start = 0, graph = false, resume = false, kwargs...)

Fixed point of the system by the Krylov solver, as a correction of the current state
(which is the initial guess). With `resume = true`, continue the previous solve, stopped
by `itmax`, where it stopped (GmresDRSolver only): the correction that it added to the
state is first removed, and the right-hand side kept in the solver is reused, so that
the solve makes the same products as a single one; `itmax` then bounds the products of
this call. With `graph = true`, the products replay a recording of the round trip (a CUDA
graph, with CUDA loaded and the state on the GPU; ignored elsewhere), recorded at the
first product of the solve: the same result, without the cost of launching its kernels.
"""
function fp_solve!(s::BidirectionalSystem, solver::BidirectionalSolver;
                   n_warm_start = 0, graph::Bool = false, resume::Bool = false,
                   kwargs...)
    s_in, s_out = s.s_in, s.s_out
    v0 = getdata(s.fp_state)
    vr = getdata(solver.r)
    if resume
        supports_resume(solver.workspace) ||
            throw(ArgumentError("resume = true needs a solver that can resume a solve " *
                                "(GmresDRSolver)"))
        # Back to the state of the stopped solve, whose right-hand side is still in r
        v0 .-= fp_correction(solver)
    else
        if n_warm_start > 0
            fp_solve!(s; itmax = n_warm_start)
        end
        @. vr = v0
        compute_roundtrip!(s, s_in, s_out, solver.r)
        @. vr -= v0
    end
    op = compute_linear_operator(s; graph)
    if resume
        krylov_solve!(solver, op; atol = solver.atol[], resume, kwargs...)
    else
        krylov_solve!(solver, op; atol = solver.atol[], kwargs...)
    end
    v0 .+= fp_correction(solver)
    if solver.workspace.stats.solved && iszero(solver.atol[])
        @. vr = v0
        compute_roundtrip!(s, s_in, s_out, solver.r)
        @. vr -= v0
        solver.atol[] = norm(vr)
    end
    s.fp_state
end

"""
    fp_solve!(s; itmax = 20, rtol = nothing, history = nothing)

Plain fixed-point (Neumann) iterations x ← G·x + b from the current state, at most
`itmax` of them. With `rtol`, stop as soon as the increment ‖x_k - x_{k-1}‖ falls below
`rtol`·‖x_k‖ (from x = 0, the increment is the last term G^(k-1)·b of the series). With
a vector `history`, push the increment of each iteration: its length is then the number
of iterations made.
"""
function fp_solve!(s::BidirectionalSystem; itmax = 20, rtol = nothing, history = nothing,
                   kwargs...)
    s_in, s_out = s.s_in, s.s_out
    track = !isnothing(rtol) || !isnothing(history)
    v = getdata(s.fp_state)
    # tmp_state is free here: propagate fills it only after the solve
    prev = track ? getdata(s.tmp_state) : nothing
    for i in 1:itmax
        track && copyto!(prev, v)
        compute_roundtrip!(s, s_in, s_out, s.fp_state)
        track && neumann_increment!(v, prev, rtol, history) && break
    end
    s.fp_state
end

# Increment of a fixed-point iteration (prev is overwritten with it): pushed to history,
# and true when it is below rtol relative to the iterate
function neumann_increment!(v, prev, rtol, history)
    @. prev = v - prev
    δ = norm(prev)
    isnothing(history) || push!(history, Float64(δ))
    !isnothing(rtol) && δ <= rtol * norm(v)
end

function fp_solve!(s::BidirectionalSystem, ::Nothing; kwargs...)
    fp_solve!(s; itmax = 1, kwargs...)
end

"""
    fp_solve_adjoint!(s, solver; n_warm_start = 0, graph = false, resume = false,
                      kwargs...)
    fp_solve_adjoint!(s; itmax = 20, rtol = nothing, history = nothing)

Adjoint fixed point of the system, by a Krylov solver or by plain iterations, as
[`fp_solve!`](@ref) for the fixed point. The adjoint incident fields are those of the
adjoint sources of the system. Used by the gradient of [`propagate`](@ref).
"""
function fp_solve_adjoint!(s::BidirectionalSystem, solver::BidirectionalSolver;
                           n_warm_start = 0, graph::Bool = false, resume::Bool = false,
                           kwargs...)
    s_in, s_out = s.s_in_adj, s.s_out_adj
    v0 = getdata(s.fp_state_adj)
    vr = getdata(solver.r)
    if resume
        supports_resume(solver.workspace) ||
            throw(ArgumentError("resume = true needs a solver that can resume a solve " *
                                "(GmresDRSolver)"))
        v0 .-= fp_correction(solver)
    else
        if n_warm_start > 0
            fp_solve_adjoint!(s; itmax = n_warm_start)
        end
        @. vr = v0
        compute_roundtrip_adjoint!(s, s_in, s_out, solver.r)
        @. vr -= v0
    end
    op = compute_linear_operator(s; adjoint = true, graph)
    if resume
        krylov_solve!(solver, op; resume, kwargs...)
    else
        krylov_solve!(solver, op; kwargs...)
    end
    v0 .+= fp_correction(solver)
    if solver.workspace.stats.solved && iszero(solver.atol[])
        @. vr = v0
        compute_roundtrip_adjoint!(s, s_in, s_out, solver.r)
        @. vr -= v0
        solver.atol[] = norm(vr)
    end
    s.fp_state_adj
end

function fp_solve_adjoint!(s::BidirectionalSystem; itmax = 20, rtol = nothing,
                           history = nothing, kwargs...)
    s_in, s_out = s.s_in_adj, s.s_out_adj
    track = !isnothing(rtol) || !isnothing(history)
    v = getdata(s.fp_state_adj)
    prev = track ? similar(v) : nothing
    for i in 1:itmax
        track && copyto!(prev, v)
        compute_roundtrip_adjoint!(s, s_in, s_out, s.fp_state_adj)
        track && neumann_increment!(v, prev, rtol, history) && break
    end
    s.fp_state_adj
end

function fp_solve_adjoint!(s::BidirectionalSystem, ::Nothing; kwargs...)
    fp_solve_adjoint!(s; itmax = 1, kwargs...)
end

apply_implicit(ufr, s, solver; kwargs...) = ufr

combine_implicit(ufr, ufri) = ufr

"""
    propagate(s, solver; kwargs...)

Fields of the system, `(reflected, transmitted)`: the fixed point is solved by `solver`
(keywords of fp_solve!), then one round trip from it gives the fields. With
`solver = nothing`, the fixed point is replaced by `itmax` plain iterations (default 1)
from the current state: `itmax = 0` is a single round trip from it (from zero for a new
system: the double pass of a BPM on a mirror, rMSBP), `itmax = 1` two round trips.
From zero, `itmax = n - 1` is the truncation of n round trips, FPSS-Sn (or Tn) of the
paper. The two fields of that last round trip do not come from the same state: its
forward pass gives the transmitted field from the state of the iterations, its backward
pass the reflected field from the state that this forward pass updates. From zero, the
transmitted field of Sn thus keeps the reflections up to order 2(n - 1) and the
reflected field those up to order 2n - 1: one round trip gives a multislice transmitted
field and single reflections. With a stateless component (transfer form), the forward
pass of the first round trip is the forward SSNP; its reflected field, the same scheme
run back from the output, is not an output of the SSNP.
Without state (unidirectional components only), a single pass, whatever the solver.
"""
function propagate(s::BidirectionalSystem,
                   solver::Union{Nothing, BidirectionalSolver}; kwargs...)
    # Without state, there is no fixed point to solve
    fp_state = @ignore_derivatives isempty(s.fp_state) ? s.fp_state :
                                   fp_solve!(s, solver; kwargs...)
    s_in, s_out = @ignore_derivatives s.s_in, s.s_out
    @ignore_derivatives copyto!(s.tmp_state, fp_state)
    ufr = compute_roundtrip!(s, s_in, s_out, s.tmp_state,
                             s.activations_fwd, s.activations_bwd)
    ufri = apply_implicit(ufr, s, solver; kwargs...)
    uf, ur = combine_implicit(ufr, ufri)
    (reflected = ur, transmitted = uf)
end

"""
    test_adjoint(s, rand!)

Dot-product test of the linear operator of the fixed point and of its adjoint, around
the current state: |⟨A·x, y⟩ - ⟨x, A'·y⟩| / |⟨A·x, y⟩| for random x, y filled by rand!.
"""
function test_adjoint(s::BidirectionalSystem, rand!)
    op = compute_linear_operator(s)
    v0 = getdata(s.fp_state)
    x, y = similar(v0), similar(v0)
    rand!(x)
    rand!(y)
    Ax, Ay = similar(x), similar(y)
    op.prod!(Ax, x, one(eltype(x)), zero(eltype(x)))
    op.ctprod!(Ay, y, one(eltype(y)), zero(eltype(y)))
    lhs, rhs = dot(Ax, y), dot(x, Ay)
    abs(lhs - rhs) / abs(lhs)
end
