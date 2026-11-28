# Warm start on sequences of nearby problems (notebook 06): the fixed point is solved as a
# correction of the current state, so that the solution of the previous problem is a free
# initial guess. Needs supercells/supercells.jl (and what it needs) included before.

using Random

const WARMSTART = TOML.parsefile(joinpath(@__DIR__, "warmstart.toml"))
const WARM_STORED = joinpath(@__DIR__, "stored")

"""
    perturbed_sequence(base, delta_deg; steps, seed)

The angles (radians) of steps + 1 problems: `base`, then each pillar turned from the
previous problem by delta·ξ, ξ normal (MersenneTwister(seed)), as in an optimization.
"""
function perturbed_sequence(base, delta_deg; steps = WARMSTART["steps"],
                            seed = WARMSTART["seed"])
    rng = MersenneTwister(seed)
    seq = [Float64.(base)]
    for _ in 1:steps
        push!(seq, seq[end] .+ deg2rad(delta_deg) .* randn(rng, length(base)))
    end
    seq
end

"""Zero order of the transmitted field (Ex, Ey) for the input along x, as a fraction of
the incident amplitude."""
function zero_order(uf, system, p)
    t_fwd, _ = split_field(uf.transmitted, system.s_out.medium)
    scale = sqrt(p.n_air / p.n_sub) / order0(system.s_in.u0.Ex)
    scale .* [order0(t_fwd.Ex), order0(t_fwd.Ey)]
end

"""
    warm_sequence(p, num, m, seq; device, graph, release, cold_ends = false)

Solves the problems of `seq` (angles of the m × m copies) for an input along x, by
GMRES-DR from a zero state (cold) and from the solution of the previous problem (warm).
Every warm solve aims at the absolute residual of the cold solve of the same problem,
rtol times the norm of its right-hand side, so that the products compare at equal
accuracy; ΔT is the largest difference of the zero order with the cold solve. With
`cold_ends`, the cold solves of the problems other than the first and last one are
replaced by a single product, which gives the norm of their right-hand side (their
products and times are then -1 and NaN, and so is ΔT). Times: the solves, systems built.
"""
function warm_sequence(p, num, m, seq; device = identity, graph = false,
                       release = () -> nothing, cold_ends::Bool = false)
    n = length(seq)
    out = Dict{String, Any}("target" => zeros(n),
                            "cold_products" => fill(-1, n), "cold_time" => fill(NaN, n),
                            "warm_products" => zeros(Int, n), "warm_time" => zeros(n),
                            "dT" => fill(NaN, n))
    T_cold = Vector{Any}(nothing, n)
    warm_up_grid(p, num, m, supercell_eps(p, num, m, seq[1]); device, graph)
    for warm in (false, true)
        solver, prev = nothing, nothing
        for (k, θs) in enumerate(seq)
            GC.gc(true)
            release()
            system = supercell_system(p, num, m, supercell_eps(p, num, m, θs), :x; device)
            isnothing(solver) &&
                (solver = GmresDRSolver(system; memory = num.memory,
                                        deflation = num.deflation, storage = num.storage))
            ws = solver.workspace
            if !warm && cold_ends && 1 < k < n
                # Target only: the norm of the right-hand side, from one product
                solver.atol[] = zero(num.T)
                Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                    propagate(system, solver; itmax = 1, rtol = num.T(num.rtol), graph)
                end
                out["target"][k] = num.rtol * ws.residuals[1][1]
            else
                warm && !isnothing(prev) && copyto!(system.fp_state, prev)
                solver.atol[] = warm ? num.T(out["target"][k]) : zero(num.T)
                local T
                t = @elapsed begin
                    uf = propagate(system, solver; itmax = num.itmax,
                                   rtol = num.T(num.rtol), graph)
                    T = zero_order(uf, system, p)
                end
                key = warm ? "warm" : "cold"
                out[key * "_products"][k] = first(ws.element_niter)
                out[key * "_time"][k] = t
                if warm
                    isnothing(T_cold[k]) || (out["dT"][k] = maximum(abs.(T .- T_cold[k])))
                else
                    out["target"][k] = num.rtol * ws.residuals[1][1]
                    T_cold[k] = T
                end
                first(ws.converged) || @warn "problem $(k - 1) did not converge"
            end
            warm && (prev = copy(system.fp_state))
            system = nothing
        end
        solver = prev = nothing
    end
    GC.gc(true)
    release()
    out
end

# ---------------------------------------------------------------------------------------
# Cases and stored results
# ---------------------------------------------------------------------------------------

fmt_delta(δ) = replace(string(Float64(δ)), "." => "p")

"""Name of a case: unit, diagonal (5 × 5) or random (10 × 10), and its step."""
warm_name(case, δ) = "warm_$(case)_d$(fmt_delta(δ))"

"""The copies, base layout and numerics of a case (num: supercell_numerics(), with one
plane stored every ten slices for the random 10 × 10 supercell)."""
function warm_case(case::Symbol)
    num = supercell_numerics()
    case === :unit && return (; m = 1, base = [0.0], num, cold_ends = false)
    case === :diagonal &&
        return (; m = 5, base = copy_angles(:diagonal, 5), num, cold_ends = false)
    case === :random &&
        return (; m = 10, base = copy_angles(:random, 10), num = merge(num, (; step = 10)),
                cold_ends = true)
    throw(ArgumentError("unknown case $case"))
end

function read_warm(name)
    path = joinpath(WARM_STORED, name * ".json")
    isfile(path) || error("no stored result $name: compute it (see the flags at the top)")
    d = JSON.parsefile(path)
    Dict{String, Any}(k => (v isa AbstractVector ?
                            (endswith(k, "products") ? round.(Int, v) :
                             Float64[isnothing(x) ? NaN : x for x in v]) : v)
                      for (k, v) in d)
end

function write_warm(name, d)
    mkpath(WARM_STORED)
    clean(v) = v isa AbstractVector{<:AbstractFloat} ?
               [isfinite(x) ? x : nothing for x in v] : v
    open(io -> write(io, JSON.json(Dict(k => clean(v) for (k, v) in d))),
         joinpath(WARM_STORED, name * ".json"), "w")
    println("warmstart/stored/$name.json written")
end

"""
    warm_result(case, δ; compute, store, live, device, graph, release)

The result of a case: computed with `compute` (kept in data/ by `cached`, so that a later
run reads it from there), or when it is not stored and `live`; otherwise the stored
result. A computed result is written to stored/ with `store`, or when it was not stored.
"""
function warm_result(case::Symbol, δ; compute::Bool = false, store::Bool = false,
                     live::Bool = false, device = identity, graph = false,
                     release = () -> nothing)
    name = warm_name(case, δ)
    stored = isfile(joinpath(WARM_STORED, name * ".json"))
    compute || (live && !stored) || return read_warm(name)
    c = warm_case(case)
    d = cached(name, (name, c.num, WARMSTART["seed"], WARMSTART["steps"])) do
        seq = perturbed_sequence(c.base, δ)
        merge(warm_sequence(p_of_case(), c.num, c.m, seq; device, graph, release,
                            c.cold_ends),
              Dict{String, Any}("case" => string(case), "m" => c.m, "delta_deg" => δ,
                                "step" => c.num.step))
    end
    (store || !stored) && write_warm(name, d)
    d
end

p_of_case() = pillar(:scalloped)

"""Mean over the problems after the first (the steps of the sequence) of a quantity,
leaving out the entries not measured (NaN, or -1 for products)."""
function step_mean(v)
    w = filter(x -> isfinite(x) && x >= 0, Float64.(v[2:end]))
    isempty(w) ? NaN : sum(w) / length(w)
end
