# Unidirectional components, on ScalarField: stateless propagations of one direction,
# each a sequence of elementary operators (steps), each diagonal in
# Fourier space (propagation kernel) or in real space (mask between a backward and a
# forward FFT). Every elementary operator is symmetric in its basis, so that:
# - Forward applies the steps in order, Backward in reverse order (the reciprocal pass,
#   from the exit face along -z);
# - the adjoint of a pass applies the steps of that pass in reverse order, each with its
#   kernel or mask conjugated (the FFT pair is its own adjoint: bfft = fftᴴ).
# A component defines n_steps(p) and
# apply_step!(u, p, i, activations, ∂p, Val(adjoint), direction), the direction of the
# pass for the steps that depend on it (the background of an absorber).
# Its fields have no medium: the system puts no interface between them.

abstract type AbstractUnidirectional{M} <: AbstractBidirectionalComponent{M} end

step_order(p::AbstractUnidirectional, ::Forward) = 1:n_steps(p)
step_order(p::AbstractUnidirectional, ::Backward) = n_steps(p):-1:1

function propagate!(u::ScalarField, ::Nothing, activations, p::AbstractUnidirectional,
                    direction::Direction)
    for i in step_order(p, direction)
        apply_step!(u, p, i, activations, nothing, Val(false), direction)
    end
    u
end

function propagate_adjoint!(∂v::ScalarField, ∂p, ::Nothing, activations,
                            p::AbstractUnidirectional, direction::Direction)
    for i in reverse(step_order(p, direction))
        apply_step!(∂v, p, i, activations, ∂p, Val(true), direction)
    end
    ∂v
end

maybe_conj(a, ::Val{false}) = a
maybe_conj(a, ::Val{true}) = conj(a)

# Kernel exp(i·kz·z) of the angular spectrum in a medium of index n0, on the Fourier grid
# of u, on its device; evanescent orders decay
function angular_spectrum_kernel(u::ScalarField, n0::Real, z::Real)
    T = real(eltype(u.E))
    ns = size(u.E)[1:2]
    k = 2π / u.lambda * n0
    kx = 2π .* fftfreq(ns[1], 1 / u.ds[1])
    ky = 2π .* fftfreq(ns[2], 1 / u.ds[2])
    H = [Complex{T}(cis(z * sqrt(complex(k^2 - a^2 - b^2)))) for a in kx, b in ky]
    copyto!(similar(u.E, Complex{T}, ns), H)
end

apply_kernel!(u::ScalarField, H, adjoint::Val) = (u.E .*= maybe_conj.(H, adjoint); u)

"""
    ASProp(u, z, n0 = 1.0)

Angular spectrum propagation of a ScalarField over z in a homogeneous medium of index n0.
"""
struct ASProp{H} <: AbstractUnidirectional{Static}
    kernel::H
end

Functors.@functor ASProp ()

ASProp(u::ScalarField, z::Real, n0::Real = 1.0) = ASProp(angular_spectrum_kernel(u, n0, z))

n_steps(::ASProp) = 1

function apply_step!(u, p::ASProp, i, activations, ∂p, adjoint::Val, direction)
    apply_kernel!(u, p.kernel, adjoint)
end

"""
    ASBPM(u, thickness, dn, n0; obliquity = 1, trainable = false, absorber = nothing)

Beam propagation method of a ScalarField through a layer of the given thickness: angular
spectrum propagation in the medium of index n0, phase screens exp(i·k0·dn·dz·obliquity)
of the index contrast dn (Nx, Ny, nz), Strang splitting P/2, [M_k, P] × (nz - 1), M_nz,
P/2. `obliquity` = 1/cos θ weighs the screens for a tilted incidence (the usual
correction of multislice models). Trainable: gradient with respect to dn.

With `absorber = (; alpha, background)`, the scattered field E - E_b is multiplied by
exp(-alpha·dz) after each screen, in real space (see the absorber of the scattered field):
E ← m·E + (1 - m)·E_b(z_k), z_k = (k - 1/2)·dz the plane of the screen k from the
entrance. The background is a sum of terms (; E, kz), patterns in real space of the shape
of the field times exp(i·kz·z). Each pass carries its own field: the terms with
Re(kz) > 0 are the background of the forward pass (the incident wave), those with
Re(kz) < 0 that of the backward pass (its reflection by a mirror at the exit, the double
pass of rMSBP). The adjoint of the step is the multiplication by m; the background, a
source, is switched off in the linear operator of a fixed point (set_sources!).
"""
struct ASBPM{M, A, H, P, T, Z} <: AbstractUnidirectional{M}
    trainability::Val{M}
    dn::A
    kernel::H         # propagation over dz
    half_kernel::H    # over dz/2, at both ends
    plans::P
    c::T              # k0·dz·obliquity
    w::T              # 1/(Nx·Ny): normalization of the FFT pair of a screen
    dz::T
    absorber::Z       # absorber of the scattered field, or nothing
end

Functors.@functor ASBPM (dn,)

function ASBPM(u::ScalarField, thickness::Real, dn::AbstractArray{<:Real, 3}, n0::Real;
               obliquity::Real = 1, trainable::Bool = false, absorber = nothing)
    T = real(eltype(u.E))
    ns = size(u.E)[1:2]
    size(dn)[1:2] == ns || throw(ArgumentError("dn must have the grid size of the field"))
    nz = size(dn, 3)
    dz = thickness / nz
    dn_buf = copyto!(similar(u.E, T, size(dn)), T.(dn))
    M = trainable ? Trainable : Static
    ASBPM(Val(M), dn_buf, angular_spectrum_kernel(u, n0, dz),
          angular_spectrum_kernel(u, n0, dz / 2), make_fft_plans(similar(u.E), (1, 2)),
          T(2π / u.lambda * dz * obliquity), T(1 / prod(ns)), T(dz),
          unidirectional_absorber(absorber, u.E, dz, T))
end

# Absorber on the device: the damping per slice, the background terms of each pass and
# a buffer for the background on the current plane
function unidirectional_absorber(a, u::AbstractArray, dz, ::Type{T}) where {T}
    isnothing(a) && return nothing
    C = Complex{T}
    terms = map(Tuple(a.background)) do t
        E = to_field_device(u, t.E, C)
        size(E) == size(u) || throw(ArgumentError(
            "absorber: background patterns must have the shape of the field"))
        iszero(real(t.kz)) && throw(ArgumentError(
            "absorber: the sign of Re(kz) gives the pass of a background term"))
        (; fields = (E,), kz = C(t.kz))
    end
    (; mask = absorber_mask(u, a.alpha, dz, T),
     forward = filter(t -> real(t.kz) > 0, terms),
     backward = filter(t -> real(t.kz) < 0, terms), active = Ref(true),
     buffers = (similar(u),))
end

set_sources!(p::ASBPM, on::Bool) =
    isnothing(p.absorber) ? nothing : (p.absorber.active[] = on; nothing)

trainable(p::ASBPM{Trainable}) = (; dn = p.dn)

function alloc_activations(u::ScalarField, p::ASBPM{Trainable}, ::Direction)
    (; u = similar(u.E, (size(u.E)..., size(p.dn, 3))))
end

# Steps: 1 and 2nz + 1 the half propagations, 2k the screen k, the others the full ones
n_steps(p::ASBPM) = 2 * size(p.dn, 3) + 1

function apply_step!(u, p::ASBPM, i, activations, ∂p, adjoint::Val, direction)
    if iseven(i)
        apply_screen!(u, p, i ÷ 2, activations, ∂p, adjoint, direction)
    else
        apply_kernel!(u, i == 1 || i == n_steps(p) ? p.half_kernel : p.kernel, adjoint)
    end
end

# Screen k in real space, unnormalized (bfft), the 1/N of the FFT pair in w, then the
# absorber. Forward: stores the field y before the screen; adjoint: the absorber (mask m,
# real), then ∂dn = c·Im(∂y·conj(y)), ∂y the cotangent before the screen, summed over the
# dimensions after the first two
function apply_screen!(u, p::ASBPM, k, activations, ∂p, adjoint::Val{A},
                       direction) where {A}
    E = u.E
    a = p.absorber
    p.plans.bft * E
    dn = slice_at(p.dn, k)
    A || isnothing(activations) || copyto!(slice_at(activations.u, k), E)
    A && !isnothing(a) && (E .*= a.mask)
    c = A ? -p.c : p.c
    E .*= p.w .* cis.(c .* dn)
    if A && !isnothing(∂p)
        g = imag.(E .* conj.(slice_at(activations.u, k)))
        slice_at(∂p.dn, k) .= p.c .* sum_batch(g)
    end
    if !A && !isnothing(a)
        terms = isforward(direction) ? a.forward : a.backward
        Eb = first(set_background!(a.buffers, terms, (k - one(p.dz) / 2) * p.dz,
                                   one(p.dz), a.active))
        E .= a.mask .* E .+ (1 .- a.mask) .* Eb
    end
    p.plans.ft * E
    u
end

sum_batch(g::AbstractMatrix) = g
function sum_batch(g::AbstractArray)
    dims = Tuple(3:ndims(g))
    dropdims(sum(g; dims); dims)
end
