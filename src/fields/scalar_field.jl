# Scalar field of one direction (unidirectional components, see components/unidirectional.jl):
# the amplitude E in Fourier space, one wavelength; the dimensions after the first two
# are independent fields (transverse modes, incidences).
struct ScalarField{U} <: AbstractField{U, 2}
    E::U
    ds::NTuple{2, Float64}
    lambda::Float64

    # Raw constructor, E already in Fourier space
    function ScalarField{U}(E::U, ds::NTuple{2, Real}, λ::Real) where {U}
        new{U}(E, Float64.(ds), Float64(λ))
    end
end

"""
    ScalarField(u, ds, λ)

Scalar field of the amplitude u (real space, at least two dimensions), grid steps ds,
wavelength λ; stored in Fourier space.
"""
function ScalarField(u::AbstractArray{<:Complex}, ds::NTuple{2, Real}, λ::Real)
    @assert ndims(u) >= 2
    E = fft(u, (1, 2))
    ScalarField{typeof(E)}(E, ds, λ)
end

function set_field_data(u::ScalarField, E::AbstractArray)
    ScalarField{typeof(E)}(E, u.ds, u.lambda)
end

# By hand: the constructor of three arguments takes the field in real space
Functors.functor(::Type{<:ScalarField}, u) = (; E = u.E), y -> set_field_data(u, y.E)

+(u::ScalarField, v::ScalarField) = set_field_data(v, u.E + v.E)

function +(a::NamedTuple{(:E, :ds, :lambda)}, b::ScalarField)
    isnothing(a.E) ? b : set_field_data(b, a.E + b.E)
end

+(b::ScalarField, a::NamedTuple{(:E, :ds, :lambda)}) = a + b

Base.ndims(u::ScalarField, spatial::Bool = false) = spatial ? 2 : ndims(u.E)
Base.size(u::ScalarField) = size(u.E)
Base.size(u::ScalarField, k::Integer) = size(u.E, k)
Base.eltype(u::ScalarField) = eltype(u.E)
