# Subpixel smoothing of the permittivity between isotropic media (Farjadpour et al., Opt.
# Lett. 31, 2006; Kottke et al., Phys. Rev. E 77, 2008, extend it to anisotropic media).
# In a pixel crossed by a wall between two media, the field is continuous along the wall
# and the displacement across it: the pixel takes the mean ⟨ε⟩ along the wall and the
# harmonic mean ⟨1/ε⟩⁻¹ across it,
#     ε = εt·I + (εn - εt)·n nᵀ,   εt = ⟨ε⟩,   εn = ⟨1/ε⟩⁻¹,
# with n the normal of the wall and the means weighted by the filling fraction f. Away
# from the walls (f = 0 or 1), ε is the permittivity of the medium. The xz and yz terms
# are dropped (ZDecEpsilon, the tensors that VectorialBPM takes): exact for walls normal
# to z or parallel to it.
#
# A shape is a function of a point p (a tuple of coordinates) returning (d, n, κ): the
# signed distance to its wall (negative inside), the outward unit normal of the wall
# nearest to p, and the curvature of that wall (used by PlanarFill(curvature = true)
# only). Shapes made of several objects of the same medium take the nearest wall. The
# filling fraction of a pixel comes from one of two methods:
# - PlanarFill (2D): the wall is replaced by its tangent line, whose fraction of the pixel
#   is exact (planar_fill), continuous and with a continuous derivative in d and n, so
#   that ε follows the geometry smoothly; with curvature = true, the line is moved inward
#   by the mean sagitta of the wall over the pixel (convex walls; second order);
# - Supersample(s): the fraction of the s × s (× s) sub-samples inside the shape.
#
# The media are painted one after the other into a SmoothingMap (paint!), each replacing
# the current one on its fraction of every pixel; smoothed_permittivity then gives ⟨ε⟩
# or the tensors. Host arrays; the maps go to the device with the components.

"""
    planar_fill(s, n, ds)

Fraction of a pixel of steps `ds = (dx, dy)` on the side n·p < s of a straight wall, p
measured from the center of the pixel, n = (nx, ny) a unit vector. n·p is the sum of two
independent uniform variables, of widths |nx|·dx and |ny|·dy: the fraction is their
distribution function.
"""
function planar_fill(s, n, ds)
    α, β = minmax(abs(n[1]) * ds[1], abs(n[2]) * ds[2])
    t = s + (α + β) / 2
    if t <= 0
        zero(t)
    elseif t >= α + β
        one(t)
    elseif t < α
        t^2 / (2α * β)
    elseif t <= β
        (t - α / 2) / β
    else
        1 - (α + β - t)^2 / (2α * β)
    end
end

"""
    PlanarFill(; curvature = false)

Filling fraction of a pixel (2D) from the tangent line of the nearest wall (planar_fill);
with `curvature = true`, the line moved inward by the mean sagitta κ⟨t²⟩/2 of the wall
over the pixel, ⟨t²⟩ = (dx²·ny² + dy²·nx²)/12.
"""
struct PlanarFill
    curvature::Bool
end

PlanarFill(; curvature::Bool = false) = PlanarFill(curvature)

"""
    Supersample(s; exact_distance = false)

Filling fraction of a pixel or voxel from s points per dimension. With
`exact_distance = true`, a pixel whose center is farther from the wall than its half
diagonal is full or empty without sampling: the shape must then never overestimate the
distance to its wall.
"""
struct Supersample
    s::Int
    exact_distance::Bool
end

Supersample(s::Integer; exact_distance::Bool = false) = Supersample(s, exact_distance)

"""
    fill_fraction(method, shape, p, ds)

Filling fraction of the pixel of center p and steps ds by the shape, and the normal of
its nearest wall.
"""
function fill_fraction(m::PlanarFill, shape, p::NTuple{2}, ds::NTuple{2})
    d, n, κ = shape(p)
    sagitta = m.curvature ? κ * (ds[1]^2 * n[2]^2 + ds[2]^2 * n[1]^2) / 24 : zero(d)
    planar_fill(-d - sagitta, n, ds), n
end

function fill_fraction(m::Supersample, shape, p::NTuple{N}, ds::NTuple{N}) where {N}
    d, n, _ = shape(p)
    if m.exact_distance
        half_diagonal = sqrt(sum(abs2, ds)) / 2
        abs(d) > half_diagonal && return (d < 0 ? 1.0 : 0.0), n
    end
    offsets = ((1:(m.s)) .- 0.5) ./ m.s .- 0.5
    count = 0
    for o in Iterators.product(ntuple(_ -> offsets, Val(N))...)
        count += first(shape(p .+ o .* ds)) <= 0
    end
    count / m.s^N, n
end

"""
    SmoothingMap(ε, dims)

Permittivity of a pixel grid of size dims being painted, filled with the medium ε:
⟨ε⟩, ⟨1/ε⟩ and the normal of the last wall that crossed each pixel.
"""
struct SmoothingMap{T, N}
    mean::Array{T, N}
    inv_mean::Array{T, N}
    normal::Array{SVector{3, Float64}, N}
end

function SmoothingMap(ε::Number, dims::Dims{N}) where {N}
    SmoothingMap(fill(ε, dims), fill(inv(ε), dims), fill(zero(SVector{3, Float64}), dims))
end

normal3(n::NTuple{2}) = SVector(Float64(n[1]), Float64(n[2]), 0.0)
normal3(n::NTuple{3}) = SVector{3, Float64}(n)

"""
    paint!(sm, shape, ε, axes; method, region = all pixels)

Paint the medium ε of the shape into the SmoothingMap sm, whose pixel centers are on the uniform
`axes` (one range per dimension): on the fraction f of each pixel inside the shape, ε
replaces the current medium (⟨ε⟩ and ⟨1/ε⟩ mixed with weight f), and a pixel crossed
by the wall (0 < f < 1) takes its normal. `region` restricts the pixels (a
CartesianIndices). Pixels are processed in parallel: the shape must be thread safe.
"""
function paint!(sm::SmoothingMap{T, N}, shape, ε::Number, axes::NTuple{N, AbstractRange};
                method, region = CartesianIndices(sm.mean)) where {T, N}
    ds = step.(axes)
    Threads.@threads for I in vec(collect(region))
        p = getindex.(axes, Tuple(I))
        f, n = fill_fraction(method, shape, p, ds)
        iszero(f) && continue
        sm.mean[I] = (1 - f) * sm.mean[I] + f * ε
        sm.inv_mean[I] = (1 - f) * sm.inv_mean[I] + f / ε
        sm.normal[I] = f < 1 ? normal3(n) : zero(SVector{3, Float64})
    end
    sm
end

"""
    smoothed_tensor(εt, inv_εn, n)
    smoothed_tensor(f, ε_in, ε_out, n)

Smoothed tensor εt·I + (εn - εt)·n nᵀ of a pixel, without its xz and yz terms, from the
mean εt, the harmonic mean 1/inv_εn and the normal n (zero: isotropic); or from the
filling fraction f of the medium ε_in in the medium ε_out.
"""
function smoothed_tensor(εt, inv_εn, n)
    Δ = iszero(n) ? zero(εt) : inv(inv_εn) - εt
    ZDecEpsilon(εt + Δ * n[1]^2, Δ * n[1] * n[2], Δ * n[1] * n[2], εt + Δ * n[2]^2,
                εt + Δ * n[3]^2)
end

function smoothed_tensor(f, ε_in, ε_out, n)
    smoothed_tensor((1 - f) * ε_out + f * ε_in, (1 - f) / ε_out + f / ε_in, normal3(n))
end

"""
    smoothed_permittivity(sm; anisotropic = true)

The painted permittivity: the tensors of the pixels (ZDecEpsilon), or ⟨ε⟩ with
`anisotropic = false` (isotropic smoothing, and the scalar models).
"""
function smoothed_permittivity(sm::SmoothingMap; anisotropic::Bool = true)
    anisotropic || return copy(sm.mean)
    smoothed_tensor.(sm.mean, sm.inv_mean, sm.normal)
end
