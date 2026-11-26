# ---------------------------------------------------------------------------------------
# Absorber of the scattered field
#
# absorber = (; alpha, background): at every slice, in both passes, the field scattered
# by the object, E - E_b (and H - H_b), is multiplied in real space by exp(-alpha·dz),
# alpha(x, y) ≥ 0 an attenuation rate (1/length), E_b the background field, the solution
# without object, given analytically: a sum of terms (pattern on the grid)·exp(i·kz·z),
# z from the entrance of the layer (incident plane wave, its reflection by a mirror at the
# exit, ...). The scattered field leaving the object laterally is damped before it wraps
# around the periodic window, so that the layer computes the isolated object; the orders
# near the cutoff, which make a periodic window resonate, travel laterally and are damped
# first. The damping is a contraction (|exp(-alpha·dz)| ≤ 1), the same in both passes:
# each wave is damped once per slice it crosses, whatever its direction and angle. (As a
# loss in the kicks, i·alpha in ε, it would weigh each order by 1/kz, overshoot for the
# orders near the cutoff, and the backward pass, inverse of the forward one, would
# amplify.) Its term exp(-alpha·dz)·E_b - E_b is a source: the fixed point stays affine.
# alpha: real array (Nx, Ny); terms: vectorial (; Ex, Ey, Hx, Hy, kz), the transverse
# fields of the background in real space, arrays of the shape of the field (batch
# included); scalar (; E, kz).
# ---------------------------------------------------------------------------------------

function to_field_device(u::AbstractArray, x::AbstractArray, ::Type{S}) where {S}
    copyto!(similar(u, S, size(x)), S.(x))
end

function absorber_mask(u::AbstractArray, alpha, dz, ::Type{T}) where {T}
    size(alpha) == size(u)[1:2] ||
        throw(ArgumentError("absorber: alpha must have the size (Nx, Ny) of the grid"))
    all(>=(0), alpha) || throw(ArgumentError("absorber: alpha must be ≥ 0"))
    to_field_device(u, exp.(-alpha .* dz), T)
end

# Background on the plane z into the buffers, scaled by `scale` (the factor of the fields
# in real space inside the stage); zero when the sources are off (active[] = false: the
# round trips of the linear operator of the fixed point, see set_sources!)
function set_background!(buffers::Tuple, terms, z, scale, active::Ref{Bool})
    foreach(b -> fill!(b, zero(eltype(b))), buffers)
    active[] || return buffers
    for t in terms
        c = scale * exp(im * t.kz * z)
        foreach((b, f) -> (b .+= c .* f), buffers, t.fields)
    end
    buffers
end
