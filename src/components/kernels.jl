# Pixel loops of the components. A component applies a pixel function f to the fields
# (Nx, Ny, batch...) at every pixel of the Fourier grid, with coefficients (Nx, Ny) shared
# by the batch: launch_combine! with inputs read alongside the fields, launch_modal! with
# a state read and written alongside them. On the GPU, a KernelAbstractions kernel; on the
# CPU, plain loops (see combine_host!).

@kernel function combine_kernel!(f, fields, inputs, coefs, direction)
    I = @index(Global, Cartesian)
    c = map(a -> a[I], coefs)
    for J in CartesianIndices(axes(first(fields))[3:end])
        ψ = map(a -> a[I, J], fields)
        ψ_in = map(a -> a[I, J], inputs)
        out = f(c..., direction, ψ, ψ_in)
        map((a, v) -> a[I, J] = v, fields, out)
    end
end

# The CPU loops index every array linearly. They take host fields whose linear indexing
# is a plain offset: arrays, and their contiguous views and reshapes (slices of a state
# held in a ComponentArray, components of a pair buffer). Decided on the types alone, so
# the branch below is resolved at compile time; other fields go to the generic kernel,
# which on CPU spawns tasks for every launch.
@inline linear_host(a::AbstractArray) =
    get_backend(a) isa KernelAbstractions.CPU && IndexStyle(a) isa IndexLinear
@inline linear_host(::Tuple{}) = true
@inline linear_host(t::Tuple) = linear_host(first(t)) && linear_host(Base.tail(t))

function launch_combine!(f, fields::Tuple, inputs::Tuple, coefs::Tuple,
                         direction::Direction)
    if linear_host(fields)
        combine_host!(f, fields, inputs, coefs, direction)
    else
        combine_kernel!(get_backend(first(fields)))(
            f, fields, inputs, coefs, direction; ndrange = size(first(fields))[1:2])
    end
end

# Fields of shape (Nx, Ny, batch...): the outer loop runs over the 2D slices of the
# batch, the inner loop over their pixels with one linear index, so @simd applies.
# Coefficients are (Nx, Ny); fields and inputs share the shape of the first field.
function combine_host!(f, fields::Tuple, inputs::Tuple, coefs::Tuple,
                       direction::Direction)
    A = first(fields)
    n = size(A, 1) * size(A, 2)                  # pixels of one slice
    for o in 0:n:(length(A) - n)                 # offset of each batch slice
        @inbounds @simd for i in 1:n
            c = map(a -> @inbounds(a[i]), coefs)
            out = @inline f(c..., direction, map(a -> @inbounds(a[o + i]), fields),
                            map(a -> @inbounds(a[o + i]), inputs))
            map((a, v) -> @inbounds(a[o + i] = v), fields, out)
        end
    end
end

@kernel function modal_kernel!(f, fields, stored, coefs, direction)
    I = @index(Global, Cartesian)
    c = map(a -> a[I], coefs)
    for J in CartesianIndices(axes(first(fields))[3:end])
        ψ = map(a -> a[I, J], fields)
        a_st = map(a -> a[I, J], stored)
        ψ_out, a_out = f(c..., direction, ψ, a_st)
        map((a, v) -> a[I, J] = v, fields, ψ_out)
        map((a, v) -> a[I, J] = v, stored, a_out)
    end
end

function launch_modal!(f, fields::Tuple, stored::Tuple, coefs::Tuple, direction::Direction)
    if linear_host((fields..., stored...))       # see launch_combine!
        modal_host!(f, fields, stored, coefs, direction)
    else
        modal_kernel!(get_backend(first(fields)))(
            f, fields, stored, coefs, direction; ndrange = size(first(fields))[1:2])
    end
end

# Fields of shape (Nx, Ny, batch...): the outer loop runs over the 2D slices of the
# batch, the inner loop over their pixels with one linear index, so @simd applies.
# Coefficients are (Nx, Ny); fields and stored states share the shape of the first field.
function modal_host!(f, fields::Tuple, stored::Tuple, coefs::Tuple, direction::Direction)
    A = first(fields)
    n = size(A, 1) * size(A, 2)                  # pixels of one slice
    for o in 0:n:(length(A) - n)                 # offset of each batch slice
        @inbounds @simd for i in 1:n
            c = map(a -> @inbounds(a[i]), coefs)
            ψ_out, a_out = @inline f(c..., direction, map(a -> @inbounds(a[o + i]), fields),
                                     map(a -> @inbounds(a[o + i]), stored))
            map((a, v) -> @inbounds(a[o + i] = v), fields, ψ_out)
            map((a, v) -> @inbounds(a[o + i] = v), stored, a_out)
        end
    end
end
