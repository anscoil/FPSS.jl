# Subpixel smoothing: the exact fraction of a straight wall, the area of a disk with and
# without the sagitta correction, the tensor of a wall, nested media, and the maps of the
# notebooks of the paper rebuilt from the shapes of examples/shapes.jl.
module SmoothingTests

using Test
using LinearAlgebra
using Random
using FPSS

include(joinpath(@__DIR__, "..", "examples", "shapes.jl"))

module Notebook
using FPSS: ZDecEpsilon
include(joinpath(@__DIR__, "notebook_smoothing.jl"))
end

tensor_matrix(e) = [e.xx e.xy 0; e.yx e.yy 0; 0 0 e.zz]

function maps_agree(a, b)
    a isa AbstractArray{<:Number} && return isapprox(a, b; rtol = 1e-12)
    isapprox(tensor_matrix.(a), tensor_matrix.(b); rtol = 1e-12)
end

@testset "smoothing" begin
    rng = Xoshiro(9)

    @testset "fraction of a straight wall" begin
        ds = (0.3, 0.2)
        m = 400
        offsets = ((1:m) .- 0.5) ./ m .- 0.5
        for _ in 1:6
            θ = 2π * rand(rng)
            n = (cos(θ), sin(θ))
            s = 0.25 * randn(rng)
            f = planar_fill(s, n, ds)
            sampled = count(n[1] * a * ds[1] + n[2] * b * ds[2] < s
                            for a in offsets, b in offsets) / m^2
            @test abs(f - sampled) < 3 / m
            @test f + planar_fill(-s, n, ds) ≈ 1
        end
        @test planar_fill(1.0, (1.0, 0.0), ds) == 1
        @test planar_fill(-1.0, (0.0, 1.0), ds) == 0
        @test planar_fill(0.05, (1.0, 0.0), ds) ≈ 0.5 + 0.05 / ds[1]
    end

    @testset "area of a disk" begin
        # The tangent line adds about π·dx²/12 to a convex shape (∫κ ds = 2π); the sagitta
        # correction removes most of it
        dx, N, r = 0.02, 80, 0.5
        axes = (((1:N) .- 0.5) .* dx, ((1:N) .- 0.5) .* dx)
        disk = sphere((0.8 + 0.0031, 0.8 - 0.0047), r)
        excess(method) = sum(paint!(SmoothingMap(0.0, (N, N)), disk, 1.0, axes;
                                    method).mean) * dx^2 - π * r^2
        e0 = π * dx^2 / 12
        @test abs(excess(PlanarFill()) / e0 - 1) < 0.15
        @test abs(excess(PlanarFill(curvature = true))) < 0.3 * e0
    end

    @testset "tensor of a wall" begin
        ε_in, ε_out, f = 4.0, 1.0, 0.3
        e = smoothed_tensor(f, ε_in, ε_out, (1.0, 0.0))
        εt, εn = (1 - f) * ε_out + f * ε_in, 1 / ((1 - f) / ε_out + f / ε_in)
        @test e.xx ≈ εn && e.yy ≈ εt && e.zz ≈ εt && iszero(e.xy)
        θ = 0.7
        n = (cos(θ), sin(θ))
        M = tensor_matrix(smoothed_tensor(f, ε_in, ε_out, n))
        @test M * [n..., 0] ≈ εn .* [n..., 0]
        @test M * [-n[2], n[1], 0] ≈ εt .* [-n[2], n[1], 0]
        e = smoothed_tensor(1.0, ε_in, ε_out, n)
        @test tensor_matrix(e) ≈ ε_in * Matrix(I, 3, 3)
    end

    @testset "nested media" begin
        dx, N = 0.05, 40
        axes = (((1:N) .- 0.5) .* dx, ((1:N) .- 0.5) .* dx)
        sm = SmoothingMap(1.0, (N, N))
        method = PlanarFill()
        paint!(sm, sphere((1.0, 1.0), 0.8), 2.0, axes; method)
        inner = sphere((1.02, 0.97), 0.3)
        paint!(sm, inner, 3.0, axes; method)
        ε = smoothed_permittivity(sm; anisotropic = false)
        for I in CartesianIndices(ε)
            p = getindex.(axes, Tuple(I))
            f, _ = FPSS.fill_fraction(method, inner, p, (dx, dx))
            first(sphere((1.0, 1.0), 0.8)(p)) < -dx || continue   # inside the outer one
            @test ε[I] ≈ (1 - f) * 2.0 + f * 3.0
        end
    end

    @testset "maps of the notebooks" begin
        @testset "pillars" begin
            posts = [0.15 0.20 0.20 0.12 0.3
                     0.42 0.31 0.15 0.15 0.0
                     0.55 0.05 0.18 0.10 -0.8]
            geo = (; cell = (0.6, 0.5), pillars = posts, n_post = 2.0, n_air = 1.0)
            Nx, Ny = 48, 40
            ds = (geo.cell[1] / Nx, geo.cell[2] / Ny)
            axes = (((1:Nx) .- 0.5) .* ds[1], ((1:Ny) .- 0.5) .* ds[2])
            θ, δ = 0.1, 0.02
            shape = elliptic_posts(posts, geo.cell, ds; shrink = δ, rotation = θ)
            settings = [(PlanarFill(), (; s = nothing, curvature = false)),
                        (PlanarFill(curvature = true), (; s = nothing, curvature = true)),
                        (Supersample(3), (; s = 3, curvature = false))]
            for (method, opts) in settings, isotropic in (true, false)
                num = (; Nx, Ny, isotropic, opts...)
                ref = Notebook.pillars_eps(θ, δ, geo, num)
                sm = paint!(SmoothingMap(geo.n_air^2, (Nx, Ny)), shape, geo.n_post^2, axes;
                            method)
                @test maps_agree(smoothed_permittivity(sm; anisotropic = !isotropic), ref)
            end
        end

        @testset "spheres" begin
            # Generic centers and radii: with round values, sub-samples fall exactly on
            # the spheres, where the notebook (squared distance < r²) and FPSS (distance
            # ≤ r) round differently
            spheres = [(; c = (0.1037, -0.2113, 1.4871), r = 1.0983, n = 1.38),
                       (; c = (0.3129, -0.0871, 1.3917), r = 0.4471, n = 1.42),
                       (; c = (-0.6113, 0.5089, 1.9031), r = 0.3017, n = 1.36)]
            ph = (; spheres, n_medium = 1.33, z_in = 0.0, z_out = 3.0)
            W, N, nz = 3.2, 32, 30
            ref = Notebook.voxel_eps(ph, W, N, nz; smoothing = :aniso)
            dx, dz = W / N, (ph.z_out - ph.z_in) / nz
            axes = (((0:(N - 1)) .- N ÷ 2) .* dx, ((0:(N - 1)) .- N ÷ 2) .* dx,
                    ph.z_in .+ ((1:nz) .- 0.5) .* dz)
            sm = SmoothingMap(ph.n_medium^2, (N, N, nz))
            for sp in sort(spheres; by = t -> -t.r)
                paint!(sm, sphere(sp.c, sp.r), sp.n^2, axes;
                       method = Supersample(3; exact_distance = true))
            end
            @test maps_agree(smoothed_permittivity(sm; anisotropic = false), ref.iso)
            @test maps_agree(smoothed_permittivity(sm), ref.aniso)
        end

        @testset "grating" begin
            S = Dict("fill" => 0.62, "n1" => 1.0, "n2" => 1.9)
            Nx, period = 50, 0.7
            dx = period / Nx
            axes = (((1:Nx) .- 0.5) .* dx, 0.0:1.0:0.0)
            for shift in (0.0, 0.37)
                g = (1 - S["fill"]) * Nx
                shape = grooves(shift * dx, g * dx, period)
                sm = paint!(SmoothingMap(S["n2"]^2, (Nx, 1)), shape, S["n1"]^2, axes;
                            method = PlanarFill())
                ε = vec(smoothed_permittivity(sm))
                for smoothing in (:iso, :aniso)
                    ref = Notebook.pixel_eps(Nx, shift, smoothing, S)
                    @test isapprox(getfield.(ε, :yy), ref.yy; rtol = 1e-12)
                    xx = smoothing === :aniso ? getfield.(ε, :xx) : getfield.(ε, :yy)
                    @test isapprox(xx, ref.xx; rtol = 1e-12)
                end
            end
        end
    end
end

end
