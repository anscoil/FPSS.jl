# Invariants of the fields and of the mode bases: projections, admittances, Fresnel
# coefficients, power. Small grids, double precision.
using LinearAlgebra
using StaticArrays
using FPSS.Fields: ScalarModeBasis, VectorialModeBasis, IsotropicModeBasis, project,
                   decompose, recompose, FresnelCoefficients, basis

# λ is chosen so that no order of the 16×16 grid lies on the light cone of the media of the
# tests (kz = 0 there, and the admittance is infinite): with λ = 0.8 and ds = 0.1, the
# orders (2, 0) and (3, 0) are grazing in n = 1 and n = 1.5.
const λ = 0.77
const ds = (0.1, 0.1)
const N = 16

randfield(T = Float64) = randn(Complex{T}, N, N)

@testset "fields" begin
    @testset "scalar: split of a forward field" begin
        for n in (1.0, 1.5 + 0.01im), dir in (Forward(), Backward())
            u = ScalarWaveField(randfield(), ds, λ, n; direction = dir)
            fwd, bwd = split_field(u, n)
            same, other = isforward(dir) ? (fwd, bwd) : (bwd, fwd)
            @test same.E ≈ u.E
            @test same.dzE ≈ u.dzE
            @test norm(other.E) < 1e-10 * norm(u.E)
        end
    end

    @testset "vectorial: split of a forward field" begin
        for ϵ in (1.0, 2.25 + 0.02im), dir in (Forward(), Backward())
            u = VectorialField(randfield(), randfield(), ds, λ, ϵ; direction = dir)
            fwd, bwd = split_field(u, ϵ)
            same, other = isforward(dir) ? (fwd, bwd) : (bwd, fwd)
            for f in (:Ex, :Ey, :Hx, :Hy)
                @test getfield(same, f) ≈ getfield(u, f)
                @test norm(getfield(other, f)) < 1e-10 * norm(getfield(u, f))
            end
        end
    end

    @testset "vectorial bases: isotropic, explicit and eigen agree" begin
        # The projections on the forward modes do not depend on the choice of basis
        for (fx, fy) in ((0.0, 0.0), (0.3, -0.7), (1.1, 0.4), (2.5, 0.0)), ϵ in (2.25, 1.0 + 0.05im)
            iso = IsotropicModeBasis(fx, fy, λ, ϵ)
            expl = VectorialModeBasis(fx, fy, λ, ϵ)
            eig = VectorialModeBasis(fx, fy, λ, ZDecEpsilon(ϵ, 0, 0, ϵ, ϵ))
            Ψ = SVector{4}(randn(ComplexF64, 4))
            for dir in (Forward(), Backward())
                @test project(iso, Ψ, dir) ≈ project(expl, Ψ, dir)
                @test project(iso, Ψ, dir) ≈ project(eig, Ψ, dir)
            end
        end
    end

    @testset "decompose ∘ recompose = identity" begin
        m_s = ScalarModeBasis(complex(7.0), inv(complex(7.0)))
        m_v = IsotropicModeBasis(0.3, 0.2, λ, 2.25)
        for dir in (Forward(), Backward())
            a1 = SVector(randn(ComplexF64))
            @test decompose(m_s, recompose(m_s, a1, dir), dir) ≈ a1
            a2 = SVector{2}(randn(ComplexF64, 2))
            @test decompose(m_v, recompose(m_v, a2, dir), dir) ≈ a2
        end
    end

    @testset "Fresnel: identical media" begin
        m = VectorialModeBasis(0.3, 0.2, λ, ZDecEpsilon(2.0, 0.1, 0.1, 2.5, 2.2))
        f = FresnelCoefficients(m, m)
        @test norm(reflection(f, Forward())) < 1e-12
        @test norm(reflection(f, Backward())) < 1e-12
        @test transmission(f, Forward()) ≈ I
        @test transmission(f, Backward()) ≈ I
    end

    @testset "Fresnel: continuity of the state at an interface" begin
        # Incident from medium 1 (forward): reflected wave of the backward pass, transmitted
        # wave of the forward pass; and the converse from medium 2. The transverse state
        # (E⊥, H⊥) must be continuous across the interface.
        for (fx, fy) in ((0.0, 0.0), (0.4, -0.3), (1.6, 0.2))
            m1 = VectorialModeBasis(fx, fy, λ, ZDecEpsilon(1.0, 0, 0, 1.0, 1.0))
            m2 = VectorialModeBasis(fx, fy, λ, ZDecEpsilon(2.3, 0.1, 0.1, 2.0, 2.6))
            f = FresnelCoefficients(m1, m2)
            a = SVector{2}(randn(ComplexF64, 2))
            left = recompose(m1, a, Forward()) + recompose(m1, reflection(f, Backward()) * a, Backward())
            right = recompose(m2, transmission(f, Forward()) * a, Forward())
            @test left ≈ right
            right = recompose(m2, a, Backward()) + recompose(m2, reflection(f, Forward()) * a, Forward())
            left = recompose(m1, transmission(f, Backward()) * a, Backward())
            @test left ≈ right
        end
    end

    @testset "power of a normalized field" begin
        u = VectorialField(randfield(), randfield(), ds, λ, 2.25)
        normalize_power!(u, 2.25)
        P_fwd, P_bwd = power(u, 2.25)
        @test all(P_fwd .≈ 1)
        @test all(abs.(P_bwd) .< 1e-10)
        v = ScalarWaveField(randfield(), ds, λ, 1.5)
        normalize_power!(v, 1.5)
        P_fwd, P_bwd = power(v, 1.5)
        @test all(P_fwd .≈ 1)
    end

    @testset "FFT plans" begin
        a = randfield()
        b = copy(a)
        p = make_fft_plans(similar(a), (1, 2))
        p.bft * (p.ft * b)
        @test b ≈ N^2 * a
        # A plan applies to another buffer of the same shape
        c = copy(a)
        fft_plan(similar(a), (1, 2)) * c
        @test c ≈ FPSS.Fields.fft(a, (1, 2))
    end
end
