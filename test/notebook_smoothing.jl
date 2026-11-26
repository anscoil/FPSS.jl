# Permittivity maps of the notebooks of the paper (pillars_fluxoptics.jl,
# mie/tomo_fluxoptics.jl, fano/fano_fluxoptics.jl), copied as they were when the results
# were computed, as references for the smoothing of FPSS. Edits: Statistics.mean replaced
# by a count, the parameters of the grating passed as an argument S.

# Fraction of a dx × dy pixel on the side n·p < s of a straight wall, with p measured
# from the pixel center and n a unit vector. n·p is the sum of two independent uniform
# variables, of widths |nx|·dx and |ny|·dy: the fraction is their distribution function,
# continuous and with a continuous derivative in s and n.
function planar_fill(s, nx, ny, dx, dy)
    α, β = minmax(abs(nx) * dx, abs(ny) * dy)
    t = s + (α + β) / 2
    if t <= 0
        0.0
    elseif t >= α + β
        1.0
    elseif t < α
        t^2 / (2α * β)
    elseif t <= β
        (t - α / 2) / β
    else
        1 - (α + β - t)^2 / (2α * β)
    end
end

function pillars_eps(θ, δ, geo, num; isotropic::Bool = num.isotropic)
    Lx, Ly = geo.cell
    dx, dy = Lx / num.Nx, Ly / num.Ny
    # Remaining pillars and their periodic images: (x0, y0, semi-axes, sin, cos, reach).
    # Beyond the reach (along x or y), r - 1 > (dx + dy)/(2·min(ra, rb)), hence
    # d ≥ (r - 1)·min(ra, rb) > (dx + dy)/2: the post is skipped, which leaves the fill
    # fraction unchanged (zero) and saves most of the work in large cells.
    posts = NTuple{7, Float64}[]
    for row in eachrow(geo.pillars)
        x0, y0, Dx, Dy, θ0 = row
        ra, rb = (Dx - δ) / 2, (Dy - δ) / 2
        (ra > 0 && rb > 0) || continue
        sn, cs = sincos(θ0 + θ)
        reach = max(ra, rb) * (1 + (dx + dy) / (2 * min(ra, rb)))
        for m in -1:1, n in -1:1
            push!(posts, (x0 + m * Lx, y0 + n * Ly, ra, rb, sn, cs, reach))
        end
    end
    # Signed distance to the closest wall (negative inside), its outward normal and its
    # curvature. With g = (u/ra)² + (v/rb)² and r = √g, the distance is
    # d ≈ (r - 1)/|∇r| = (r - 1)·r/|∇g/2|, exact for a circle. The level set of g through
    # the point has curvature (gu²/rb² + gv²/ra²)/|∇g/2|³; level sets are the wall scaled
    # by r, so the wall curvature at the foot point is r times that.
    function wall(x, y)
        d_min, nx, ny, κ_min = Inf, 0.0, 0.0, 0.0
        for (x0, y0, ra, rb, sn, cs, reach) in posts
            ξ, η = x - x0, y - y0
            (abs(ξ) > reach || abs(η) > reach) && continue
            u, v = cs * ξ + sn * η, -sn * ξ + cs * η    # pillar frame
            gu, gv = u / ra^2, v / rb^2                  # ∇g / 2 in the pillar frame
            ∇ = hypot(gu, gv)
            iszero(∇) && return (-Inf, 0.0, 0.0, 0.0)    # center of a pillar
            r = sqrt((u / ra)^2 + (v / rb)^2)
            d = (r - 1) * r / ∇
            if d < d_min
                d_min, κ_min = d, r * (gu^2 / rb^2 + gv^2 / ra^2) / ∇^3
                nx, ny = (cs * gu - sn * gv) / ∇, (sn * gu + cs * gv) / ∇
            end
        end
        d_min, nx, ny, κ_min
    end
    # The tangent line overestimates a convex pillar: in each pixel, the half-plane holds
    # a sliver outside the curved wall. Over the perimeter, that is about π·dx²/12 per
    # pillar whatever its shape (∫κ ds = 2π), i.e. +0.4% to +1.2% of the area for the
    # cone sections at dx ≈ 22 nm. To second order, the curved wall is the tangent line
    # moved inward by the mean sagitta κ⟨t²⟩/2 over the pixel, t being the coordinate
    # along the wall: ⟨t²⟩ = (dx²·ny² + dy²·nx²)/12.
    curvature = get(num, :curvature, false)
    s = get(num, :s, nothing)
    # Sub-sample offsets in pixels, for the sub-pixel averaging (s × s samples)
    sub = isnothing(s) ? Float64[] : ((1:s) .- 0.5) ./ s .- 0.5
    inside(x, y) = first(wall(x, y)) <= 0    # d ≤ 0 ⟺ r ≤ 1, any pillar
    function fraction_normal(x, y)
        d, nx, ny, κ = wall(x, y)
        f = if isnothing(s)
            sagitta = curvature ? κ * (dx^2 * ny^2 + dy^2 * nx^2) / 24 : 0.0
            planar_fill(-d - sagitta, nx, ny, dx, dy)
        else
            count(inside(x + i * dx, y + j * dy) for i in sub, j in sub) / s^2
        end
        f, nx, ny
    end

    xs = ((1:num.Nx) .- 0.5) .* dx
    ys = ((1:num.Ny) .- 0.5) .* dy
    ε_post, ε_air = geo.n_post^2, geo.n_air^2
    if isotropic
        return [ε_air + first(fraction_normal(x, y)) * (ε_post - ε_air)
                for x in xs, y in ys]
    end
    function tensor(x, y)
        f, nx, ny = fraction_normal(x, y)
        εt = ε_air + f * (ε_post - ε_air)          # along the wall: ⟨ε⟩
        εn = 1 / (f / ε_post + (1 - f) / ε_air)    # across the wall: ⟨1/ε⟩⁻¹
        Δ = εn - εt                                # zero away from the walls
        ZDecEpsilon(εt + Δ * nx^2, Δ * nx * ny, Δ * nx * ny, εt + Δ * ny^2, εt)
    end
    [tensor(x, y) for x in xs, y in ys]
end

window_axis(W, N) = ((0:(N - 1)) .- N ÷ 2) .* (W / N)

function voxel_eps(ph, W, N, nz; supersample::Integer = 3, smoothing::Symbol = :iso)
    smoothing in (:iso, :aniso) || error("smoothing = :iso or :aniso")
    aniso = smoothing == :aniso
    dx = W / N
    dz = (ph.z_out - ph.z_in) / nz
    x = collect(window_axis(W, N))
    z = ph.z_in .+ ((1:nz) .- 0.5) .* dz
    ε = fill(ph.n_medium^2, N, N, nz)
    hinv = aniso ? fill(1 / ph.n_medium^2, N, N, nz) : zeros(0, 0, 0)   # ⟨1/ε⟩
    nrm = aniso ? zeros(3, N, N, nz) : zeros(0, 0, 0, 0)               # surface normal
    s = supersample
    off = ((1:s) .- (s + 1) / 2) ./ s            # subsample offsets, in voxel units
    half_diag = sqrt(2dx^2 + dz^2) / 2
    for sp in sort(ph.spheres; by = t -> -t.r)
        (cx, cy, cz), r, εs = sp.c, sp.r, sp.n^2
        ix(c) = clamp(floor(Int, (c - r) / dx + N / 2), 1, N):clamp(ceil(Int, (c + r) / dx + N / 2 + 2), 1, N)
        kr = clamp(floor(Int, (cz - r - ph.z_in) / dz), 1, nz):clamp(ceil(Int, (cz + r - ph.z_in) / dz + 1), 1, nz)
        ir, jr = ix(cx), ix(cy)
        Threads.@threads for k in collect(kr)
            for j in jr, i in ir
                d = sqrt((x[i] - cx)^2 + (x[j] - cy)^2 + (z[k] - cz)^2)
                d > r + half_diag && continue
                f = if d < r - half_diag
                    1.0
                else
                    cnt = 0
                    for a in off, b in off, c in off
                        cnt += (x[i] + a * dx - cx)^2 + (x[j] + b * dx - cy)^2 +
                               (z[k] + c * dz - cz)^2 < r^2
                    end
                    cnt / s^3
                end
                iszero(f) && continue
                ε[i, j, k] = (1 - f) * ε[i, j, k] + f * εs
                if aniso
                    hinv[i, j, k] = (1 - f) * hinv[i, j, k] + f / εs
                    if f < 1
                        nrm[1, i, j, k] = (x[i] - cx) / d
                        nrm[2, i, j, k] = (x[j] - cy) / d
                        nrm[3, i, j, k] = (z[k] - cz) / d
                    else
                        nrm[:, i, j, k] .= 0
                    end
                end
            end
        end
    end
    aniso || return ε
    tens = Array{ZDecEpsilon{Float64}}(undef, N, N, nz)
    for I in CartesianIndices(ε)
        εt = ε[I]
        n1, n2, n3 = nrm[1, I], nrm[2, I], nrm[3, I]
        Δ = iszero(n1) && iszero(n2) && iszero(n3) ? 0.0 : 1 / hinv[I] - εt
        tens[I] = ZDecEpsilon(εt + Δ * n1^2, Δ * n1 * n2, Δ * n1 * n2, εt + Δ * n2^2,
                              εt + Δ * n3^2)
    end
    (; iso = ε, aniso = tens)
end

function groove_fraction(Nx, shift, S)
    g = (1 - S["fill"]) * Nx                  # groove width in pixels
    f = zeros(Nx)
    for j in 1:Nx, p in -1:1                  # pixel j covers [j - 1, j], periodic
        lo, hi = max(j - 1, shift + p * Nx), min(j, shift + g + p * Nx)
        f[j] += max(0.0, hi - lo)
    end
    f
end

function pixel_eps(Nx, shift, smoothing, S)
    e1, e2 = S["n1"]^2, S["n2"]^2
    g = (1 - S["fill"]) * Nx
    if smoothing == :none
        inside = [mod(j - 0.5 - shift, Nx) < g for j in 1:Nx]
        e = [i ? e1 : e2 for i in inside]
        return (; xx = e, yy = e)
    end
    f = groove_fraction(Nx, shift, S)
    arith = @. f * e1 + (1 - f) * e2
    harm = @. 1 / (f / e1 + (1 - f) / e2)
    (; xx = smoothing == :aniso ? harm : arith, yy = arith)
end
