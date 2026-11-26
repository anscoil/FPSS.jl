# Shapes of the paper, for the subpixel smoothing of FPSS (paint!): each is a function of a
# point p returning (d, n, κ), the signed distance to its wall (negative inside), the
# outward normal of the nearest wall and its curvature (see src/geometry/smoothing.jl).

"""
    sphere(c, r)

Sphere of center c and radius r (3D), or disk (2D). Exact distance (Supersample with
exact_distance = true).
"""
function sphere(c, r)
    function shape(p)
        v = p .- c
        ρ = sqrt(sum(abs2, v))
        n = iszero(ρ) ? zero.(v) : v ./ ρ
        (ρ - r, n, 1 / r)
    end
end

"""
    elliptic_posts(posts, cell, ds; shrink = 0, rotation = 0)

Elliptic posts in a periodic rectangular cell (2D section): rows (x0, y0, Dx, Dy, θ0) of
`posts`, center, diameters and orientation (counterclockwise, Dx along the rotated x
axis). Both diameters shrink by `shrink` and every post turns by `rotation` about its
center; a post whose diameters are no longer positive vanishes. The images of the posts
in the 8 neighboring cells are included. With g = (u/ra)² + (v/rb)² and r = √g in the
frame of a post, the distance is approximated by (r - 1)/|∇r| = (r - 1)·r/|∇g/2|, exact
for a circle, and the curvature of the wall at the foot point is r times that of the
level set of g through p, (gu²/rb² + gv²/ra²)/|∇g/2|³. Beyond a reach, where this
distance exceeds the half sum of the steps ds, a post is skipped.
"""
function elliptic_posts(posts::AbstractMatrix, cell, ds; shrink = 0.0, rotation = 0.0)
    Lx, Ly = cell
    dx, dy = ds
    list = NTuple{7, Float64}[]
    for row in eachrow(posts)
        x0, y0, Dx, Dy, θ0 = row
        ra, rb = (Dx - shrink) / 2, (Dy - shrink) / 2
        (ra > 0 && rb > 0) || continue
        sn, cs = sincos(θ0 + rotation)
        reach = max(ra, rb) * (1 + (dx + dy) / (2 * min(ra, rb)))
        for m in -1:1, n in -1:1
            push!(list, (x0 + m * Lx, y0 + n * Ly, ra, rb, sn, cs, reach))
        end
    end
    function shape(p)
        x, y = p
        d_min, nx, ny, κ_min = Inf, 0.0, 0.0, 0.0
        for (x0, y0, ra, rb, sn, cs, reach) in list
            ξ, η = x - x0, y - y0
            (abs(ξ) > reach || abs(η) > reach) && continue
            u, v = cs * ξ + sn * η, -sn * ξ + cs * η
            gu, gv = u / ra^2, v / rb^2
            ∇ = hypot(gu, gv)
            iszero(∇) && return (-Inf, (0.0, 0.0), 0.0)    # center of a post
            r = sqrt((u / ra)^2 + (v / rb)^2)
            d = (r - 1) * r / ∇
            if d < d_min
                d_min, κ_min = d, r * (gu^2 / rb^2 + gv^2 / ra^2) / ∇^3
                nx, ny = (cs * gu - sn * gv) / ∇, (sn * gu + cs * gv) / ∇
            end
        end
        (d_min, (nx, ny), κ_min)
    end
end

"""
    grooves(start, width, period)

Grooves of a one-dimensional grating, along y: the intervals [start, start + width] + k
period of x (2D points). Exact distance.
"""
function grooves(start, width, period)
    function shape(p)
        x = p[1]
        d, nx = Inf, 0.0
        for k in -1:1
            lo = start + k * period
            hi = lo + width
            dk, nk = lo - x > x - hi ? (lo - x, -1.0) : (x - hi, 1.0)
            dk < d && ((d, nx) = (dk, nk))
        end
        (d, (nx, 0.0), 0.0)
    end
end
