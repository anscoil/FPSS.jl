# Copy of pillars_fdtdx.py of the paper repository, the FDTDX side of the comparisons on
# the pillar unit cells and supercells, used by pillar_fdtdx.py. Unchanged, so that the
# notebooks run the code of the paper.
"""FDTDX (GPU FDTD in JAX) counterpart of pillars_meep.py: elliptical pillars, possibly
tapered, in a periodic cell (unit cell or supercell), at normal incidence from the
substrate.

The geometry functions are those of pillars_meep.py (same dicts, same conventions): the
structure is read from the FMMAX result file (load_reference, geometry), or built from
the parameters of pillars_fmmax.py (params_reference), then possibly repeated mx × my
times (replicate, rotation_supercell). The z profile is the stack of sections of the file,
or the exact continuous profile with num["continuous"] = True.

Each (angle, input polarization) is one FDTD run: a Gaussian pulse injected by a
unidirectional plane-wave source (TFSF) in the substrate, DFT fields at the wavelength on
one plane half a pixel below the base of the pillars (reflection) and on the first plane
above their top (transmission), normalized by a reference run in the bare substrate. The
results have the layout of solve_all in pillars_meep.py and pillars_fluxoptics.jl:
T[k, out, in], R, T_tot, R_tot, T_cells and T_field for supercells. save_results writes
the keys of the FMMAX file as well.

Permittivity (num["eps"]):
- "fdtdx": the subpixel smoothing of FDTDX (Farjadpour/Kottke tensor built by FDTDX from
  a fill fraction and a normal per pixel). The fill fraction of the pillars is computed
  here (exact ellipses, sections or continuous law, super-sampled), the rest is FDTDX:
  one value per pixel for the three components (no Yee staggering), normal from the
  gradient of the fill fraction, diagonal tensor unless num["tensor"] is "full" or
  "symmetric".
- "custom": the same tensor computed here at the Yee position of each component (box of
  one pixel centered on it), substrate interface included, normal from the gradient of
  the mean permittivity, written into the FDTDX arrays before the runs. Fallback if the
  smoothing of FDTDX is not good enough.
- "file": an inverse permittivity computed elsewhere (e.g. FluxOptics) on the Yee points
  given by export_yee_grid, loaded from num["eps_file"].
- "none": no smoothing (staircase, fill fraction > 1/2).

Stopping: Meep's criterion (stop_when_dft_decayed) on the zero orders. After the pulse,
a run stops when the DFT of the means of Ex and Ey over the reflection and transmission
planes changes by less than num["dft_tol"] over one period, or at num["max_time"]. The
pulse has a spectral std of 0.2 f by default: wider pulses (0.3 f) leave static fields
(their DC content) that do not matter for the DFT but keep energy in the cell.

Lengths are in µm in this module (times in µm/c), converted to SI for FDTDX. Phasors
follow the exp(-iωt) convention, as Meep.
"""

import math
import warnings
from time import perf_counter

import numpy as np

# Numerical options (num dict). Nx (pixels along x of the whole cell) has no default.
DEFAULTS = dict(
    eps="fdtdx",          # "fdtdx", "custom", "file" or "none" (see the module docstring)
    diagonal="inverse",   # diagonal of the custom tensor: "inverse" ((ε⁻¹)_cc) or
                          # "direct" (1/ε_cc, the choice of FDTDX)
    tensor="diagonal",    # "diagonal"; "full": 9 components, anisotropic kernel of
                          # FDTDX (not symmetric: unstable or inaccurate in tests);
                          # "symmetric": 9 components, symmetrized off-diagonal
                          # coupling (Werner & Cary), see _install_symmetric_update
    eps_file=None,        # npz of inv_eps for eps = "file" (see load_eps_file)
    supersample=8,        # sub-samples per pixel side, in x and y, for the fill fractions
    supersample_z=4,      # sub-samples per pixel along z
    dpml=None,            # PML thickness (µm), default lam
    pad_sub=None,         # substrate between the bottom PML and the pillars (µm), lam / 2
    pad_air=None,         # air between the transmission plane and the top PML (µm), lam/2
    t_gap=0.0,            # transmission plane at least t_gap above the pillars (µm)
    fwidth=None,          # spectral std of the pulse, relative to its frequency (0.2)
    dft_tol=1e-7,         # stop when the DFT of the plane means changes by less than
                          # dft_tol over one period (relative), as Meep
    max_time=None,        # maximum simulated time (µm/c), default 200 periods
    courant=0.99,         # FDTDX courant_factor (time step = courant / √3 · dx / c)
    batch=1,              # angles run together on the device by solve_all (vmap);
                          # None: from the free GPU memory. Slower in practice for
                          # unit cells: keep 1 unless measured otherwise
    dtype="float32",      # "float32" or "float64" (enables jax x64)
    continuous=False,     # exact continuous profile instead of the sections of the file
    verbosity=1,          # 0: silent, 1: one line per run, 2: FDTDX progress bars
)

LOG = "[pillars_fdtdx]"
C0 = 299792458.0
EPS0 = 8.8541878128e-12
UM = 1e-6


def option(num, key):
    """Value of a numerical option: num[key], or its default."""
    return num.get(key, DEFAULTS[key])


# ---------------------------------------------------------------------------------------
# Reference file and geometry (same as pillars_meep.py)
# ---------------------------------------------------------------------------------------


def load_reference(path):
    """FMMAX result file (pillars_fmmax.py), or a file of save_results, as a dict."""
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def _value(ref, key, default=None):
    """Scalar entry of a reference dict (saved as a 0-d or 1-element array)."""
    if key not in ref:
        return default
    return np.asarray(ref[key]).ravel()[0].item()


def params_reference(p):
    """Reference dict in the format of the FMMAX file, built from the parameters of
    pillars_fmmax.py without running FMMAX (geometry only, no results).

    p: cell ("hex", "rect" or "square"), n_cells, a, Dx, Dy, optional pillars (rows
    x0, y0, Dx, Dy, θ0), lam, n_post, n_sub, n_air, and the profile: n_layers, h, alpha
    (degrees), optional mod_depth and mod_period, or an explicit list of layers
    [(thickness, shrinkage), ...]. Same conventions as pillars_fmmax.py.
    """
    a = p["a"]
    n_cells = p.get("n_cells", 1)
    if p["cell"] == "hex":
        if n_cells != 1:
            raise ValueError("n_cells > 1 requires a rectangular cell")
        u, v = [a, 0.0], [a / 2, np.sqrt(3) * a / 2]
        centers = [(0.75 * a, np.sqrt(3) * a / 4)]
    elif p["cell"] == "rect":
        u, v = [n_cells * a, 0.0], [0.0, np.sqrt(3) * a]
        centers = [c for j in range(n_cells)
                   for c in ((j * a, 0.0), ((j + 0.5) * a, np.sqrt(3) * a / 2))]
    elif p["cell"] == "square":
        u, v = [n_cells * a, 0.0], [0.0, a]
        centers = [((j + 0.5) * a, 0.5 * a) for j in range(n_cells)]
    else:
        raise ValueError(f"unknown cell {p['cell']!r}: hex, rect or square")
    if "pillars" in p:
        rows = np.asarray(p["pillars"], dtype=float)
    else:
        rows = np.array([(x0, y0, p["Dx"], p["Dy"], 0.0) for x0, y0 in centers])
    ref = dict(u=np.array(u), v=np.array(v), pillars=rows)
    if "layers" in p:
        ref["thickness"], ref["shrink"] = np.asarray(p["layers"], dtype=float).T
    else:
        n = p["n_layers"]
        z = (np.arange(n) + 0.5) * p["h"] / n
        law = dict(alpha=np.deg2rad(p["alpha"]), mod_depth=p.get("mod_depth", 0.0),
                   mod_period=p.get("mod_period", np.inf))
        ref["thickness"], ref["shrink"] = np.full(n, p["h"] / n), shrink_law(law, z)
        ref["p_alpha"] = np.asarray(p["alpha"])
        for key in ("mod_depth", "mod_period"):
            if key in p:
                ref[f"p_{key}"] = np.asarray(p[key])
    for key in ("a", "Dx", "Dy", "n_post", "n_sub", "n_air", "lam"):
        ref[f"p_{key}"] = np.asarray(p[key])
    return ref


def geometry(ref):
    """Geometry of the reference, on a rectangular cell, as a dict (see pillars_meep.py).
    An oblique hexagonal primitive cell is replaced by the rectangle u_x × 2v_y. Pillars
    are rows (x0, y0, Dx, Dy, θ0), base diameters, in [0, Lx) × [0, Ly)."""
    u, v = np.asarray(ref["u"], dtype=float), np.asarray(ref["v"], dtype=float)
    pillars = np.array(ref["pillars"], dtype=float, ndmin=2)
    hex_supercell = v[0] != 0
    if not hex_supercell:
        cell = (float(u[0]), float(v[1]))
    else:
        if not (u[1] == 0 and np.isclose(2 * v[0], u[0], rtol=1e-8, atol=0)):
            raise ValueError("no rectangular supercell u_x × 2v_y for this lattice")
        cell = (float(u[0]), float(2 * v[1]))
        pillars[:, :2] -= pillars[0, :2].copy()
        shifted = pillars.copy()
        shifted[:, :2] += v
        pillars = np.vstack([pillars, shifted])
    pillars[:, 0] %= cell[0]
    pillars[:, 1] %= cell[1]
    thickness = np.asarray(ref["thickness"], dtype=float).ravel()
    alpha = _value(ref, "p_alpha")
    return dict(a=_value(ref, "p_a"), Dx=_value(ref, "p_Dx"), Dy=_value(ref, "p_Dy"),
                n_post=_value(ref, "p_n_post"), n_sub=_value(ref, "p_n_sub"),
                n_air=_value(ref, "p_n_air"), lam=_value(ref, "p_lam"), cell=cell,
                pillars=pillars, hex_supercell=bool(hex_supercell), thickness=thickness,
                shrink=np.asarray(ref["shrink"], dtype=float).ravel(),
                h=float(thickness.sum()),
                alpha=None if alpha is None else np.deg2rad(alpha),
                mod_depth=_value(ref, "p_mod_depth", 0.0),
                mod_period=_value(ref, "p_mod_period", np.inf),
                continuous=False, copies=(1, 1), modified=False)


def replicate(geo, mx, my, modify=None):
    """Cell made of mx × my copies of the cell of geo (see pillars_meep.py).
    num["Nx"] grids the whole new cell: Nx = mx·Nx0 keeps the pixel size.
    modify(i, j, k, row) changes pillar k of copy (i, j) (0-based); row is
    (x0, y0, Dx, Dy, θ0) in µm and radians; draw random numbers beforehand."""
    Lx, Ly = geo["cell"]
    rows = []
    for j in range(my):
        for i in range(mx):
            for k, (x0, y0, Dx, Dy, t0) in enumerate(geo["pillars"]):
                row = (x0 + i * Lx, y0 + j * Ly, Dx, Dy, t0)
                if modify is not None:
                    row = tuple(float(x) for x in modify(i, j, k, row))
                rows.append(row)
    cell = (mx * Lx, my * Ly)
    pillars = np.array(rows, dtype=float)
    pillars[:, 0] %= cell[0]
    pillars[:, 1] %= cell[1]
    mx0, my0 = geo["copies"]
    return {**geo, "cell": cell, "pillars": pillars, "copies": (mx0 * mx, my0 * my),
            "modified": geo["modified"] or modify is not None}


def rotation_supercell(geo, mx, my, dtheta, theta_start=0.0):
    """Supercell of mx × my copies whose pillars are rotated by theta_start + k·dtheta in
    copy k = j·mx + i. Returns the geometry and the angles of the copies."""
    angles = theta_start + dtheta * np.arange(mx * my)
    turn = lambda i, j, k, row: (*row[:4], row[4] + angles[j * mx + i])
    return replicate(geo, mx, my, modify=turn), angles


def shrink_law(geo, z):
    """Shrinkage of the diameters at height z (µm) in the continuous profile:
        δ(z) = 2 z tan(alpha) - mod_depth·sin(2π z / mod_period),
    or geo["profile"](z) when the geometry carries a profile (a function of z, e.g. the
    scallops of pillars_z/supercell_fdtdx.py)."""
    z = np.asarray(z, dtype=float)
    if geo.get("profile") is not None:
        return np.asarray(geo["profile"](z), dtype=float)
    return (2 * z * np.tan(geo["alpha"])
            - geo["mod_depth"] * np.sin(2 * np.pi * z / geo["mod_period"]))


def continuous_geometry(geo, num):
    """Continuous profile. The fill fractions follow shrink_law itself; the sections
    (one per pixel along z) only serve the summaries and plots. Usually not called
    directly: set num["continuous"] = True."""
    if geo["alpha"] is None:
        raise ValueError("the reference has no continuous profile (alpha)")
    n = math.ceil(geo["h"] * resolution(geo, num) - 1e-9)
    z = (np.arange(n) + 0.5) * geo["h"] / n
    return {**geo, "thickness": np.full(n, geo["h"] / n), "shrink": shrink_law(geo, z),
            "continuous": True}


def fdtdx_geometry(geo, num):
    """Geometry that FDTDX solves: the sections of the file, or the continuous profile
    when num["continuous"] = True."""
    if option(num, "continuous") and not geo["continuous"]:
        return continuous_geometry(geo, num)
    return geo


def slab_geometry(geo):
    """Same cell and sections as geo, with one pillar that covers the whole cell: a
    uniform layer of n_post, of height h (test of the source, normalization, planes)."""
    Lx, Ly = geo["cell"]
    D = 4 * max(Lx, Ly) + 2 * max(0.0, float(np.max(geo["shrink"])))
    return {**geo, "pillars": np.array([[Lx / 2, Ly / 2, D, D, 0.0]]), "Dx": D, "Dy": D}


def slab_reference(geo, thetas, dx=None, courant=0.99 / math.sqrt(3)):
    """Jones matrices of the uniform layer of slab_geometry (Airy formulas), same
    reference planes as the runs (base and top of the layer), exp(-iωt) convention.

    With dx (pixel, µm), the phase through the layer uses the wave number of the Yee
    grid, sin(k dx/2) = (n/S)·sin(π f S dx), S = c·dt/dx (FDTDX: courant_factor/√3)."""
    n1, n2, n3 = (complex(geo[k]) for k in ("n_sub", "n_post", "n_air"))
    f, h = 1 / geo["lam"], geo["h"]
    if dx is None:
        k2 = 2 * np.pi * f * n2
    else:
        k2 = 2 / dx * np.arcsin(n2 / courant * np.sin(np.pi * f * courant * dx))
    r12, t12 = (n1 - n2) / (n1 + n2), 2 * n1 / (n1 + n2)
    r23, t23 = (n2 - n3) / (n2 + n3), 2 * n2 / (n2 + n3)
    e = np.exp(1j * k2 * h)
    t = np.sqrt(n3.real / n1.real) * t12 * t23 * e / (1 + r12 * r23 * e**2)
    r = (r12 + r23 * e**2) / (1 + r12 * r23 * e**2)
    thetas = np.atleast_1d(np.asarray(thetas, dtype=float))
    n = len(thetas)
    eye = np.broadcast_to(np.eye(2), (n, 2, 2))
    return dict(thetas=thetas, T=t * eye, R=r * eye, T_tot=np.full((n, 2), abs(t)**2),
                R_tot=np.full((n, 2), abs(r)**2), t_solve=0.0, t_compile=0.0)


# ---------------------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------------------


def resolution(geo, num):
    """Pixels per µm: num["Nx"] pixels along x of the whole cell."""
    return num["Nx"] / geo["cell"][0]


_WARNED = set()


def grid(geo, num):
    """FDTDX grid and z layout, in pixels (cubic pixels of side dx, origin at the corner
    of the domain, z upward).

    From bottom to top: PML (in the substrate), substrate (source at mid-height), pillars
    from k_base (z_base = k_base·dx, on a pixel face) to z_top = z_base + h, air, PML.
    Field samples of the detectors are at z = (k + 1/2)·dx: the reflection plane k_r =
    k_base - 1 is half a pixel below the base, the transmission plane k_t the first one
    at least t_gap above the top. Along y, each copy of the cell has round(Ly0/dx)
    pixels: the pillar positions are scaled by scale_y (period error scale_y - 1).
    """
    Lx, Ly = geo["cell"]
    mx, my = geo["copies"]
    Nx = int(num["Nx"])
    if Nx % mx:
        raise ValueError(f"Nx = {Nx} must be a multiple of the copies along x ({mx})")
    res = Nx / Lx
    dx = Lx / Nx
    Ny = my * max(1, round(Ly / my * res))
    lam = geo["lam"]
    dpml = option(num, "dpml") or lam
    pad_sub = option(num, "pad_sub") or lam / 2
    pad_air = option(num, "pad_air") or lam / 2
    t_gap = option(num, "t_gap")
    n_pml = math.ceil(dpml * res - 1e-9)
    n_sub = max(4, round(pad_sub * res))
    k_base = n_pml + n_sub
    nz_pil = max(1, math.ceil(geo["h"] * res - 1e-9))
    z_base = k_base * dx
    z_top = z_base + geo["h"]
    k_t = max(k_base + nz_pil - 1, math.ceil((z_top + t_gap) / dx - 0.5 - 1e-9))
    n_air = max(2, math.ceil(pad_air * res - 1e-9))
    Nz = k_t + 1 + n_air + n_pml
    sx, sy = Nx * dx, Ny * dx
    if abs(sy / Ly - 1) > 1e-3 and (Nx, Ly, my) not in _WARNED:
        _WARNED.add((Nx, Ly, my))
        warnings.warn(f"y period error {100 * (sy / Ly - 1):+.2f}% for Nx = {Nx}: choose "
                      "Nx with best_nx or grid_options", stacklevel=2)
    return dict(resolution=res, dx=dx, Nx=Nx, Ny=Ny, Nz=Nz, size=(sx, sy, Nz * dx),
                scale_y=sy / Ly, n_pml=n_pml, dpml=n_pml * dx, freq=1 / lam,
                k_src=n_pml + n_sub // 2, k_base=k_base, nz_pil=nz_pil, k_r=k_base - 1,
                k_t=k_t, z_base=z_base, z_top=z_top, z_r=(k_base - 0.5) * dx,
                z_t=(k_t + 0.5) * dx)


def rayleigh_gap(geo, g):
    """Distance from the frequency of the run to the nearest Rayleigh anomaly of the
    cell (order (p, q) becoming propagating in the substrate or the air), and the order."""
    f = g["freq"]
    sx, sy, _ = g["size"]
    best = (np.inf, None)
    for n, medium_name in ((np.real(geo["n_sub"]), "substrate"),
                           (np.real(geo["n_air"]), "air")):
        pmax = math.ceil(2 * f * n * sx) + 1
        qmax = math.ceil(2 * f * n * sy) + 1
        for p in range(-pmax, pmax + 1):
            for q in range(-qmax, qmax + 1):
                if p == 0 and q == 0:
                    continue
                gap = abs(math.hypot(p / sx, q / sy) / n - f)
                if gap < best[0]:
                    best = (gap, (p, q, medium_name))
    return best


def pulse(geo, num):
    """Spectral std of the pulse (µm⁻¹, num["fwidth"]·f) and the time (µm/c) at which it
    is over (12 temporal std: FDTDX centers the Gaussian at 6 std)."""
    f = 1 / geo["lam"]
    rel = option(num, "fwidth")
    sigma_f = (0.2 if rel is None else rel) * f
    return sigma_f, 12 / (2 * np.pi * sigma_f)


def grid_options(geo, nx_values):
    """Period error along y for candidate values of Nx (see pillars_meep.py)."""
    Lx, Ly = geo["cell"]
    mx, my = geo["copies"]
    rows = []
    print("    Nx     Ny   px/µm  dx (nm)  y period error")
    for nx in nx_values:
        if nx % mx:
            continue
        res = nx / Lx
        ny0 = max(1, round(Ly / my * res))
        err = ny0 / (Ly / my * res) - 1
        rows.append((nx, my * ny0, res, err))
        print(f"{nx:6d} {my * ny0:6d} {res:7.2f} {1e3 / res:8.2f}  {100 * err:+.3f}% "
              f"({1e3 * err * Ly / my:+.2f} nm)")
    return rows


def best_nx(geo, pixel, spread=0.15):
    """Nx (multiple of the copies along x) whose pixel is within ±spread of pixel (µm)
    and whose y period error is the smallest."""
    Lx, Ly = geo["cell"]
    mx, my = geo["copies"]
    n0 = Lx / pixel
    lo, hi = max(1, math.floor(n0 * (1 - spread))), math.ceil(n0 * (1 + spread))
    candidates = [n for n in range(lo, hi + 1) if n % mx == 0]
    if not candidates:
        raise ValueError("no multiple of the copies along x in the range")

    def error(n):
        res = n / Lx
        return abs(max(1, round(Ly / my * res)) / (Ly / my * res) - 1)

    return min(candidates, key=lambda n: (round(error(n), 5), abs(n - n0)))


# ---------------------------------------------------------------------------------------
# Fill fractions and permittivity
# ---------------------------------------------------------------------------------------

# Offsets (pixels) of the Yee positions of Ex, Ey, Ez in a pixel (i, j, k) of FDTDX:
# Ex at (i + 1/2, j, k), Ey at (i, j + 1/2, k), Ez at (i, j, k + 1/2)
YEE = ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5))
CENTER = (0.5, 0.5, 0.5)


def _shrink_at(geo, zeta):
    """Shrinkage at heights zeta above the base (µm), nan outside [0, h)."""
    zeta = np.asarray(zeta, dtype=float)
    inside = (zeta >= 0) & (zeta < geo["h"])
    if geo["continuous"]:
        d = shrink_law(geo, np.where(inside, zeta, 0.0))
    else:
        edges = np.cumsum(geo["thickness"])
        idx = np.minimum(np.searchsorted(edges, zeta, side="right"), len(edges) - 1)
        d = geo["shrink"][idx]
    return np.where(inside, d, np.nan)


def _sample_range(c, reach, o, n, s, dx):
    """Range of pixels [b0, b1) whose sub-samples may fall within c ± reach (µm), for
    boxes of one pixel centered at (i + o)·dx, i in [0, n)."""
    lo = math.floor((c - reach) / dx - o + 0.5)
    hi = math.ceil((c + reach) / dx - o + 0.5)
    return max(0, lo), min(n, hi)


def post_fraction(geo, g, theta, offset, k0, k1, s=8, s_z=4):
    """Fraction of the volume of the pillars in boxes of one pixel centered at
    ((i + ox)·dx, (j + oy)·dx, (k + oz)·dx), for all i, j and k0 <= k < k1, rotated by
    theta (radians). Exact ellipses (shrinkage of the section, or of the continuous law,
    at each z sub-sample), periodic images included, s × s × s_z sub-samples per box.
    Returns an array (Nx, Ny, k1 - k0)."""
    Nx, Ny, dx = g["Nx"], g["Ny"], g["dx"]
    sx, sy, _ = g["size"]
    ox, oy, oz = offset
    nz = k1 - k0
    frac = np.zeros((Nx, Ny, nz))
    sub = (np.arange(s) + 0.5) / s - 0.5
    sub_z = (np.arange(s_z) + 0.5) / s_z - 0.5
    zeta = ((np.arange(k0, k1)[:, None] + oz + sub_z[None, :]) * dx
            - g["z_base"]).ravel()
    delta = _shrink_at(geo, zeta)
    valid = ~np.isnan(delta)
    if not valid.any():
        return frac
    uniq, which = np.unique(delta[valid], return_inverse=True)
    d_min, d_max = float(uniq.min()), float(uniq.max())
    corners = np.array([[0, 0], [sx, 0], [0, sy], [sx, sy]])
    for x0, y0, Dx, Dy, t0 in geo["pillars"].tolist():
        reach = (max(Dx, Dy) - d_min) / 2
        if reach <= 0:
            continue
        ra, rb = (Dx - uniq) / 2, (Dy - uniq) / 2
        ok = (ra > 0) & (rb > 0)
        cs, sn = math.cos(t0 + theta), math.sin(t0 + theta)
        # A pillar that covers the whole cell at every height (slab_geometry): its
        # images overlap, the fraction is that of the heights only
        X, Y = corners[:, 0] - x0, corners[:, 1] - y0 * g["scale_y"]
        u, v = cs * X + sn * Y, -sn * X + cs * Y
        a, b = (Dx - d_max) / 2, (Dy - d_max) / 2
        if a > 0 and b > 0 and np.all((u / a)**2 + (v / b)**2 <= 1):
            per_z = valid.reshape(nz, s_z).mean(axis=1)
            return np.broadcast_to(per_z, (Nx, Ny, nz)).copy()
        for m in (-1, 0, 1):
            for n in (-1, 0, 1):
                xc, yc = x0 + m * sx, y0 * g["scale_y"] + n * sy
                bx0, bx1 = _sample_range(xc, reach, ox, Nx, s, dx)
                by0, by1 = _sample_range(yc, reach, oy, Ny, s, dx)
                if bx0 >= bx1 or by0 >= by1:
                    continue
                X = ((np.arange(bx0, bx1)[:, None] + ox + sub).ravel() * dx - xc)
                Y = ((np.arange(by0, by1)[:, None] + oy + sub).ravel() * dx - yc)
                u = (cs * X[:, None] + sn * Y[None, :]).astype(np.float32)
                v = (-sn * X[:, None] + cs * Y[None, :]).astype(np.float32)
                a = np.where(ok, ra, np.inf).astype(np.float32)[:, None, None]
                b = np.where(ok, rb, np.inf).astype(np.float32)[:, None, None]
                inside = ((u / a)**2 + (v / b)**2 <= 1) & ok[:, None, None]
                nbx, nby = bx1 - bx0, by1 - by0
                counts = inside.reshape(-1, nbx, s, nby, s).sum(axis=(2, 4))
                per_z = np.zeros((nz * s_z, nbx, nby))
                per_z[valid] = counts[which]
                frac[bx0:bx1, by0:by1, :] += (per_z.reshape(nz, s_z, nbx, nby).sum(axis=1)
                                              .transpose(1, 2, 0)) / (s * s * s_z)
    return np.minimum(frac, 1.0)


def _materials(geo):
    """Real permittivities of the substrate, the posts and the air, and the electric
    conductivity of the posts (S/m) for a complex n_post (exact at the wavelength)."""
    for key in ("n_sub", "n_air"):
        if np.imag(complex(geo[key])) != 0:
            raise ValueError(f"{key} must be real")
    eps_post = complex(geo["n_post"]) ** 2
    omega = 2 * np.pi * C0 / (geo["lam"] * UM)
    return (float(np.real(geo["n_sub"]))**2, eps_post.real, float(np.real(geo["n_air"]))**2,
            omega * EPS0 * eps_post.imag)


def _gradient(a):
    """Gradient of a (Nx, Ny, nz) array in pixels: periodic along x and y, one-sided at
    the ends along z."""
    gx = (np.roll(a, -1, axis=0) - np.roll(a, 1, axis=0)) / 2
    gy = (np.roll(a, -1, axis=1) - np.roll(a, 1, axis=1)) / 2
    gz = np.gradient(a, axis=2)
    return np.stack([gx, gy, gz])


def custom_inv_eps(geo, num, g, theta):
    """Inverse permittivity of the structure rotated by theta at the Yee positions of
    FDTDX, smoothed over a box of one pixel centered on each component (Kottke):
        ε⁻¹ = I/ε̄ + (1/ε_h - 1/ε̄)·n nᵀ,
    ε̄ and 1/ε_h the means of ε and 1/ε over the box (substrate, posts, air), n the unit
    gradient of ε̄. Returns (3, Nx, Ny, Nz) (diagonal: (ε⁻¹)_cc at the position of E_c)
    or (9, Nx, Ny, Nz) with num["tensor"] = "full" or "symmetric" (row c at the
    position of E_c)."""
    geo = fdtdx_geometry(geo, num)
    eps_s, eps_p, eps_a, _ = _materials(geo)
    full = _full_tensor(num)
    s, s_z = option(num, "supersample"), option(num, "supersample_z")
    Nx, Ny, Nz, kb = g["Nx"], g["Ny"], g["Nz"], g["k_base"]
    k0, k1 = kb - 2, kb + g["nz_pil"] + 2
    out = np.zeros((9 if full else 3, Nx, Ny, Nz))
    for c, offset in enumerate(YEE):
        oz = offset[2]
        # Bulk: substrate where the box is entirely below the base, air above
        below = (np.arange(Nz) + oz + 0.5) <= kb
        bulk = np.where(below, 1 / eps_s, 1 / eps_a)[None, None, :]
        rows = [c] if not full else [3 * c + d for d in range(3)]
        for r in rows:
            out[r] = bulk if (not full or r == 4 * c) else 0.0
        f_post = post_fraction(geo, g, theta, offset, k0, k1, s, s_z)
        zlo = (np.arange(k0, k1) + oz - 0.5) * g["dx"]
        f_sub = np.clip((g["z_base"] - zlo) / g["dx"], 0.0, 1.0)[None, None, :]
        f_air = np.clip(1.0 - f_sub - f_post, 0.0, 1.0)
        mean = f_sub * eps_s + f_post * eps_p + f_air * eps_a
        inv_h = f_sub / eps_s + f_post / eps_p + f_air / eps_a
        grad = _gradient(mean)
        norm = np.sqrt(np.sum(grad**2, axis=0))
        n = np.where(norm > 1e-9, grad / np.where(norm > 1e-9, norm, 1.0), 0.0)
        jump = inv_h - 1 / mean
        if full:
            for d in range(3):
                out[3 * c + d, :, :, k0:k1] = (jump * n[c] * n[d]
                                               + (1 / mean if d == c else 0.0))
        elif option(num, "diagonal") == "direct":
            eps_cc = mean - (mean - 1 / inv_h) * n[c]**2
            out[c, :, :, k0:k1] = 1 / eps_cc
        else:
            out[c, :, :, k0:k1] = 1 / mean + jump * n[c]**2
    return out


def yee_grid(geo, num):
    """Coordinates (µm) of the Yee positions of Ex, Ey, Ez over the FDTDX grid, as 1D
    vectors: x and y from the corner of the cell (pillars at x0, y0·scale_y), z from the
    base of the pillars. Returns {"x_Ex": ..., "y_Ex": ..., "z_Ex": ..., ...}."""
    geo = fdtdx_geometry(geo, num)
    g = grid(geo, num)
    out = {}
    for name, (ox, oy, oz) in zip(("Ex", "Ey", "Ez"), YEE):
        out[f"x_{name}"] = (np.arange(g["Nx"]) + ox) * g["dx"]
        out[f"y_{name}"] = (np.arange(g["Ny"]) + oy) * g["dx"]
        out[f"z_{name}"] = (np.arange(g["Nz"]) + oz) * g["dx"] - g["z_base"]
    return out


def export_yee_grid(geo, num, path):
    """Write the Yee positions (yee_grid) and the FDTDX cell to path (npz), to compute
    the inverse permittivity elsewhere for num["eps"] = "file": the cell (sx, sy), the
    pillars with their y positions scaled to it, the pixel dx, the grid shape and the
    sections. Expected back: see load_eps_file."""
    geo = fdtdx_geometry(geo, num)
    g = grid(geo, num)
    pillars = geo["pillars"].copy()
    pillars[:, 1] *= g["scale_y"]
    np.savez(path, **yee_grid(geo, num), cell=np.array(g["size"][:2]), dx=g["dx"],
             shape=np.array([g["Nx"], g["Ny"], g["Nz"]]), pillars=pillars,
             thickness=geo["thickness"], shrink=geo["shrink"], h=geo["h"],
             continuous=int(geo["continuous"]), lam=geo["lam"],
             n_post=complex(geo["n_post"]), n_sub=geo["n_sub"], n_air=geo["n_air"])
    return path


def load_eps_file(path, theta, shape):
    """Inverse permittivity at angle theta from an npz file: "inv_eps", or "eps"
    (diagonal only, inverted elementwise), of shape (C, Nx, Ny, Nz) or (n, C, Nx, Ny, Nz)
    with "thetas" (n angles, radians). C = 3 (diagonal, (ε⁻¹)_cc at the position of E_c)
    or 9 (rows of ε⁻¹, row c at the position of E_c). An array written with the axes
    reversed (Julia, column-major: (Nz, Ny, Nx, C) or (Nz, Ny, Nx, C, n)) is transposed."""
    with np.load(path) as f:
        a = f["inv_eps"] if "inv_eps" in f.files else f["eps"]
        if a.shape[-3:] != tuple(shape[1:]) and a.shape[:3] == tuple(shape[1:])[::-1]:
            a = a.T
        if "inv_eps" not in f.files:
            if a.shape[-4] != 3:
                raise ValueError("eps must be diagonal (3 components): give inv_eps")
            a = 1 / a
        if a.ndim == 5:
            k = np.flatnonzero(np.isclose(f["thetas"], theta, rtol=0, atol=1e-9))
            if len(k) == 0:
                raise ValueError(f"angle {np.rad2deg(theta):g}° missing from {path}")
            a = a[k[0]]
    if a.shape[1:] != tuple(shape[1:]) or a.shape[0] != shape[0]:
        raise ValueError(f"{path}: shape {a.shape}, expected {tuple(shape)}")
    return a


# ---------------------------------------------------------------------------------------
# FDTDX objects
# ---------------------------------------------------------------------------------------

_FILLS = {}       # fill fractions of the pillar objects, by key (frozen fields: hashable)
_CLASSES = {}


def _classes():
    """FDTDX classes defined here: the pillar object (fill fractions computed by
    post_fraction, smoothing by FDTDX) and the DFT stopping condition."""
    if _CLASSES:
        return _CLASSES
    import jax
    import jax.numpy as jnp
    import fdtdx
    from fdtdx.core.jax.pytrees import frozen_field
    from fdtdx.fdtd.stop_conditions import StoppingCondition
    from fdtdx.objects.static_material.static import StaticMultiMaterialObject

    @fdtdx.autoinit
    class PillarsObject(StaticMultiMaterialObject):
        """Pillars over the whole cell, between z_base and the top pixel of the pillars:
        material "post" with the fill fraction _FILLS[fill_key] (Nx, Ny, nz_pil)."""
        fill_key: str = frozen_field(default="")

        def get_voxel_mask_for_shape(self):
            return jnp.asarray(_FILLS[self.fill_key] > 0.5)

        def get_material_mapping(self):
            return jnp.zeros(self.grid_shape, dtype=jnp.int32)

        def get_fill_fraction_for_shape(self):
            return jnp.asarray(_FILLS[self.fill_key])

    @fdtdx.autoinit
    class DftCondition(StoppingCondition):
        """Continue until step max_steps, or after min_steps as long as the DFT of the
        plane means changes by more than tol over the last period (relative, all planes
        and components together): Meep's stop_when_dft_decayed on the zero orders.
        For each plane name, the detectors name_mean (phasor of the plane mean) and
        name_series (plane mean at every step) give the DFT D and its last period W:
        the change is |W| / |D|."""
        names: tuple = frozen_field(default=())
        tol: float = frozen_field(default=1e-7)
        omega_dt: float = frozen_field(default=0.0)
        period_steps: int = frozen_field(default=1)
        min_steps: int = frozen_field(default=0)
        max_steps: int = frozen_field(default=0)

        def setup(self, state, config, objects):
            return self

        def _validate(self, state, config, objects):
            pass

        def __call__(self, state, config, objects):
            step, arrays = state
            n = self.period_steps
            start = jnp.clip(step - n, 0, None)
            s = start + jnp.arange(n)
            phase = jnp.exp(1j * self.omega_dt * s)[:, None]
            change, total = 0.0, 0.0
            for name in self.names:
                det = arrays.detector_states
                d = det[f"{name}_mean"]["phasor"].reshape(-1)
                series = det[f"{name}_series"]["fields"]
                # Same integer type for both indices (int64 with jax x64, Float64 runs)
                last = jax.lax.dynamic_slice(series, (start, jnp.zeros_like(start)),
                                             (n, series.shape[1]))
                w = jnp.sum(last * phase, axis=0)
                change = change + jnp.sum(jnp.abs(w)**2)
                total = total + jnp.sum(jnp.abs(d)**2)
            converged = change <= self.tol**2 * total
            return (step < self.max_steps) & ((step < self.min_steps) | ~converged)

    _CLASSES.update(PillarsObject=PillarsObject, DftCondition=DftCondition)
    return _CLASSES


def _jnp_dtype(num):
    import jax
    import jax.numpy as jnp
    if option(num, "dtype") == "float64":
        jax.config.update("jax_enable_x64", True)
        return jnp.float64, jnp.complex128
    return jnp.float32, jnp.complex64


def _config(geo, num, g, time_umc):
    import fdtdx
    real, _ = _jnp_dtype(num)
    return fdtdx.SimulationConfig(time=time_umc * UM / C0,
                                  grid=fdtdx.UniformGrid(spacing=g["dx"] * UM),
                                  dtype=real, courant_factor=option(num, "courant"))


def _scene(geo, num, g, pol, fill_key=None):
    """Objects and constraints of one setup: volume (air), periodic x and y, PML along
    z, substrate up to z_base (through the bottom PML), the pillars (fill_key, None for
    the bare substrate: substrate everywhere), the source at k_src (pol "x" or "y"),
    the planes "r" (k_r) and "t" (k_t, not for the bare substrate). Each plane has a
    phasor detector of the whole plane (name), and two detectors of its mean for the
    stopping condition (name_mean, name_series)."""
    import fdtdx
    real, cplx = _jnp_dtype(num)
    eps_s, eps_p, eps_a, sigma = _materials(geo)
    Nx, Ny, Nz = g["Nx"], g["Ny"], g["Nz"]
    lam_m = geo["lam"] * UM
    wave = fdtdx.WaveCharacter(wavelength=lam_m)
    objs, cons = [], []

    def at(obj, k):
        objs.append(obj)
        cons.append(obj.set_grid_coordinates(axes=(0, 1, 2), sides=("-", "-", "-"),
                                             coordinates=(0, 0, k)))

    volume = fdtdx.SimulationVolume(partial_grid_shape=(Nx, Ny, Nz),
                                    material=fdtdx.Material(permittivity=eps_a))
    at(volume, 0)
    bound = fdtdx.BoundaryConfig(
        boundary_type_minx="periodic", boundary_type_maxx="periodic",
        boundary_type_miny="periodic", boundary_type_maxy="periodic",
        boundary_type_minz="pml", boundary_type_maxz="pml",
        thickness_grid_minz=g["n_pml"], thickness_grid_maxz=g["n_pml"])
    bdict, bcons = fdtdx.boundary_objects_from_config(bound, volume)
    objs += list(bdict.values())
    cons += bcons
    k_sub = g["k_base"] if fill_key is not None else Nz
    at(fdtdx.UniformMaterialObject(partial_grid_shape=(Nx, Ny, k_sub),
                                   material=fdtdx.Material(permittivity=eps_s)), 0)
    if fill_key is not None:
        mode = option(num, "eps")
        post = fdtdx.Material(permittivity=eps_p, electric_conductivity=sigma)
        at(_classes()["PillarsObject"](
            partial_grid_shape=(Nx, Ny, g["nz_pil"]), materials={"post": post},
            fill_key=fill_key, subpixel_smoothing=mode != "none",
            subpixel_full_tensor=_full_tensor(num)), g["k_base"])
    sigma_f, _ = pulse(geo, num)
    source = fdtdx.UniformPlaneSource(
        partial_grid_shape=(Nx, Ny, 1), direction="+",
        fixed_E_polarization_vector=(1, 0, 0) if pol == "x" else (0, 1, 0),
        wave_character=wave,
        temporal_profile=fdtdx.GaussianPulseProfile(
            center_wave=wave, spectral_width=fdtdx.WaveCharacter(frequency=sigma_f * C0
                                                                  / UM)))
    at(source, g["k_src"])
    for name in _planes(fill_key):
        k = g[f"k_{name}"]
        at(fdtdx.PhasorDetector(name=name, partial_grid_shape=(Nx, Ny, 1),
                                wave_characters=[wave], components=COMPONENTS,
                                scaling_mode="pulse", plot=False, dtype=cplx), k)
        at(fdtdx.PhasorDetector(name=f"{name}_mean", partial_grid_shape=(Nx, Ny, 1),
                                wave_characters=[wave], components=("Ex", "Ey"),
                                reduce_volume=True, scaling_mode="pulse", plot=False,
                                dtype=cplx), k)
        at(fdtdx.FieldDetector(name=f"{name}_series", partial_grid_shape=(Nx, Ny, 1),
                               components=("Ex", "Ey"), reduce_volume=True, plot=False,
                               dtype=real), k)
    return objs, cons


def _planes(fill_key):
    return ("r", "t") if fill_key is not None else ("r",)


def _condition(geo, num, config, names):
    """DftCondition of a setup: after the pulse and one transit of the cell, stop when
    the DFT of the plane means changes by less than num["dft_tol"] over a period."""
    dt = config.time_step_duration
    period = geo["lam"] * UM / C0
    _, t_pulse = pulse(geo, num)
    return _classes()["DftCondition"](
        names=tuple(names), tol=option(num, "dft_tol"),
        omega_dt=2 * np.pi / period * dt, period_steps=max(1, round(period / dt)),
        min_steps=math.ceil(t_pulse * UM / C0 / dt), max_steps=config.time_steps_total)


def _new_fill(geo, num, g, theta):
    """Fill fraction of the pillars (pixel boxes, FDTDX layout), stored in _FILLS."""
    key = f"fill{len(_FILLS)}_{perf_counter()}"
    _FILLS[key] = post_fraction(geo, g, theta, CENTER, g["k_base"],
                                g["k_base"] + g["nz_pil"], option(num, "supersample"),
                                option(num, "supersample_z"))
    return key


def _place(objs, cons, config):
    import jax
    import fdtdx
    key = jax.random.PRNGKey(0)
    objects, arrays, params, config, _ = fdtdx.place_objects(
        object_list=objs, config=config, constraints=cons, key=key)
    arrays, objects, _ = fdtdx.apply_params(arrays, objects, params, key)
    return objects, arrays, config


def _full_tensor(num):
    """True if the permittivity has 9 components (num["tensor"] "full" or
    "symmetric")."""
    tensor = option(num, "tensor")
    if tensor not in ("diagonal", "full", "symmetric"):
        raise ValueError(f"unknown tensor {tensor!r}: diagonal, full or symmetric")
    return tensor != "diagonal"


_PATCH = {"installed": False, "symmetric": False}


def _set_symmetric(num):
    """Before tracing a run: symmetric off-diagonal coupling or FDTDX's own."""
    symmetric = option(num, "tensor") == "symmetric"
    if symmetric:
        _install_symmetric_update()
    _PATCH["symmetric"] = symmetric


def _install_symmetric_update():
    """Replace the E update of FDTDX (fdtdx.fdtd.forward.update_E) by a wrapper that,
    for a lossless, non-dispersive 9-component inverse permittivity and while
    _PATCH["symmetric"] is set (at tracing time), couples the components with
    symmetric weights:

        E_i += c·[(ε⁻¹)_ii K_i + Σ_{j≠i} Σ_s w_s ½((ε⁻¹)_ij(r_i) + (ε⁻¹)_ji(s)) K_j(s)],

    K = curl H, s the four K_j points around the E_i point r_i, w_s = 1/4, row j of
    ε⁻¹ stored at the E_j points. The FDTDX kernel uses (ε⁻¹)_ij(r_i) alone: its
    coupling from j to i differs from the coupling from i to j when ε⁻¹ varies in
    space (at every wall), the update is not symmetric and does not conserve energy.
    With the pair weight ½(c_ij(r_i) + c_ji(s)) the update is symmetric (Werner and
    Cary, J. Comput. Phys. 226, 2007; FDTDX does the same for its dispersive
    off-diagonal terms only).

    Implementation: the diagonal update of FDTDX (sources, PML and boundaries included)
    with the diagonal of ε⁻¹, plus the off-diagonal terms computed from the same curl.
    Every other case calls the original update. Costs about one more curl per step."""
    if _PATCH["installed"]:
        return
    import jax.numpy as jnp
    import fdtdx.fdtd.forward as forward
    from fdtdx.core.physics.curl import curl_H
    from fdtdx.fdtd.misc import avg_anisotropic_E_component
    from fdtdx.fdtd.update import (get_anisotropic_averaging_widths,
                                   pad_fields_for_boundaries)
    original = forward.update_E

    def update_E(time_step, arrays, objects, config, simulate_boundaries):
        inv = arrays.inv_permittivities
        if (not _PATCH["symmetric"] or inv.ndim != 4 or inv.shape[0] != 9
                or arrays.electric_conductivity is not None
                or arrays.fields.dispersive_P_curr is not None):
            return original(time_step=time_step, arrays=arrays, objects=objects,
                            config=config, simulate_boundaries=simulate_boundaries)
        # curl from the fields before the update (same as in the original update)
        H_pad = pad_fields_for_boundaries(arrays.fields.H, objects, config)
        curl, _ = curl_H(config, H_pad, arrays.fields.psi_E, objects,
                         simulate_boundaries)
        curl_pad = pad_fields_for_boundaries(curl, objects, config)
        widths = get_anisotropic_averaging_widths(config)
        diagonal = arrays.aset("inv_permittivities", inv[jnp.array([0, 4, 8])])
        out = original(time_step=time_step, arrays=diagonal, objects=objects,
                       config=config, simulate_boundaries=simulate_boundaries)
        # (ε⁻¹)_ji K_j stored in slot j (the averages read component j from slot j):
        # pack 1 for i = j + 1, pack 2 for i = j + 2 (mod 3), two paddings in all
        packs = [pad_fields_for_boundaries(
            jnp.stack([inv[3 * j + (j + shift) % 3] * curl[j] for j in range(3)]),
            objects, config) for shift in (1, 2)]
        rows = []
        for i in range(3):
            row = jnp.zeros_like(curl[i])
            for j in range(3):
                if j == i:
                    continue
                near = avg_anisotropic_E_component(curl_pad, component=j, location=i,
                                                   aniso_widths=widths)
                near_prod = avg_anisotropic_E_component(packs[(i - j) % 3 - 1],
                                                        component=j, location=i,
                                                        aniso_widths=widths)
                row = row + 0.5 * (inv[3 * i + j] * near + near_prod)
            rows.append(row)
        E = out.fields.E + config.courant_number * jnp.stack(rows)
        return out.aset("fields->E", E).aset("inv_permittivities", inv)

    forward.update_E = update_E
    _PATCH["installed"] = True


def _compile(objects, arrays, config, num, condition=None):
    """Compiled run: arrays (initial state) -> detector states and number of steps."""
    import jax
    import fdtdx
    key = jax.random.PRNGKey(0)
    progress = option(num, "verbosity") > 1

    def run(a):
        step, out = fdtdx.run_fdtd(arrays=a, objects=objects, config=config, key=key,
                                   stopping_condition=condition, show_progress=progress)
        return out.detector_states, step

    _set_symmetric(num)
    t0 = perf_counter()
    compiled = jax.jit(run).lower(arrays).compile()
    return compiled, perf_counter() - t0


def _compile_batch(objects, arrays, config, num, condition, batch):
    """Compiled batch of runs: (template arrays, inv_eps (batch, ...), conductivity
    (batch, ...) or None) -> detector states and numbers of steps, with a leading batch
    axis. The runs differ only by their permittivity (and conductivity); each stops on
    its own condition, the batch ends with its slowest run."""
    import jax
    import fdtdx
    key = jax.random.PRNGKey(0)
    progress = option(num, "verbosity") > 1

    def one(template, inv, cond):
        a = template.aset("inv_permittivities", inv)
        if cond is not None:
            a = a.aset("electric_conductivity", cond)
        step, out = fdtdx.run_fdtd(arrays=a, objects=objects, config=config, key=key,
                                   stopping_condition=condition, show_progress=progress)
        return out.detector_states, step

    cond0 = arrays.electric_conductivity
    batched = jax.vmap(one, in_axes=(None, 0, None if cond0 is None else 0))

    def spec(a):
        return jax.ShapeDtypeStruct((batch, *a.shape), a.dtype)

    _set_symmetric(num)
    t0 = perf_counter()
    compiled = jax.jit(batched).lower(arrays, spec(arrays.inv_permittivities),
                                      None if cond0 is None else spec(cond0)).compile()
    return compiled, perf_counter() - t0


COMPONENTS = ("Ex", "Ey", "Hx", "Hy")


def _plane(states, name):
    """Phasors of a detector plane: the four components (Nx × Ny each)."""
    a = np.asarray(states[name]["phasor"])[0, 0]
    return {c: a[i, :, :, 0] for i, c in enumerate(COMPONENTS)}


# ---------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------


class Solver:
    """Compiled FDTDX setups of one geometry: the reference (bare substrate, both input
    polarizations) and the structure (both polarizations, compiled once for all angles:
    only the permittivity array changes from one angle to the next).

    solver = Solver(geo, num); solver.reference(); out = solver.run(theta, "x"), or
    outs = solver.run_batch(thetas, "x", materials) for several angles at once.
    solve_all does all of this.
    """

    def __init__(self, geo, num):
        self.geo = fdtdx_geometry(geo, num)
        self.num = dict(num)
        self.g = grid(self.geo, num)
        self.inc = None
        self.t_compile = 0.0
        self._setups = {}

    def _log(self, text):
        if option(self.num, "verbosity") > 0:
            print(f"{LOG} {text}", flush=True)

    def reference(self):
        """Reference runs (bare substrate): incident fields at the reflection plane and
        incident flux, for each polarization, and their number of steps."""
        geo, num, g = self.geo, self.num, self.g
        config = _config(geo, num, g, option(num, "max_time") or 200 * geo["lam"])
        self.inc = {}
        for pol in "xy":
            objs, cons = _scene(geo, num, g, pol, None)
            objects, arrays, config_p = _place(objs, cons, config)
            condition = _condition(geo, num, config_p, _planes(None))
            run, t_c = _compile(objects, arrays, config_p, num, condition)
            self.t_compile += t_c
            states, step = run(arrays)
            a = plane_orders(_plane(states, "r"), geo, g, geo["n_sub"])
            inc = {c: complex(a[c][0, 0]) for c in COMPONENTS}
            inc["S"] = orders_flux(a)
            inc["steps"] = int(step)
            self.inc[pol] = inc
            if int(step) >= config_p.time_steps_total:
                warnings.warn("the reference run reached max_time", stacklevel=2)
        return self.inc

    def _setup(self, pol):
        """Compiled structure setup of one polarization (built at the first call)."""
        if pol in self._setups:
            return self._setups[pol]
        geo, num, g = self.geo, self.num, self.g
        if option(num, "tensor") == "full":
            warnings.warn("tensor = 'full': the anisotropic kernel of FDTDX 0.6.3 diverged "
                          "(eps = 'fdtdx') or lost energy (eps = 'custom') in tests; "
                          "tensor = 'symmetric' symmetrizes it", stacklevel=2)
        if self.inc is None:
            self.reference()
        config = _config(geo, num, g, option(num, "max_time") or 200 * geo["lam"])
        key = _new_fill(geo, num, g, 0.0)
        objs, cons = _scene(geo, num, g, pol, key)
        objects, arrays, config = _place(objs, cons, config)
        condition = _condition(geo, num, config, _planes(key))
        cond0 = arrays.electric_conductivity
        materials0 = None
        if option(num, "eps") in ("fdtdx", "none") or cond0 is not None:
            # host copy of the θ = 0 materials (the template follows the runs)
            materials0 = (np.asarray(arrays.inv_permittivities),
                          None if cond0 is None else np.asarray(cond0))
        setup = dict(arrays=arrays, objects=objects, config=config, run=None, batched={},
                     dt=config.time_step_duration * C0 / UM, key=key, condition=condition,
                     materials0=materials0)
        self._setups[pol] = setup
        return setup

    def batch_size(self, n):
        """Number of angles run together (num["batch"], at most n). By default, from
        the free memory of the GPU (about 40 words per voxel and run, half of the free
        memory, at most 32); 1 on a CPU, where batches bring nothing."""
        b = option(self.num, "batch")
        if b is None:
            b = 1
            import jax
            dev = jax.devices()[0]
            try:
                stats = dev.memory_stats() if dev.platform == "gpu" else None
            except Exception:
                stats = None
            if stats and "bytes_limit" in stats:
                free = stats["bytes_limit"] - stats.get("bytes_in_use", 0)
                g = self.g
                word = 8 if option(self.num, "dtype") == "float64" else 4
                per_run = 40 * word * g["Nx"] * g["Ny"] * g["Nz"]
                b = int(min(32, max(1, 0.5 * free // per_run)))
        return max(1, min(int(b), n))

    def material_arrays(self, theta):
        """Inverse permittivity (and conductivity) arrays of the structure rotated by
        theta (radians), as num["eps"] requires: FDTDX smoothing on the fill fraction of
        post_fraction ("fdtdx", "none"), custom_inv_eps ("custom") or the file
        ("file"). Returns (inv_eps, conductivity or None) as numpy arrays."""
        geo, num, g = self.geo, self.num, self.g
        setup = self._setup("x")
        mode = option(num, "eps")
        template = setup["arrays"]
        cond = template.electric_conductivity
        if mode in ("fdtdx", "none") or cond is not None:
            if theta == 0.0:
                inv, cond = setup["materials0"]
            else:
                key = _new_fill(geo, num, g, theta)
                objs, cons = _scene(geo, num, g, "x", key)
                _, arrays, _ = _place(objs, cons, _config(geo, num, g, 1.0))
                del _FILLS[key]
                inv = np.asarray(arrays.inv_permittivities)
                cond = (None if arrays.electric_conductivity is None
                        else np.asarray(arrays.electric_conductivity))
                del arrays
        shape = template.inv_permittivities.shape
        if mode == "custom":
            inv = custom_inv_eps(geo, num, g, theta)
        elif mode == "file":
            inv = load_eps_file(option(num, "eps_file"), theta, shape)
        if inv.shape != tuple(shape):
            raise ValueError(f"permittivity of shape {inv.shape}, FDTDX expects {shape}")
        return inv, cond

    def _park(self, pol):
        """Moves the arrays of the other polarizations' setups (fields, boundary and
        detector states, materials) to the host, so that a single one lives on the
        device: two of them did not fit in 12 GB for the 10 × 10 supercell at 15 nm.
        A parked setup goes back to the device at its next run (numpy leaves are
        transferred by the call), at the cost of one host-to-device copy."""
        import jax
        for p, s in self._setups.items():
            if p != pol:
                s["arrays"] = jax.tree_util.tree_map(np.asarray, s["arrays"])

    def run(self, theta, pol, materials=None, keep_states=False):
        """One run of the structure rotated by theta (radians), input polarization pol:
        jones_columns, plus the number of steps, the simulated time (µm/c), the final
        DFT change and whether max_time was reached (and the detector states with
        keep_states)."""
        import jax.numpy as jnp
        self._park(pol)
        setup = self._setup(pol)
        if setup["run"] is None:
            setup["run"], t_c = _compile(setup["objects"], setup["arrays"],
                                         setup["config"], self.num, setup["condition"])
            self.t_compile += t_c
        inv, cond = materials if materials is not None else self.material_arrays(theta)
        arrays = setup["arrays"]
        dtype = arrays.inv_permittivities.dtype
        arrays = arrays.aset("inv_permittivities", jnp.asarray(inv, dtype=dtype))
        if cond is not None:
            arrays = arrays.aset("electric_conductivity", jnp.asarray(cond, dtype=dtype))
        # The template keeps this run's ε: the previous one is freed on the device
        setup["arrays"] = arrays
        states, step = setup["run"](arrays)
        return self._output(states, int(step), pol, setup, keep_states)

    def run_batch(self, thetas, pol, materials):
        """Runs of the structure rotated by each angle of thetas (radians), input
        polarization pol, in one batched call on the device (vmap over the permittivity
        arrays): list of the outputs of run. materials: material_arrays of each angle.
        One compilation per batch size."""
        import jax
        import jax.numpy as jnp
        b = len(thetas)
        if b == 1:
            return [self.run(thetas[0], pol, materials[0])]
        self._park(pol)
        setup = self._setup(pol)
        fn = setup["batched"].get(b)
        if fn is None:
            fn, t_c = _compile_batch(setup["objects"], setup["arrays"], setup["config"],
                                     self.num, setup["condition"], b)
            self.t_compile += t_c
            setup["batched"][b] = fn
        template = setup["arrays"]
        dtype = template.inv_permittivities.dtype
        inv = jnp.asarray(np.stack([m[0] for m in materials]), dtype=dtype)
        cond = None
        if template.electric_conductivity is not None:
            cond = jnp.asarray(np.stack([m[1] for m in materials]), dtype=dtype)
        states, steps = fn(template, inv, cond)
        states = jax.tree_util.tree_map(np.asarray, states)
        steps = np.asarray(steps)
        return [self._output(jax.tree_util.tree_map(lambda a, i=i: a[i], states),
                             int(steps[i]), pol, setup) for i in range(b)]

    def _output(self, states, step, pol, setup, keep_states=False):
        """Output of one run from its detector states and number of steps."""
        out = jones_columns(_plane(states, "r"), _plane(states, "t"), self.inc[pol], pol,
                            self.geo, self.g, option(self.num, "t_gap"))
        out["steps"] = step
        out["time"] = step * setup["dt"]
        out["dft_change"] = dft_change(states, _planes(setup["key"]), setup["condition"],
                                       step)
        out["max_time"] = step >= setup["config"].time_steps_total
        # Transmitted zero order as a function of the simulated time, one sample per
        # period (convergence history, as convergence() but for every run)
        _, out["t_running"] = running_zero_order(states, setup, self.inc[pol], pol,
                                                 self.geo, self.g, step,
                                                 every=setup["condition"].period_steps)
        if keep_states:
            out["states"] = states
        return out


def dft_change(states, names, condition, step):
    """Relative change of the DFT of the plane means over the last period of a run
    (the quantity DftCondition compares to dft_tol), from its detector states."""
    n = condition.period_steps
    start = max(0, step - n)
    s = start + np.arange(n)
    phase = np.exp(1j * condition.omega_dt * s)[:, None]
    change = total = 0.0
    for name in names:
        d = np.asarray(states[f"{name}_mean"]["phasor"]).reshape(-1)
        last = np.asarray(states[f"{name}_series"]["fields"])[start:start + n]
        change += np.sum(np.abs(np.sum(last * phase, axis=0))**2)
        total += np.sum(np.abs(d)**2)
    return float(np.sqrt(change / total))


def plane_orders(plane, geo, g, n):
    """Orders of the fields of a detector plane in a medium of index n (FFT layout,
    order (0, 0) = mean over the plane), as they are at the sample points (i·dx, j·dx)
    of the plane, before the co-location of FDTDX.

    FDTDX brings the six components to the point (i, j, k + 1/2) by half-step averages
    (interpolate_fields): Ex over x and z, Ey over y and z, Hx over y, Hy over x. On an
    order of wave vector (kx, ky, kz), the average of the two samples ±d/2 apart is the
    value at the middle times cos(k·d/2): the factors are divided out here, kz being
    the wave number along z in the medium of the plane (complex for the evanescent
    orders, cos → cosh). Without this, the zero order is scaled by cos(k n dx/2): t by
    cos(k n_air dx/2)/cos(k n_sub dx/2), 1 + 0.4% at dx = 25 nm."""
    nx, ny, dx = g["Nx"], g["Ny"], g["dx"]
    kx, ky = _wave_vectors(g)
    k = 2 * np.pi / geo["lam"] * np.real(n)
    kz = np.sqrt((k**2 - kx**2 - ky**2).astype(complex))
    kz = np.where(kz.imag < 0, -kz, kz)

    def safe(f):
        return np.where(np.abs(f) > 1e-3, f, 1.0)

    fx, fy = safe(np.cos(kx * dx / 2)), safe(np.cos(ky * dx / 2))
    fz = safe(np.cos(kz * dx / 2))
    a = {c: np.fft.fft2(plane[c]) / (nx * ny) for c in COMPONENTS}
    a["Ex"] = a["Ex"] / (fx * fz)
    a["Ey"] = a["Ey"] / (fy * fz)
    a["Hx"] = a["Hx"] / fy
    a["Hy"] = a["Hy"] / fx
    return a


def _wave_vectors(g):
    """Transverse wave vectors of the orders of the FDTDX cell (FFT layout), (Nx, 1) and
    (1, Ny)."""
    nx, ny = g["Nx"], g["Ny"]
    sx, sy, _ = g["size"]
    kx = 2 * np.pi * np.fft.fftfreq(nx, sx / nx)[:, None]
    ky = 2 * np.pi * np.fft.fftfreq(ny, sy / ny)[None, :]
    return kx, ky


def upgrade_results(res, geo, num):
    """Results of solve_all computed before plane_orders (versions up to 18 Nov 2026),
    brought to the current conventions without rerunning: zero order and orders of the
    transmitted field corrected for the co-location of FDTDX, orders referred to the
    pixel centers, T_cells recomputed from them. geo and num are those of the run. R is
    unchanged (both of its fields are in the substrate); T_tot and R_tot are left as they
    are (their correction needs H, a relative change of order (k·n·dx)²/8)."""
    geo = fdtdx_geometry(geo, num)
    g = grid(geo, num)
    dx = g["dx"]
    k0 = 2 * np.pi / geo["lam"]
    k_air = k0 * np.real(geo["n_air"])
    f_sub = np.cos(k0 * np.real(geo["n_sub"]) * dx / 2)
    out = dict(res)
    out["T"] = res["T"] * f_sub / np.cos(k_air * dx / 2)
    if "T_field" not in res:
        out["T_cells"] = res["T_cells"] * f_sub / np.cos(k_air * dx / 2)
        return out
    kx, ky = _wave_vectors(g)
    kz = np.sqrt((k_air**2 - kx**2 - ky**2).astype(complex))
    kz = np.where(kz.imag < 0, -kz, kz)

    def safe(f):
        return np.where(np.abs(f) > 1e-3, f, 1.0)

    fz = safe(np.cos(kz * dx / 2))
    center = np.exp(1j * (kx + ky) * dx / 2)
    factor = [center / (safe(np.cos(kx * dx / 2)) * fz),
              center / (safe(np.cos(ky * dx / 2)) * fz)]
    field = np.array(res["T_field"], dtype=complex) * f_sub
    for o in range(2):
        field[:, :, :, o, :] *= factor[o][None, :, :, None]
    out["T_field"] = field
    copies = geo["copies"]
    cells = np.zeros_like(np.asarray(res["T_cells"], dtype=complex))
    for k in range(field.shape[0]):
        for o in range(2):
            for i in range(2):
                cells[k, :, :, o, i] = cell_means(field[k, :, :, o, i], copies)
    out["T_cells"] = cells
    return out


def orders_flux(a):
    """Mean Poynting flux along z from the orders of a plane (Parseval):
    Σ Re(Ex·Hy* - Ey·Hx*) over the orders, arbitrary units."""
    s = a["Ex"] * np.conj(a["Hy"]) - a["Ey"] * np.conj(a["Hx"])
    return float(np.sum(s.real))


def jones_columns(plane_r, plane_t, inc, pol, geo, g, t_gap=0.0):
    """Jones columns of one run from its two planes and the incident field inc of its
    polarization (Solver.reference), from the orders of plane_orders:

    - r: zero order of the reflected field (total minus incident) on the reflection
      plane, brought to the base of the pillars (phase exp(2i k_sub (z_r - z_base)));
    - t: zero order of the transmitted field brought down to the top of the pillars,
      over the incident field brought up to their base, power-normalized:
      sqrt(n_air/n_sub)·E_t/E_in;
    - T_tot, R_tot: transmitted and reflected fluxes over the incident flux;
    - t_cells, t_field: means over the copies of the cell and all orders of the
      transmitted field, normalized like t. The orders are referred to the centers of
      the pixels ((i + 1/2)·dx, (j + 1/2)·dx), as in pillars_fluxoptics.jl: FDTDX
      samples at (i·dx, j·dx), a shift of half a pixel (phase exp(i(kx + ky)dx/2)),
      which the block model of the copies (copy_orders) would otherwise misplace.
    The transmission plane is z_t - z_top above the top (less than one pixel with
    t_gap = 0): the propagating orders are brought down to the top; the evanescent ones
    are kept as measured (t_gap = 0) or dropped (t_gap > 0, as in pillars_meep.py).
    """
    k0 = 2 * np.pi / geo["lam"]
    k_sub, k_air = k0 * np.real(geo["n_sub"]), k0 * np.real(geo["n_air"])
    e0 = inc["Ex"] if pol == "x" else inc["Ey"]
    e_base = e0 * np.exp(1j * k_sub * (g["z_base"] - g["z_r"]))
    ar = plane_orders(plane_r, geo, g, geo["n_sub"])
    scattered = {c: ar[c].copy() for c in COMPONENTS}
    for c in COMPONENTS:
        scattered[c][0, 0] -= inc[c]
    r = np.array([scattered["Ex"][0, 0], scattered["Ey"][0, 0]]) / e0
    r = r * np.exp(2j * k_sub * (g["z_r"] - g["z_base"]))
    R_tot = -orders_flux(scattered) / inc["S"]
    at = plane_orders(plane_t, geo, g, geo["n_air"])
    T_tot = orders_flux(at) / inc["S"]
    gap = g["z_t"] - g["z_top"]
    kx, ky = _wave_vectors(g)
    kz2 = k_air**2 - kx**2 - ky**2
    prop = kz2 > 0
    back = np.where(prop, np.exp(-1j * np.sqrt(np.maximum(kz2, 0)) * gap),
                    0.0 if t_gap > 0 else 1.0)
    center = np.exp(1j * (kx + ky) * g["dx"] / 2)
    ax = at["Ex"] * back * center
    ay = at["Ey"] * back * center
    scale = np.sqrt(np.real(geo["n_air"]) / np.real(geo["n_sub"])) / e_base
    t = scale * np.array([ax[0, 0], ay[0, 0]])
    mx, my = geo["copies"]
    cells = [cell_means(a, (mx, my)) for a in (ax, ay)]
    t_cells = scale * np.stack(cells, axis=-1)
    t_field = scale * np.stack([ax, ay], axis=-1) if mx * my > 1 else None
    return dict(t=t, r=r, T_tot=float(T_tot), R_tot=float(R_tot), t_cells=t_cells,
                t_field=t_field)


def solve_all(thetas, geo_file, num):
    """Jones matrices T[k, out, in] and R for all angles, in the format of solve_all in
    pillars_meep.py and pillars_fluxoptics.jl. Two reference runs (one per input
    polarization), then one run per (angle, polarization), the angles in batches of
    num["batch"] run together on the device (Solver.batch_size; the last batch is padded
    by repeating its last angle). Also returns the wall time of each run t_run[k, in]
    (time of its batch over the number of its angles), its number of steps and
    simulated time (µm/c), the reference time t_ref, the compilation time t_compile and
    the total t_solve. If a batched run fails, the angles are run one at a time."""
    import jax
    t_start = perf_counter()
    solver = Solver(geo_file, num)
    geo, g = solver.geo, solver.g
    thetas = np.atleast_1d(np.asarray(thetas, dtype=float))
    n = len(thetas)
    sigma_f, t_pulse = pulse(geo, num)
    device = str(jax.devices()[0])
    b = solver.batch_size(n)
    solver._log(f"{2 * n} runs, grid {g['Nx']} × {g['Ny']} × {g['Nz']} "
                f"({g['resolution']:.2f} px/µm), eps {option(num, 'eps')} "
                f"({option(num, 'tensor')}), pulse {t_pulse:.1f} µm/c, dft_tol "
                f"{option(num, 'dft_tol'):.0e}, batches of {b}, {device}")
    solver.reference()
    t_ref = perf_counter() - t_start
    mx, my = geo["copies"]
    T, R = np.zeros((n, 2, 2), complex), np.zeros((n, 2, 2), complex)
    T_cells = np.zeros((n, mx, my, 2, 2), complex)
    T_field = np.zeros((n, g["Nx"], g["Ny"], 2, 2), complex) if mx * my > 1 else None
    T_tot, R_tot = np.zeros((n, 2)), np.zeros((n, 2))
    t_run, sim_time, steps = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
    change = np.zeros((n, 2))
    runnings = [[None, None] for _ in range(n)]
    t_eps = 0.0
    start = 0
    while start < n:
        idx = list(range(start, min(start + b, n)))
        start += len(idx)
        t0 = perf_counter()
        mats = [solver.material_arrays(thetas[k]) for k in idx]
        t_eps += perf_counter() - t0
        pad = b - len(idx)
        for j, pol in enumerate("xy"):
            t0 = perf_counter()
            outs = None
            if b > 1:
                try:
                    outs = solver.run_batch([thetas[k] for k in idx] + [thetas[idx[-1]]]
                                            * pad, pol, mats + [mats[-1]] * pad)
                    outs = outs[:len(idx)]
                except Exception as exc:
                    warnings.warn(f"batched runs failed ({exc!r}): one angle at a time",
                                  stacklevel=2)
                    b = 1
            if outs is None:
                outs = [solver.run(thetas[k], pol, m) for k, m in zip(idx, mats)]
            elapsed = (perf_counter() - t0) / len(idx)
            for k, out in zip(idx, outs):
                t_run[k, j], sim_time[k, j] = elapsed, out["time"]
                steps[k, j], change[k, j] = out["steps"], out["dft_change"]
                runnings[k][j] = out.get("t_running")
                T[k, :, j], R[k, :, j] = out["t"], out["r"]
                T_tot[k, j], R_tot[k, j] = out["T_tot"], out["R_tot"]
                T_cells[k, ..., j] = out["t_cells"]
                if T_field is not None:
                    T_field[k, ..., j] = out["t_field"]
                solver._log(f"θ = {np.rad2deg(thetas[k]):.2f}°, {pol} input: |T|² = "
                            f"{np.sum(np.abs(out['t'])**2):.4f}, T_tot + R_tot = "
                            f"{out['T_tot'] + out['R_tot']:.5f}, {out['steps']} steps "
                            f"({out['time']:.0f} µm/c), DFT change "
                            f"{out['dft_change']:.1e}"
                            f"{' (max_time)' if out['max_time'] else ''}, "
                            f"{t_run[k, j]:.1f} s")
    for key in [s["key"] for s in solver._setups.values()]:
        _FILLS.pop(key, None)
    res = dict(thetas=thetas, T=T, R=R, T_cells=T_cells, T_tot=T_tot, R_tot=R_tot,
               t_run=t_run, sim_time=sim_time, steps=steps, dft_change=change,
               t_ref=t_ref, t_eps=t_eps,
               t_compile=solver.t_compile, t_solve=perf_counter() - t_start,
               resolution=g["resolution"], grid=np.array([g["Nx"], g["Ny"], g["Nz"]]),
               cell=np.array(g["size"][:2]), device=device)
    if T_field is not None:
        res["T_field"] = T_field
    # Convergence histories: t_running[k, j, sample, out] one sample per period of the
    # source (NaN padding), time between samples in µm/c
    L = max((len(r) for row in runnings for r in row if r is not None), default=0)
    if L:
        h = np.full((n, 2, L, 2), np.nan + 0j)
        for k in range(n):
            for j in range(2):
                r = runnings[k][j]
                if r is not None:
                    h[k, j, :len(r)] = r
        res["t_running"] = h
        setup0 = next(iter(solver._setups.values()))
        res["t_running_dt"] = setup0["dt"] * setup0["condition"].period_steps
    return res


def running_zero_order(states, setup, inc, pol, geo, g, steps, every=1):
    """Running DFT of the mean field on the transmission plane, normalized as in
    jones_columns: the transmitted zero order (x and y components) after each step, or
    every `every` steps. Returns (times in µm/c, t of shape (samples, 2))."""
    cond = setup["condition"]
    x = np.asarray(states["t_series"]["fields"])[:steps]
    s = np.arange(len(x))
    running = np.cumsum(x * np.exp(1j * cond.omega_dt * s)[:, None], axis=0)
    final = np.asarray(states["t_mean"]["phasor"]).reshape(-1)
    k = int(np.argmax(np.abs(final)))
    running *= final[k] / running[-1, k]            # normalization of the detector
    k0 = 2 * np.pi / geo["lam"]
    e0 = inc["Ex"] if pol == "x" else inc["Ey"]
    e_base = e0 * np.exp(1j * k0 * np.real(geo["n_sub"]) * (g["z_base"] - g["z_r"]))
    back = np.exp(-1j * k0 * np.real(geo["n_air"]) * (g["z_t"] - g["z_top"]))
    back /= np.cos(k0 * np.real(geo["n_air"]) * g["dx"] / 2)    # see plane_orders
    t = running * back * np.sqrt(np.real(geo["n_air"]) / np.real(geo["n_sub"])) / e_base
    times = (s + 1) * setup["dt"]
    keep = np.arange(every - 1, len(t), every)
    if len(t) and keep[-1:].tolist() != [len(t) - 1]:
        keep = np.append(keep, len(t) - 1)
    return times[keep], t[keep]


def convergence(geo, num, theta=0.0, pol="x", plot=True):
    """Transmitted zero order as a function of the simulated time, from one run of the
    structure rotated by theta (radians) up to num["max_time"] (dft_tol = 0: no early
    stop). The running DFT of the mean field on the transmission plane, normalized as
    in jones_columns. Returns (times in µm/c, t of shape (steps, 2): x and y
    components) and plots |t|² and |t(time) - t(end)| with plot = True."""
    solver = Solver(geo, num)
    solver.reference()                     # the reference runs keep their dft_tol
    solver.num["dft_tol"] = 0.0
    out = solver.run(theta, pol, keep_states=True)
    states, setup = out["states"], solver._setups[pol]
    times, t = running_zero_order(states, setup, solver.inc[pol], pol, solver.geo,
                                  solver.g, out["steps"])
    if plot:
        import matplotlib.pyplot as plt
        j = 0 if pol == "x" else 1
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        ax1.plot(times, np.abs(t[:, j])**2, label=f"|t{pol}{pol}|²")
        ax1.plot(times, np.abs(t[:, 1 - j])**2, label="cross-polarized")
        ax1.set_ylim(0, 1.05)
        ax1.set_xlabel("time (µm/c)")
        ax1.set_ylabel("|t|²")
        ax1.legend()
        err = np.linalg.norm(t - t[-1], axis=1)
        ax2.semilogy(times, np.maximum(err, 1e-12))
        ax2.set_xlabel("time (µm/c)")
        ax2.set_ylabel("|t(time) - t(end)|")
        ax2.grid(True, which="both", alpha=0.3)
        fig.suptitle(f"θ = {np.rad2deg(theta):g}°, {pol} input, DFT change at the end "
                     f"{out['dft_change']:.1e}")
        fig.tight_layout()
    return times, t


# ---------------------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------------------

SCALARS = {"t_solve", "t_ref", "t_compile", "t_eps", "num_terms", "resolution",
           "t_running_dt", "device"}


def tag(geo, num):
    """Short file tag: cell (nm), copies, base diameters, profile, Nx, eps mode."""
    Lx, Ly = geo["cell"]
    mx, my = geo["copies"]
    copies = ("" if (mx, my) == (1, 1)
              else f"_{mx}x{my}" + ("mod" if geo["modified"] else ""))
    profile = "cont" if geo["continuous"] else f"L{len(geo['thickness'])}"
    return (f"{round(1e3 * Lx)}x{round(1e3 * Ly)}nm{copies}_"
            f"{round(1e3 * geo['Dx'])}x{round(1e3 * geo['Dy'])}nm_{profile}_Nx{num['Nx']}"
            f"_{option(num, 'eps')}")


def save_results(res, geo, num, path=None):
    """Save the results, the geometry FDTDX solved and the parameters (prefix p_), with
    the keys of the FMMAX file (u, v, pillars of the rounded cell, thickness, shrink,
    num_terms = 0), so that pillars_fluxoptics.jl reads it as a reference."""
    geo = fdtdx_geometry(geo, num)
    g = grid(geo, num)
    path = path or f"pillars_fdtdx_{tag(geo, num)}.npz"
    sx, sy, _ = g["size"]
    pillars = geo["pillars"].copy()
    pillars[:, 1] *= g["scale_y"]
    out = {k: np.atleast_1d(np.asarray(v)) for k, v in res.items()}
    out.update(u=np.array([sx, 0.0]), v=np.array([0.0, sy]), pillars=pillars,
               thickness=geo["thickness"], shrink=geo["shrink"], num_terms=np.array([0]))
    params = dict(a=geo["a"], Dx=geo["Dx"], Dy=geo["Dy"], n_post=geo["n_post"],
                  n_sub=geo["n_sub"], n_air=geo["n_air"], lam=geo["lam"])
    if geo["alpha"] is not None:
        params["alpha"] = np.rad2deg(geo["alpha"])
    if geo["mod_depth"]:
        params.update(mod_depth=geo["mod_depth"], mod_period=geo["mod_period"])
    params.update(Nx=g["Nx"], Ny=g["Ny"], Nz=g["Nz"], period_error=g["scale_y"] - 1,
                  dpml=g["dpml"], t_gap=g["z_t"] - g["z_top"],
                  fwidth=pulse(geo, num)[0] * geo["lam"],
                  dft_tol=option(num, "dft_tol"), eps=option(num, "eps"),
                  tensor=option(num, "tensor"), continuous=int(geo["continuous"]),
                  modified=int(geo["modified"]))
    for k, v in params.items():
        out[f"p_{k}"] = np.atleast_1d(np.asarray(v))
    out["p_copies"] = np.array(geo["copies"])
    np.savez(path, **out)
    return path


def load_results(path):
    """Results of save_results (or of an FMMAX or Meep file), scalars restored."""
    res = load_reference(path)
    for k, v in res.items():
        if (k in SCALARS or k.startswith("p_")) and v.size == 1:
            res[k] = v.ravel()[0].item()
    return res


# ---------------------------------------------------------------------------------------
# Geometry summary and plots
# ---------------------------------------------------------------------------------------


def geometry_summary(geo, num):
    """Cell, grid, z layout, time step, pulse, sections of the first pillar."""
    geo = fdtdx_geometry(geo, num)
    g = grid(geo, num)
    Lx, Ly = geo["cell"]
    sx, sy, sz = g["size"]
    res, dx = g["resolution"], g["dx"]
    mx, my = geo["copies"]
    voxels = g["Nx"] * g["Ny"] * g["Nz"]
    comps = (9 if _full_tensor(num) else 3) if option(num, "eps") != "none" \
        else 1
    word = 8 if option(num, "dtype") == "float64" else 4
    print(f"cell {1e3 * Lx:.1f} × {1e3 * Ly:.1f} nm, {len(geo['pillars'])} pillars; FDTDX "
          f"cell {1e3 * sx:.1f} × {1e3 * sy:.1f} nm (y period error "
          f"{100 * (g['scale_y'] - 1):+.3f}%)")
    print(f"grid {g['Nx']} × {g['Ny']} × {g['Nz']} = {voxels / 1e6:.2f} M voxels, "
          f"{res:.2f} px/µm (pixel {1e3 * dx:.2f} nm), fields and ε about "
          f"{(6 + comps) * word * voxels / 1e9:.2f} GB on the GPU (plus PML)")
    if (mx, my) != (1, 1):
        print(f"{mx} × {my} copies of the cell of the file"
              + (", modified (zero order not comparable to FMMAX)" if geo["modified"]
                 else ""))
    gap, order = rayleigh_gap(geo, g)
    sigma_f, t_pulse = pulse(geo, num)
    dt = option(num, "courant") / math.sqrt(3) * dx
    max_time = option(num, "max_time") or 200 * geo["lam"]
    print(f"nearest Rayleigh anomaly: order {order[:2]} in the {order[2]}, "
          f"{100 * gap / g['freq']:.1f}% from f; pulse std {sigma_f / g['freq']:.3f} f, "
          f"over after {t_pulse:.1f} µm/c")
    print(f"time step {1e3 * dt:.2f} nm/c, at most {math.ceil(max_time / dt)} steps "
          f"({max_time:.0f} µm/c), stop when the DFT changes by < "
          f"{option(num, 'dft_tol'):.0e} per period")
    print(f"z: PML {g['n_pml']} px, source {g['k_base'] - g['k_src']} px below the "
          f"pillars, reflection plane {1e3 * (g['z_base'] - g['z_r']):.1f} nm below, "
          f"transmission plane {1e3 * (g['z_t'] - g['z_top']):.1f} nm above them")
    print(f"permittivity: {option(num, 'eps')} ({option(num, 'tensor')}), fill fractions "
          f"on {option(num, 'supersample')}² × {option(num, 'supersample_z')} sub-samples")
    L = len(geo["thickness"])
    Dx0, Dy0 = geo["pillars"][0, 2], geo["pillars"][0, 3]
    profile = "continuous profile" if geo["continuous"] else f"{L} sections"
    print(f"{profile}, h = {1e3 * geo['h']:.1f} nm ({geo['h'] * res:.2f} px), "
          f"λ = {1e3 * geo['lam']:.1f} nm")
    print("   k   z (nm)   t (nm)  Dx (nm)  Dy (nm)  pixels")
    z = np.cumsum(geo["thickness"]) - geo["thickness"] / 2
    ks = range(L) if L <= 40 else sorted(set(range(0, L, -(-L // 20))) | {L - 1})
    for k in ks:
        t, d = geo["thickness"][k], geo["shrink"][k]
        print(f"{k + 1:4d} {1e3 * z[k]:8.1f} {1e3 * t:8.1f} {1e3 * (Dx0 - d):8.1f} "
              f"{1e3 * (Dy0 - d):8.1f} {t * res:7.2f}")


def eps_array(geo, num, theta=0.0, mode=None):
    """Inverse permittivity FDTDX would use for the structure rotated by theta
    (radians), for num["eps"] or mode: numpy array (C, Nx, Ny, Nz). Places the objects
    without compiling or running anything (custom: no FDTDX at all)."""
    num = dict(num, eps=mode or option(num, "eps"))
    geo = fdtdx_geometry(geo, num)
    g = grid(geo, num)
    if num["eps"] == "custom":
        return custom_inv_eps(geo, num, g, theta)
    key = _new_fill(geo, num, g, theta)
    objs, cons = _scene(geo, num, g, "x", key)
    _, arrays, _ = _place(objs, cons, _config(geo, num, g, 1.0))
    del _FILLS[key]
    inv = np.asarray(arrays.inv_permittivities)
    if num["eps"] == "file":
        inv = load_eps_file(option(num, "eps_file"), theta, inv.shape)
    return inv


def _component(inv, c):
    """Inverse permittivity seen by E_c (diagonal entry of row c)."""
    if inv.shape[0] == 1:
        return inv[0]
    if inv.shape[0] == 3:
        return inv[c]
    return inv[4 * c]


def compare_eps(geo, num, theta=0.0, modes=("fdtdx", "custom")):
    """Differences between the permittivities of two modes, per component, over the
    layer of the pillars and the substrate interface: max |Δε| and the fraction of
    pixels that differ by more than 1e-3. Returns the two arrays."""
    a, b = (eps_array(geo, num, theta, m) for m in modes)
    g = grid(fdtdx_geometry(geo, num), num)
    k0, k1 = g["k_base"] - 2, g["k_base"] + g["nz_pil"] + 2
    for c, name in enumerate(("Ex", "Ey", "Ez")):
        ea = 1 / _component(a, c)[:, :, k0:k1]
        eb = 1 / _component(b, c)[:, :, k0:k1]
        d = np.abs(ea - eb)
        print(f"{name}: max|Δε| = {d.max():.3f}, {100 * np.mean(d > 1e-3):.1f}% of the "
              f"pixels differ ({modes[0]} vs {modes[1]})")
    return a, b


def plot_eps(geo, num, theta=0.0, z=None, vertical=False, component=0, inv=None,
             mode=None):
    """ε seen by E_x, E_y or E_z (component 0, 1, 2) on the horizontal plane of pixels
    at height z above the base (default mid-height), or with vertical = True on the
    vertical plane through the middle of the cell along x (from 3 pixels below the base
    to 3 above the top). inv: array of eps_array (computed otherwise, for num["eps"] or
    mode)."""
    import matplotlib.pyplot as plt
    geo = fdtdx_geometry(geo, num)
    g = grid(geo, num)
    inv = eps_array(geo, num, theta, mode) if inv is None else inv
    eps = 1 / _component(inv, component)
    sx, sy, _ = g["size"]
    dx = g["dx"]
    if vertical:
        k0, k1 = g["k_base"] - 3, g["k_base"] + g["nz_pil"] + 3
        img = eps[:, g["Ny"] // 2, k0:k1]
        extent = (0, sx, (k0 - g["k_base"]) * dx, (k1 - g["k_base"]) * dx)
    else:
        z = geo["h"] / 2 if z is None else z
        k = g["k_base"] + int(z / dx)
        img, extent = eps[:, :, k], (0, sx, 0, sy)
    w, h = extent[1] - extent[0], extent[3] - extent[2]
    fig, ax = plt.subplots(figsize=(5, 5 * h / w + 0.5))
    im = ax.imshow(img.T, origin="lower", extent=extent, aspect="equal")
    fig.colorbar(im, ax=ax, label="ε")
    where = "vertical plane" if vertical else f"z = {1e3 * z:.0f} nm"
    name = ("Ex", "Ey", "Ez")[component]
    ax.set_title(f"ε for {name}, {where}, θ = {np.rad2deg(theta):g}°")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("z (µm)" if vertical else "y (µm)")
    fig.tight_layout()
    return fig


def fill_fraction(geo, num, theta, delta, s=4):
    """Fill fraction of the pillars of a section of shrinkage delta, rotated by theta
    (radians), on the FDTDX pixels of the cell (Nx × Ny, pixel i centered at
    (i + 1/2)·dx), counted on s × s sub-samples of the exact ellipses (positions scaled
    to the FDTDX period, see grid). Overlapping pillars are counted once."""
    g = grid(geo, num)
    nx, ny, dx = g["Nx"], g["Ny"], g["dx"]
    sx, sy, _ = g["size"]
    xs = (np.arange(nx * s) + 0.5) * dx / s
    ys = (np.arange(ny * s) + 0.5) * dx / s
    inside = np.zeros((nx * s, ny * s), dtype=bool)
    for x0, y0, Dx, Dy, t0 in geo["pillars"].tolist():
        ra, rb = (Dx - delta) / 2, (Dy - delta) / 2
        if ra <= 0 or rb <= 0:
            continue
        sn, cs = math.sin(t0 + theta), math.cos(t0 + theta)
        reach = max(ra, rb)
        for m in (-1, 0, 1):
            for n in (-1, 0, 1):
                xc, yc = x0 + m * sx, y0 * g["scale_y"] + n * sy
                i = slice(*np.searchsorted(xs, (xc - reach, xc + reach)))
                j = slice(*np.searchsorted(ys, (yc - reach, yc + reach)))
                xi, eta = xs[i, None] - xc, ys[None, j] - yc
                u, v = cs * xi + sn * eta, -sn * xi + cs * eta
                inside[i, j] |= (u / ra)**2 + (v / rb)**2 <= 1
    return inside.reshape(nx, s, ny, s).mean(axis=(1, 3))


def plot_sections(geo, num, theta=0.0, s=4):
    """Fill fraction of the bottom, middle and top sections (one section per pixel
    along z for the continuous profile), rotated by theta (radians), on the FDTDX pixels
    (fill_fraction)."""
    import matplotlib.pyplot as plt
    geo = fdtdx_geometry(geo, num)
    g = grid(geo, num)
    sx, sy, _ = g["size"]
    L = len(geo["shrink"])
    ks = sorted({0, (L - 1) // 2, L - 1})
    z = np.cumsum(geo["thickness"]) - geo["thickness"] / 2
    width = 3.2 * len(ks) * min(3.0, max(1.0, sx / sy)) + 1.0
    fig, axes = plt.subplots(1, len(ks), figsize=(width, 3.6), squeeze=False,
                             layout="constrained")
    for ax, k in zip(axes[0], ks):
        f = fill_fraction(geo, num, theta, geo["shrink"][k], s)
        im = ax.imshow(f.T, origin="lower", extent=(0, sx, 0, sy), vmin=0, vmax=1)
        ax.set_title(f"section {k + 1}/{L}, z = {1e3 * z[k]:.0f} nm")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
    fig.colorbar(im, ax=axes[0].tolist(), label="fill fraction", shrink=0.8)
    return fig


def plot_geometry(geo, num, theta=0.0, n_phi=96):
    """3D view of the pillars of the cell rotated by theta (radians), and the profiles
    of the first pillar (sections filled, continuous law dashed)."""
    import matplotlib.pyplot as plt
    geo = fdtdx_geometry(geo, num)
    thickness, shrink = geo["thickness"], geo["shrink"]
    edges = np.concatenate([[0.0], np.cumsum(thickness)])
    zz = np.repeat(edges, 2)[1:-1]
    dd = np.repeat(shrink, 2)
    phi = np.linspace(0.0, 2 * np.pi, n_phi)
    Lx, Ly = geo["cell"]
    corners = np.array([[0, 0], [Lx, 0], [Lx, Ly], [0, Ly], [0, 0]])
    fig = plt.figure(figsize=(13, 5))
    layout = fig.add_gridspec(1, 3, width_ratios=(2, 1, 1))
    ax3 = fig.add_subplot(layout[0], projection="3d")
    for x0, y0, Dx, Dy, t0 in geo["pillars"]:
        ra = np.maximum(Dx - dd, 0.0)[:, None] / 2
        rb = np.maximum(Dy - dd, 0.0)[:, None] / 2
        sn, cs = np.sin(t0 + theta), np.cos(t0 + theta)
        X = x0 + cs * ra * np.cos(phi) - sn * rb * np.sin(phi)
        Y = y0 + sn * ra * np.cos(phi) + cs * rb * np.sin(phi)
        Z = np.broadcast_to(zz[:, None], X.shape)
        ax3.plot_surface(X, Y, Z, color="steelblue", alpha=0.85, linewidth=0)
    ax3.plot(corners[:, 0], corners[:, 1], 0.0, color="gray")
    ax3.set_box_aspect((Lx, Ly, edges[-1]))
    ax3.set_xlabel("x (µm)")
    ax3.set_ylabel("y (µm)")
    ax3.set_zlabel("z (µm)")
    profile = "continuous profile" if geo["continuous"] else f"{len(thickness)} sections"
    fig.suptitle(f"{profile}, θ = {np.rad2deg(theta):g}°")
    Dx, Dy = geo["pillars"][0, 2], geo["pillars"][0, 3]
    z_fine = np.linspace(0.0, edges[-1], 1000)
    w_max = 0.6 * max(Dx, Dy) - 0.5 * min(shrink.min(), 0.0)
    for i, (D, name) in enumerate(((Dx, "Dx"), (Dy, "Dy"))):
        ax = fig.add_subplot(layout[1 + i])
        w = np.maximum(D - dd, 0.0) / 2
        ax.fill_betweenx(zz, -w, w, color="steelblue", alpha=0.6, label="sections")
        if geo["alpha"] is not None:
            wf = np.maximum(D - shrink_law(geo, z_fine), 0.0) / 2
            ax.plot(wf, z_fine, "k--", lw=1, label="continuous")
            ax.plot(-wf, z_fine, "k--", lw=1)
        ax.set_xlim(-w_max, w_max)
        ax.set_xlabel(f"along {name} (µm)")
        ax.set_ylabel("z (µm)")
        ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------
# Analysis (same as pillars_meep.py)
# ---------------------------------------------------------------------------------------


def _num(x):
    return np.asarray(x).ravel()[0].item()


def rotate_jones(T0, thetas):
    """Jones matrix of the whole element rotated by θ: Rot(θ)·T0·Rot(-θ), for every θ."""
    c, s = np.cos(thetas), np.sin(thetas)
    rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    return rot @ T0 @ np.swapaxes(rot, -1, -2)


def retardance(T):
    """Retardance φx - φy at the first angle, in units of π."""
    return np.angle(T[0, 0, 0] / T[0, 1, 1]) / np.pi


ANGLE_KEYS = {"thetas", "T", "R", "T_tot", "R_tot", "T_cells", "T_field", "t_run",
              "meep_time", "sim_time", "steps", "dft_change", "niter", "solved"}


def at_angles(res, thetas, atol=1e-9):
    """Copy of a result set restricted to the given angles (radians)."""
    own = np.asarray(res["thetas"], dtype=float).ravel()
    idx = []
    for t in np.atleast_1d(thetas):
        k = np.flatnonzero(np.isclose(own, t, rtol=0, atol=atol))
        if len(k) == 0:
            raise ValueError(f"angle {np.rad2deg(t):g}° missing from the result set")
        idx.append(k[0])
    idx = np.array(idx)
    return {k: (np.asarray(v)[idx] if k in ANGLE_KEYS else v) for k, v in res.items()}


def align(t_a, t_b):
    """Least-squares constant c such that c·t_a ≈ t_b, and the remaining max error."""
    c = np.sum(np.conj(t_a) * t_b) / np.sum(np.abs(t_a)**2)
    return c, np.max(np.abs(c * t_a - t_b))


def summary(res, label="FDTDX"):
    """Energy checks, values at the first angle, rotated post against rotated element,
    and run times. Works on FDTDX, Meep, FMMAX and FluxOptics result sets."""
    T, R = res["T"], res["R"]
    energy_all = np.max(np.abs(res["T_tot"] + res["R_tot"] - 1))
    energy_0 = np.max(np.abs(np.sum(np.abs(T)**2 + np.abs(R)**2, axis=1) - 1))
    T0 = T[0]
    print(f"{label}: max|R+T-1| = {energy_all:.1e} (all orders), {energy_0:.1e} "
          f"(order 0)")
    print(f"  θ = 0: |tx|² = {abs(T0[0, 0])**2:.4f}, |ty|² = {abs(T0[1, 1])**2:.4f}, "
          f"Δ = {retardance(T):.4f}π, |Tyx| = {abs(T0[1, 0]):.1e}")
    if len(res["thetas"]) > 1:
        dev = np.max(np.abs(T - rotate_jones(T0, res["thetas"])))
        print(f"  rotated post vs rotated element: max|ΔT| = {dev:.2e}")
    if "t_run" in res and "grid" in res:
        nx, ny, nz = (int(x) for x in res["grid"])
        t_run = res["t_run"]
        extra = ""
        if "steps" in res:
            extra = (f", {int(res['steps'].min())} to {int(res['steps'].max())} time "
                     f"steps")
        if "dft_change" in res:
            extra += f", final DFT change up to {np.max(res['dft_change']):.1e}"
        if "t_compile" in res and "device" in res:
            extra += (f", compilation {_num(res['t_compile']):.1f} s, ε "
                      f"{_num(res.get('t_eps', 0.0)):.1f} s, {res['device']}")
        print(f"  grid {nx} × {ny} × {nz} ({_num(res['resolution']):.2f} px/µm): "
              f"{_num(res['t_solve']):.1f} s (reference {_num(res['t_ref']):.1f} s, "
              f"runs {t_run.min():.1f} to {t_run.max():.1f} s{extra})")


def compare(res, ref, labels=("FDTDX", "FMMAX")):
    """Aligned error per incident polarization; the conjugated fit detects a sign
    convention. The angles of res must be among those of ref."""
    a, b = labels
    ref = at_angles(ref, res["thetas"])
    for j, pol in enumerate("xy"):
        t_a, t_b = res["T"][:, :, j], ref["T"][:, :, j]
        c, err = align(t_a, t_b)
        _, err_conj = align(np.conj(t_a), t_b)
        print(f"{pol} input: c = {abs(c):.4f}·exp({np.angle(c) / np.pi:.4f}π i), "
              f"max|c·T_{a} - T_{b}| = {err:.2e} (conjugated: {err_conj:.2e})")
    print(f"Δ: {a} {retardance(res['T']):.4f}π, {b} {retardance(ref['T']):.4f}π")
    extra = (f" (+ {_num(ref['t_compile']):.1f} s compilation)"
             if _num(ref.get("t_compile", 0.0)) else "")
    print(f"time: {a} {_num(res['t_solve']):.1f} s, {b} {_num(ref['t_solve']):.1f} s"
          f"{extra}")


def compare_runs(a, b, label_a, label_b):
    """Two runs of the same structure (e.g. two eps modes)."""
    print(f"{label_a} vs {label_b}: max|ΔT| = {np.max(np.abs(a['T'] - b['T'])):.2e}, "
          f"max|ΔR| = {np.max(np.abs(a['R'] - b['R'])):.2e}")
    for res, label in ((a, label_a), (b, label_b)):
        print(f"  {label}: Δ = {retardance(res['T']):.4f}π, "
              f"{_num(res['t_solve']):.1f} s")


def phase_2pi(t):
    """Phase in units of 2π, unwrapped along the scan."""
    return np.unwrap(np.angle(t)) / (2 * np.pi)


def plot_comparison(res, ref, geo, num, labels=("FDTDX", "FMMAX"), min_power=1e-5,
                    aligned=True, rel_power=0.0):
    """ref (lines) against res (markers), x-polarized input: |T|² and arg T (units of
    2π) of Txx and Tyx (see pillars_meep.py). geo and num are those of res (title).

    Phases are drawn where |T|² exceeds min_power and rel_power times the largest |T|²
    of the same entry. Where an entry passes through zero (Tyx at 0° and 90°), its phase
    jumps by about π, upward or downward depending on the last digits: rel_power = 1e-3
    hides these points, so that two codes give the same branches. The markers are put on
    the branch of the line point by point."""
    import matplotlib.pyplot as plt
    geo = fdtdx_geometry(geo, num)
    deg_ref, deg_res = np.rad2deg(ref["thetas"]), np.rad2deg(res["thetas"])
    c = (align(res["T"][:, :, 0], at_angles(ref, res["thetas"])["T"][:, :, 0])[0]
         if aligned else 1.0)
    label_res, label_ref = labels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    for i, name, color in ((0, "xx", "steelblue"), (1, "yx", "firebrick")):
        t_ref, t_res = ref["T"][:, i, 0], c * res["T"][:, i, 0]
        ax1.plot(deg_ref, np.abs(t_ref)**2, "-", color=color, lw=2,
                 label=f"T{name} {label_ref}")
        ax1.plot(deg_res, np.abs(t_res)**2, "o", color=color, label=f"T{name} {label_res}")
        p_ref, p_res = np.abs(t_ref)**2, np.abs(t_res)**2
        m_ref = p_ref > max(min_power, rel_power * p_ref.max())
        m_res = p_res > max(min_power, rel_power * p_res.max())
        if m_ref.any():
            phi_ref = phase_2pi(t_ref[m_ref])
            ax2.plot(deg_ref[m_ref], phi_ref, "-", color=color, lw=2)
        if m_res.any():
            phi_res = phase_2pi(t_res[m_res])
            if m_ref.any():
                phi_res -= np.round(phi_res - np.interp(deg_res[m_res], deg_ref[m_ref],
                                                        phi_ref))
            ax2.plot(deg_res[m_res], phi_res, "o", color=color)
    ax1.set_ylabel("Power |T|²")
    ax1.set_ylim(0, 1.05)
    ax2.set_ylabel("Phase arg T (2π)")
    for ax in (ax1, ax2):
        ax.set_xlabel("θ (degrees)")
        ax.set_xlim(0, max(deg_ref.max(), deg_res.max()))
    fig.legend(*ax1.get_legend_handles_labels(), loc="lower center", ncol=4,
               frameon=False, fontsize=9)
    nm = lambda x: round(1e3 * x)
    mx, my = geo["copies"]
    copies = "" if (mx, my) == (1, 1) else (f"{mx} × {my} copies"
                                             + (" (modified)" if geo["modified"] else "")
                                             + ", ")
    profile = ("continuous profile" if geo["continuous"]
               else f"{len(geo['thickness'])} sections")
    g = grid(geo, num)
    fig.suptitle(f"{copies}{nm(geo['Dx'])} × {nm(geo['Dy'])} nm base, "
                 f"h = {nm(geo['h'])} nm, {profile}, λ = {nm(geo['lam'])} nm, FDTDX grid "
                 f"{g['Nx']} × {g['Ny']} × {g['Nz']}, eps {option(num, 'eps')}",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def cell_means(a, copies):
    """Mean over each copy of a supercell of a field given by its orders a (Nx × Ny, FFT
    layout, order (0, 0) = mean over the whole cell), as an mx × my array."""
    mx, my = copies
    field = np.fft.ifft2(a) * a.size
    nx, ny = field.shape
    return field.reshape(mx, nx // mx, my, ny // my).mean(axis=(1, 3))


def pupil(a, geo, na):
    """Imaging pupil: zeroes the orders of a whose transverse wave vector exceeds
    na·2π/λ (na = inf keeps everything)."""
    nx, ny = a.shape
    Lx, Ly = geo["cell"]
    kx = 2 * np.pi / Lx * np.fft.fftfreq(nx, 1 / nx)[:, None]
    ky = 2 * np.pi / Ly * np.fft.fftfreq(ny, 1 / ny)[None, :]
    return np.where(kx**2 + ky**2 > (na * 2 * np.pi / geo["lam"])**2, 0, a)


def local_jones(res, geo, angles, na=np.inf):
    """Local Jones matrices of the copies of a supercell, from the first angle of a run
    (see pillars_meep.py)."""
    mx, my = geo["copies"]
    T = np.zeros((mx * my, 2, 2), complex)
    for col in range(2):
        for row in range(2):
            if np.isinf(na):
                cells = res["T_cells"][0, :, :, row, col]
            else:
                cells = cell_means(pupil(res["T_field"][0, :, :, row, col], geo, na),
                                   geo["copies"])
            T[:, row, col] = cells.T.ravel()
    return dict(thetas=np.asarray(angles), T=T)


def order_efficiencies(ax, ay, geo):
    """Propagating orders of a transmitted field (Nx × Ny, FFT layout, normalized like
    t): wave vectors and diffraction efficiencies, Ez from transversality."""
    nx, ny = ax.shape
    Lx, Ly = geo["cell"]
    k_out = 2 * np.pi / geo["lam"] * np.real(geo["n_air"])
    kx, ky = np.meshgrid(2 * np.pi / Lx * np.fft.fftfreq(nx, 1 / nx),
                         2 * np.pi / Ly * np.fft.fftfreq(ny, 1 / ny), indexing="ij")
    kz2 = k_out**2 - kx**2 - ky**2
    m = kz2 > 0
    kz = np.sqrt(kz2[m])
    az = -(kx[m] * ax[m] + ky[m] * ay[m]) / kz
    eff = kz / k_out * (np.abs(ax[m])**2 + np.abs(ay[m])**2 + np.abs(az)**2)
    return dict(kx=kx[m], ky=ky[m], eff=eff)


def copy_orders(values, copies, nx, ny):
    """Orders of a field uniform over each copy of a supercell, on an nx × ny grid."""
    mx, my = copies
    px, py = nx // mx, ny // my
    a = np.repeat(np.repeat(np.reshape(values, (my, mx)).T, px, axis=0), py, axis=1)
    return np.fft.fft2(a) / a.size


def far_field(res, geo, res_periodic, input=(1, 0)):
    """Diffraction efficiencies of a supercell against the locally periodic
    approximation (see pillars_meep.py). Returns (full, lpa)."""
    field = res["T_field"][0]
    nx, ny = field.shape[:2]
    e = np.asarray(input, dtype=complex) / np.linalg.norm(input)
    ax = field[:, :, 0, 0] * e[0] + field[:, :, 0, 1] * e[1]
    ay = field[:, :, 1, 0] * e[0] + field[:, :, 1, 1] * e[1]
    Tp = res_periodic["T"]
    lpa_x = copy_orders(Tp[:, 0, 0] * e[0] + Tp[:, 0, 1] * e[1], geo["copies"], nx, ny)
    lpa_y = copy_orders(Tp[:, 1, 0] * e[0] + Tp[:, 1, 1] * e[1], geo["copies"], nx, ny)
    return order_efficiencies(ax, ay, geo), order_efficiencies(lpa_x, lpa_y, geo)


def fitted_jones(res, geo, angles, prior=None, na=None, rtol=1e-8, reg=0.0):
    """Effective local Jones matrices of the copies of a supercell, fitted to the
    propagating orders of the full simulation: port of fitted_jones of
    pillars_fluxoptics.jl, same equations (first angle of res, a run of solve_all on the
    supercell geo).

    The Jones matrices T_k, uniform over each copy k, whose transmitted field best
    reproduces the orders of transverse wave vector below na·2π/λ (na = n_air by
    default: all the propagating ones), in the norm of the transmitted power (Ez
    included, as in order_efficiencies). Components invisible from the far field
    (singular values below rtol times the largest one) are taken from prior (solve_all
    on the single cell at the angles of the copies), or set to zero without prior.
    reg > 0 adds a Tikhonov term μ²‖T - prior‖², μ = reg times the largest singular
    value: the components seen with a singular value s are damped toward the prior by
    s²/(s² + μ²), which keeps errors of the data from being amplified by 1/s in the
    poorly seen ones (reg = 0: the fit of pillars_fluxoptics.jl).

    The wave vectors use the period of the FDTDX cell (res["cell"], y period rounded to
    the grid), and the orders of T_field refer to the pixel centers, as in FluxOptics
    (jones_columns). Returns the format of local_jones, plus "residual" (fraction of the
    propagating power that no pixelated model produces, per input polarization),
    "invisible" (number of undetermined components) and "cond" (condition number of the
    fit over the determined ones)."""
    field = res["T_field"]
    nx, ny = field.shape[1], field.shape[2]
    mx, my = geo["copies"]
    n = mx * my
    Lx, Ly = (float(x) for x in np.ravel(res.get("cell", geo["cell"])))
    na = np.real(geo["n_air"]) if na is None else na
    k_out = 2 * np.pi / geo["lam"] * np.real(geo["n_air"])
    k_cut = min(na * 2 * np.pi / geo["lam"], k_out)
    # Orders kept: grid indices and wave vectors (FFT layout)
    p = np.fft.fftfreq(nx, 1 / nx)[:, None]
    q = np.fft.fftfreq(ny, 1 / ny)[None, :]
    kx_all = np.broadcast_to(2 * np.pi / Lx * p, (nx, ny))
    ky_all = np.broadcast_to(2 * np.pi / Ly * q, (nx, ny))
    keep = kx_all**2 + ky_all**2 < k_cut**2
    kxs, kys = kx_all[keep], ky_all[keep]
    kzs = np.sqrt(k_out**2 - kxs**2 - kys**2)
    no = len(kxs)
    # C[o, k]: order o of the field equal to 1 over copy k and 0 elsewhere
    C = np.zeros((no, n), complex)
    for k in range(n):
        unit = np.zeros(n)
        unit[k] = 1.0
        C[:, k] = copy_orders(unit, (mx, my), nx, ny)[keep]
    # Power norm: order o carries kz/k·(|ax|² + |ay|² + |az|²), az = -(kx·ax + ky·ay)/kz.
    # Unknowns: Ex then Ey transmission of the copies, for one input polarization.
    w = np.sqrt(kzs / k_out)[:, None]
    A = np.zeros((3 * no, 2 * n), complex)
    A[:no, :n] = w * C
    A[no:2 * no, n:] = w * C
    A[2 * no:, :n] = -(w * (kxs / kzs)[:, None]) * C
    A[2 * no:, n:] = -(w * (kys / kzs)[:, None]) * C
    # Minimum-norm least squares by truncated SVD: the invisible components keep the
    # value of the prior
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    visible = s > rtol * s[0]
    mu = reg * s[0]
    inv_s = np.where(visible, s / (s**2 + mu**2), 0.0)
    T = np.zeros((n, 2, 2), complex)
    residual = np.zeros(2)
    wv = w[:, 0]
    for col in range(2):
        ax, ay = field[0, :, :, 0, col][keep], field[0, :, :, 1, col][keep]
        b = np.concatenate([wv * ax, wv * ay, -(wv / kzs) * (kxs * ax + kys * ay)])
        u0 = np.zeros(2 * n, complex)
        if prior is not None:
            u0 = np.concatenate([prior["T"][:, 0, col], prior["T"][:, 1, col]])
        u = u0 + Vh.conj().T @ (inv_s * (U.conj().T @ (b - A @ u0)))
        T[:, 0, col], T[:, 1, col] = u[:n], u[n:]
        residual[col] = np.linalg.norm(A @ u - b)**2 / np.linalg.norm(b)**2
    invisible = int(np.count_nonzero(~visible))
    last = np.flatnonzero(visible)[-1]
    origin = "set to zero" if prior is None else "taken from the periodic cells"
    print(f"fit over {no} propagating orders, {n} copies, condition number "
          f"{s[0] / s[last]:.1f}")
    print(f"invisible components: {invisible} ({origin})")
    print(f"power not explained by a pixelated model: x input {100 * residual[0]:.2f}%, "
          f"y input {100 * residual[1]:.2f}%")
    return dict(thetas=np.asarray(angles), T=T, residual=residual, invisible=invisible,
                cond=s[0] / s[last])


def plot_far_field(ff, geo, min_eff=1e-5, n_print=6):
    """Diffraction efficiencies of far_field in k-space and their comparison."""
    import matplotlib.pyplot as plt
    full, lpa = ff
    k_out = 2 * np.pi / geo["lam"] * np.real(geo["n_air"])
    print(f"total transmission: full {full['eff'].sum():.4f}, locally periodic "
          f"{lpa['eff'].sum():.4f}")
    print("   kx (µm⁻¹)  ky (µm⁻¹)    full     locally periodic")
    for k in np.argsort(full["eff"])[::-1][:n_print]:
        print(f"  {full['kx'][k]:9.3f}  {full['ky'][k]:9.3f}  {full['eff'][k]:8.4f}  "
              f"{lpa['eff'][k]:8.4f}")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    phi = np.linspace(0, 2 * np.pi, 200)
    for ax, o, name in ((axes[0], full, "full simulation"),
                        (axes[1], lpa, "locally periodic")):
        ax.plot(k_out * np.cos(phi), k_out * np.sin(phi), "--", color="gray")
        sc = ax.scatter(o["kx"], o["ky"], c=np.log10(np.maximum(o["eff"], min_eff)),
                        vmin=np.log10(min_eff), vmax=0, cmap="viridis", s=25)
        ax.set_aspect("equal")
        ax.set_xlabel("kx (µm⁻¹)")
        ax.set_ylabel("ky (µm⁻¹)")
        ax.set_title(f"{name}: total {o['eff'].sum():.3f}")
    fig.colorbar(sc, ax=axes[:2], label="log₁₀ efficiency")
    ax = axes[2]
    ax.loglog(np.maximum(full["eff"], min_eff), np.maximum(lpa["eff"], min_eff), "o",
              color="steelblue", ms=4)
    ax.loglog([min_eff, 1], [min_eff, 1], "--", color="gray")
    ax.set_xlabel("full simulation")
    ax.set_ylabel("locally periodic")
    ax.set_title("efficiency per order")
    ax.set_aspect("equal")
    return fig