"""FMMAX reference of the pillar unit cells (examples/pillars): zero-order Jones matrices
of an elliptical pillar in a square cell, rotated by θ, at normal incidence from the
substrate.

Parameters (run_reference): structure (a, Dx, Dy, h, n_post, n_sub, n_air, lam: the table
of pillars/pillars.toml), scallop (null for a straight pillar, or depth, period, offset of
the Bosch scallops), thetas_deg, num_terms (Fourier terms per cell), layers (staircase of
the scalloped profile; 1 for a straight pillar), n_grid (samples of ε per side), batch
(angles solved together), cores (logical CPUs to which the process is pinned, Linux only;
null: no pinning), device.
Results (npz): thetas (rad), T[k, out, in] and R (power-normalized Jones matrices: |T_ij|²
is a fraction of the incident power), T_tot and R_tot (power over all orders, per input),
num_terms (actual count), n_distinct (layers eigensolved), t_compile, t_solve.

Port of pillars_fmmax.py, straight_fmmax.py and scallop_fmmax.py of the paper. The
scalloped profile is a staircase of L layers, each at the profile of its mid-height; with
L a multiple of the number of scallops, the layers repeat from scallop to scallop, so
that only the distinct ones are eigensolved and the scallops are chained by Redheffer
star products, the best case of a modal method for this profile. Formulation
JONES_DIRECT_FOURIER. Reference planes: the substrate side of the pillar for R, its air
side for T.
"""
import dataclasses
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import cli, save, select_jax_device  # noqa: E402

params, output = cli()
cores = params.get("cores")
if cores and hasattr(os, "sched_setaffinity"):
    # XLA spreads over every hardware thread otherwise, and runs slower on the logical
    # cores of hyperthreading
    os.sched_setaffinity(0, range(int(cores)))
select_jax_device(params.get("device", "cpu"))

import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import fmmax  # noqa: E402

s = params["structure"]
scallop = params.get("scallop")
a, h = s["a"], s["h"]
L = int(params.get("layers", 1))


def scallop_indent(z, period, depth, offset=0.0):
    """Indentation of the sidewall at height z: circular arcs of sagitta `depth` between
    cusps at offset + k·period (examples/pillars/pillars.jl)."""
    u = np.mod(z - offset, period) - period / 2
    R = (period**2 / 4 + depth**2) / (2 * depth)
    return np.sqrt(R**2 - u**2) - (R - depth)


# Layers: thickness and shrinkage of both diameters, from the substrate
z = (np.arange(L) + 0.5) * h / L
if scallop is None:
    assert L == 1, "a straight pillar is a single layer"
    shrink, n_rep = np.zeros(1), 1
else:
    shrink = 2 * scallop_indent(z, scallop["period"], scallop["depth"],
                                scallop.get("offset", 0.0))
    n_rep = round(h / scallop["period"])
    assert abs(h / scallop["period"] - n_rep) < 1e-9 and \
        abs(scallop.get("offset", 0.0)) < 1e-12, "whole scallops from z = 0"
distinct, index = np.unique(np.round(shrink, 12), return_inverse=True)
index = index.ravel()
q = L // n_rep    # layers per scallop
assert q * n_rep == L and np.all(index == np.tile(index[:q], n_rep)), \
    "the layers do not repeat from scallop to scallop: L must be a multiple of the scallops"

lat = fmmax.LatticeVectors(u=jnp.array([a, 0.0]), v=jnp.array([0.0, a]))
expansion = fmmax.generate_expansion(lat, approximate_num_terms=int(params["num_terms"]))
nt = expansion.num_terms
i0 = int(np.flatnonzero(np.all(expansion.basis_coefficients == 0, axis=1))[0])
real = jnp.result_type(float)
n_grid = int(params.get("n_grid", 1000))


def eig(**kw):
    return fmmax.eigensolve_isotropic_media(
        wavelength=jnp.asarray(s["lam"], dtype=real), in_plane_wavevector=jnp.zeros(2),
        primitive_lattice_vectors=lat, expansion=expansion, **kw)


r_in = eig(permittivity=jnp.full((1, 1), s["n_sub"]**2 + 0j),
           formulation=fmmax.Formulation.FFT)
r_out = eig(permittivity=jnp.full((1, 1), s["n_air"]**2 + 0j),
            formulation=fmmax.Formulation.FFT)
cplx = r_in.eigenvalues.dtype
# Two incident plane waves in the order (0, 0), one per polarization; their actual
# polarization is read from the fields, whatever the amplitude basis of FMMAX
a_in = jnp.zeros((2 * nt, 2), dtype=cplx).at[i0, 0].set(1.0).at[nt + i0, 1].set(1.0)
zero = jnp.zeros_like(a_in)
flux = fmmax.amplitude_poynting_flux


def e_order0(forward, backward, layer):
    """Zero-order (Ex, Ey) as a 2×2 matrix: rows Ex, Ey; one column per wave."""
    (ex, ey, _), _ = fmmax.fields_from_wave_amplitudes(forward, backward, layer)
    return jnp.stack([ex[i0], ey[i0]])


# The arrays are passed to the compiled function as arguments, never captured: captured
# arrays become constants, which XLA folds at compile time (a minute for 400 terms)
consts = dict(
    r_in=r_in, r_out=r_out, a_in=a_in,
    E_in_inv=jnp.linalg.inv(e_order0(a_in, zero, r_in)),
    P_inc=jnp.sum(flux(a_in, zero, r_in)[0], axis=-2).real,
    xy=fmmax.unit_cell_coordinates(lat, (n_grid, n_grid)),
    distinct=jnp.asarray(distinct, dtype=real),
    index=jnp.asarray(index[:q], dtype=jnp.int32))
t_norm = np.sqrt(s["n_air"] / s["n_sub"])
eps_post, eps_air = s["n_post"]**2, s["n_air"]**2
dz = h / L


def pillar_mask(x, y, theta, delta):
    """The pillar at the center of the cell, diameters shrunk by delta, rotated by theta,
    and its periodic images in the 3 × 3 neighborhood."""
    inside = jnp.zeros(x.shape, dtype=bool)
    sn, cs = jnp.sin(theta), jnp.cos(theta)
    ra, rb = (s["Dx"] - delta) / 2, (s["Dy"] - delta) / 2
    for m in (-1, 0, 1):
        for n in (-1, 0, 1):
            xi, eta = x - a / 2 - m * a, y - a / 2 - n * a
            xr, yr = cs * xi + sn * eta, -sn * xi + cs * eta
            inside |= (ra > 0) & (rb > 0) & ((xr / ra)**2 + (yr / rb)**2 <= 1)
    return inside


def layer(c, theta, delta):
    eps = jnp.where(pillar_mask(*c["xy"], theta, delta), eps_post, eps_air).astype(cplx)
    r = eig(permittivity=eps, formulation=fmmax.Formulation.JONES_DIRECT_FOURIER)
    return dataclasses.replace(r, tangent_vector_field=None)


def solve(theta, c):
    layers = jax.lax.map(lambda d: layer(c, theta, d), c["distinct"])
    pick = lambda i: jax.tree_util.tree_map(lambda x: x[i], layers)  # noqa: E731
    t0 = jnp.zeros((), dtype=real)

    def append(S, i):
        return fmmax.append_layer(S, pick(i), dz), None

    idx = c["index"]
    S, _ = jax.lax.scan(append, fmmax.stack_s_matrix([c["r_in"], pick(idx[0])], [t0, dz]),
                        idx[1:])
    if n_rep > 1:
        # One scallop, starting in the last layer of the previous one (thickness 0)
        P, _ = jax.lax.scan(append, fmmax.stack_s_matrix([pick(idx[-1]), pick(idx[0])],
                                                         [t0, dz]), idx[1:])
        for _ in range(n_rep - 1):
            S = fmmax.redheffer_star_product(S, P)
    S = fmmax.append_layer(S, c["r_out"], t0)
    a_out, b_ref = S.s11 @ c["a_in"], S.s21 @ c["a_in"]
    none = jnp.zeros_like(c["a_in"])
    T = t_norm * e_order0(a_out, none, c["r_out"]) @ c["E_in_inv"]
    R = e_order0(none, b_ref, c["r_in"]) @ c["E_in_inv"]
    T_tot = jnp.sum(flux(a_out, none, c["r_out"])[0], axis=-2).real / c["P_inc"]
    R_tot = -jnp.sum(flux(none, b_ref, c["r_in"])[1], axis=-2).real / c["P_inc"]
    return T, R, T_tot, R_tot


thetas = np.deg2rad(np.asarray(params["thetas_deg"], dtype=float))
batch = max(1, min(int(params.get("batch", 2)), len(thetas)))


def solve_all(thetas, c):
    return jax.lax.map(lambda t: solve(t, c), thetas, batch_size=batch)


args = (jnp.asarray(thetas, dtype=real), consts)
t0 = time.perf_counter()
compiled = jax.jit(solve_all).lower(*args).compile()
t1 = time.perf_counter()
T, R, T_tot, R_tot = (np.asarray(x) for x in jax.block_until_ready(compiled(*args)))
t2 = time.perf_counter()
print(f"FMMAX: {nt} terms, {L} layers ({len(distinct)} eigensolved), {len(thetas)} "
      f"angles in {t2 - t1:.1f} s (+{t1 - t0:.1f} s of compilation)", flush=True)
save(output, thetas=thetas, T=T, R=R, T_tot=T_tot, R_tot=R_tot, num_terms=nt,
     n_distinct=len(distinct), t_compile=t1 - t0, t_solve=t2 - t1)
