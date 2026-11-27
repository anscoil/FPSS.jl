"""FMMAX reference of the resonant grating (examples/grating): reflectance and
transmittance in TE and TM at normal incidence, over a list of wavelengths.

Parameters (run_reference): structure (n1, n2, n3, h, period, fill: the table [structure]
of grating/grating.toml), wavelengths (µm), orders N (orders -N..N), nx_eps (samples of
ε over a period for its Fourier coefficients), device ("cpu" or "gpu").
Results (npz): lambdas, R_TE, T_TE, R_TM, T_TM.

Lamellar grating invariant along y, lines along y: orders (n, 0) only, so that the
problem is exactly one-dimensional. TE: E along the lines (y); TM: E across them (x).
The first half of an FMMAX amplitude vector carries Ey (TE), the second half Ex (TM): one
incident wave of each polarization, solved together. Formulation JONES_DIRECT_FOURIER
(Li's rules for the field normal to the walls), as in the paper (fano_fmmax.py).
"""
import functools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import cli, save, select_jax_device  # noqa: E402

params, output = cli()
select_jax_device(params.get("device", "cpu"))

import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import fmmax  # noqa: E402


def grating_eps(s, nx):
    """ε over one period, shape (nx, 1), groove (index n1) first, walls on sample edges."""
    n_groove = (1 - s["fill"]) * nx
    assert abs(n_groove - round(n_groove)) < 1e-9, "groove is not a whole number of samples"
    eps = np.full(nx, s["n2"] ** 2, dtype=complex)
    eps[: round(n_groove)] = s["n1"] ** 2
    return jnp.asarray(eps[:, None])


def make_solver(s, n_orders, nx_eps):
    period = s["period"]
    lattice = fmmax.LatticeVectors(u=jnp.array([period, 0.0]), v=jnp.array([0.0, period]))
    n = np.arange(-n_orders, n_orders + 1)
    expansion = fmmax.Expansion(basis_coefficients=np.stack([n, np.zeros_like(n)], axis=-1))
    nt = expansion.num_terms
    i0 = n_orders
    eps_grating = grating_eps(s, nx_eps)
    eps_in = jnp.full((1, 1), s["n1"] ** 2 + 0j)
    eps_out = jnp.full((1, 1), s["n3"] ** 2 + 0j)
    a_in = jnp.zeros((2 * nt, 2), dtype=complex).at[i0, 0].set(1.0).at[nt + i0, 1].set(1.0)
    flux = fmmax.fields.amplitude_poynting_flux

    def solve(lam):
        eig = functools.partial(
            fmmax.eigensolve_isotropic_media,
            wavelength=lam, in_plane_wavevector=jnp.zeros(2),
            primitive_lattice_vectors=lattice, expansion=expansion)
        r_in = eig(permittivity=eps_in, formulation=fmmax.Formulation.FFT)
        r_gr = eig(permittivity=eps_grating,
                   formulation=fmmax.Formulation.JONES_DIRECT_FOURIER)
        r_out = eig(permittivity=eps_out, formulation=fmmax.Formulation.FFT)
        S = fmmax.stack_s_matrix([r_in, r_gr, r_out],
                                 [jnp.zeros(()), jnp.asarray(s["h"]), jnp.zeros(())])
        b_refl = S.s21 @ a_in
        a_out = S.s11 @ a_in
        f_inc, _ = flux(a_in, jnp.zeros_like(a_in), r_in)
        _, f_ref = flux(jnp.zeros_like(b_refl), b_refl, r_in)
        f_tr, _ = flux(a_out, jnp.zeros_like(a_out), r_out)
        P_inc = jnp.sum(f_inc, axis=-2).real
        return -jnp.sum(f_ref, axis=-2).real / P_inc, jnp.sum(f_tr, axis=-2).real / P_inc

    return jax.jit(solve)


s = params["structure"]
lams = np.asarray(params["wavelengths"], dtype=float)
N = int(params["orders"])
solve = make_solver(s, N, int(params["nx_eps"]))
t0 = time.perf_counter()
solve(lams[0])[0].block_until_ready()
t_compile = time.perf_counter() - t0
# Memory grows with batch·N²: 64 wavelengths at a time for N = 40, fewer above
batch = max(1, int(64 * (40 / max(N, 40)) ** 2))
t0 = time.perf_counter()
R, T = (np.asarray(a) for a in jax.lax.map(solve, jnp.asarray(lams), batch_size=batch))
print(f"FMMAX, orders -{N}..{N}: {len(lams)} wavelengths in "
      f"{time.perf_counter() - t0:.1f} s (+{t_compile:.1f} s of compilation)", flush=True)
save(output, lambdas=lams, R_TE=R[:, 0], T_TE=T[:, 0], R_TM=R[:, 1], T_TM=T[:, 1])
