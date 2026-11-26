"""Check of the Python environment (00_setup): versions of the reference codes, and the
reflection of a homogeneous slab by FMMAX at normal incidence over a range of
wavelengths, which the notebook compares with FPSS and the Airy formula.

Parameters: device ("cpu" or "gpu"), wavelengths (µm), n_in, n_slab, n_out, thickness."""
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import cli, save, select_jax_device  # noqa: E402

params, output = cli()
select_jax_device(params.get("device", "cpu"))

import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import fmmax  # noqa: E402

print(f"python {sys.version.split()[0]}")
for name in ("numpy", "matplotlib", "jax", "jaxlib", "fmmax", "fdtdx", "miepython"):
    try:
        __import__(name)
        print(f"{name} {version(name)}")
    except ImportError as e:
        sys.exit(f"{name} cannot be imported: {e}")
print(f"JAX devices: {jax.devices()}", flush=True)

# One Fourier order: the slab is a stack of homogeneous layers. The first half of an FMMAX
# amplitude vector carries Ey (TE), the second half Ex (TM): one incident wave of each.
lattice = fmmax.LatticeVectors(u=jnp.array([1.0, 0.0]), v=jnp.array([0.0, 1.0]))
expansion = fmmax.Expansion(basis_coefficients=np.zeros((1, 2), dtype=int))
flux = fmmax.fields.amplitude_poynting_flux
a_in = jnp.eye(2, dtype=complex)


def layer(lam, n):
    return fmmax.eigensolve_isotropic_media(
        wavelength=jnp.asarray(lam), in_plane_wavevector=jnp.zeros(2),
        primitive_lattice_vectors=lattice, permittivity=jnp.full((1, 1), n**2 + 0j),
        expansion=expansion, formulation=fmmax.Formulation.FFT)


def slab(lam):
    r_in, r_slab, r_out = (layer(lam, params[k]) for k in ("n_in", "n_slab", "n_out"))
    S = fmmax.stack_s_matrix([r_in, r_slab, r_out],
                             [jnp.zeros(()), jnp.asarray(params["thickness"]), jnp.zeros(())])
    b = S.s21 @ a_in
    a = S.s11 @ a_in
    f_inc, _ = flux(a_in, jnp.zeros_like(a_in), r_in)
    _, f_ref = flux(jnp.zeros_like(b), b, r_in)
    f_tr, _ = flux(a, jnp.zeros_like(a), r_out)
    P = jnp.sum(f_inc, axis=-2).real
    return -jnp.sum(f_ref, axis=-2).real / P, jnp.sum(f_tr, axis=-2).real / P


lams = np.asarray(params["wavelengths"], dtype=float)
R, T = (np.array(x) for x in zip(*(slab(lam) for lam in lams)))
save(output, wavelengths=lams, R_TE=R[:, 0], R_TM=R[:, 1], T_TE=T[:, 0], T_TM=T[:, 1])
