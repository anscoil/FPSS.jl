"""MSTM against the Mie theory (miepython) for a single sphere: the scattered field on the
planes z_in and z_out of the comparison of the tomography examples, an independent check
of their reference.

Parameters (run_reference): phantom (name in tomography/phantoms.toml, a single sphere),
W (µm), N (points per side of the planes, the pixels of the window).
Results (npz): R_mstm, R_mie on z_in, T_mstm, T_mie on z_out, the scattered field
(total minus incident) for the incident polarization x, (component, x, y), over the
phase of the incident wave on its plane, and dR, dT, the relative differences
|E_mstm - E_mie| / |E_mie| over the three components.

miepython is called with the vacuum wavelength, the absolute index of the sphere and the
index of the medium. Its time convention is detected from its incident wave, which must
be exp(+i·k·z) in the convention exp(-iωt) of MSTM, and its fields are conjugated if
needed.
"""
import sys
import time
from pathlib import Path

import miepython
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import cli, save  # noqa: E402
from tomo_mstm import incident, load_phantom, plane_fields  # noqa: E402


def mie_scattered(ph, s, X, Y, z):
    """Scattered field of miepython on the points (X, Y) of the plane z, (component, ...),
    in the convention of MSTM."""
    def field(include_incident):
        return np.asarray(miepython.e_near_cartesian(
            ph.lambda0, 2 * s.radius, s.n, ph.n_medium, X, Y, np.full_like(X, z),
            include_incident=include_incident))
    scattered = field(False)
    inc = field(True)[0] - scattered[0]           # incident Ex
    expected = incident(ph, z, X, 0.0)            # exp(i·k·z) of MSTM
    same = np.linalg.norm(inc - expected)
    conj = np.linalg.norm(np.conj(inc) - expected)
    if min(same, conj) > 1e-6 * np.linalg.norm(expected):
        sys.exit("miepython: incident wave neither exp(ikz) nor its conjugate")
    return scattered if same < conj else np.conj(scattered)


def main():
    params, output = cli()
    ph = load_phantom(params["phantom"])
    if len(ph.spheres) != 1 or np.linalg.norm(ph.spheres[0].center) > 0:
        sys.exit(f"{ph.name}: a single sphere at the origin is expected")
    s = ph.spheres[0]
    W, N = float(params["W"]), int(params["N"])
    print(f"MSTM against miepython: {ph.name}, r = {s.radius:g} µm, n = {s.n:g}, "
          f"W = {W:g} µm, N = {N}", flush=True)
    t0 = time.perf_counter()
    out = {}
    for key, z in (("R", -(ph.radius + ph.margin)), ("T", ph.radius + ph.margin)):
        E, inc = plane_fields(ph, z, W, N, 0.0)   # (pol, component, x, y), total
        S_mstm = E[0] - np.array([1.0, 0.0, 0.0])[:, None, None] * inc
        S_mstm = S_mstm / inc
        x = (np.arange(N) - N // 2) * (W / N)
        X, Y = np.meshgrid(x, x, indexing="ij")
        S_mie = mie_scattered(ph, s, X, Y, z) / inc
        d = np.linalg.norm(S_mstm - S_mie) / np.linalg.norm(S_mie)
        print(f"  {key}: |MSTM - Mie| / |Mie| = {d:.2e}, largest |scattered| "
              f"{np.abs(S_mie).max():.3e}", flush=True)
        out[f"{key}_mstm"] = S_mstm.astype(np.complex128)
        out[f"{key}_mie"] = S_mie.astype(np.complex128)
        out[f"d{key}"] = d
    print(f"done in {time.perf_counter() - t0:.1f} s", flush=True)
    save(output, **out)


if __name__ == "__main__":
    main()
