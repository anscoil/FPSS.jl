"""FDTDX on the supercells of scalloped pillars (examples/supercells) and on their unit
cells: m × m copies of the cell of the pillar, copy k = j·m + i (0-based, x fastest)
turned by copy_angles_deg[k], at normal incidence from the substrate, with the code of
the paper (pillars_fdtdx.py) and the smoothed tensor at the Yee positions (symmetrized).
Port of supercell_fdtdx.py of the paper. One FDTD run per input polarization (and per
angle of thetas_deg, the rotation of the whole supercell: the unit cells at the angle set
are m = 1 at several angles), normalized by a run in the bare substrate. GPU.

Parameters (run_reference): structure and scallop (as pillar_fdtdx.py), m, copy_angles_deg
(m² angles), thetas_deg, Nx_cell (pixels per cell and per side), dft_tol (stop when the
DFT of the zero orders changes by less than this over one period), max_time_periods
(largest simulated time, in periods), dtype, device.
Results (npz): thetas, T[k, out, in], R, T_tot, R_tot, T_field[k, p, q, out, in] (all the
transmitted orders, FFT layout, normalized like T; supercells only), t_run[k, in] (time
of each run, compilation and reference runs excluded), t_solve, t_compile, t_ref,
steps, dft_change, grid, cell, gpu_peak_GB (peak GPU memory of the runs, from nvidia-smi;
NaN without it).
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GpuPeak, cli, save, select_jax_device  # noqa: E402

params, output = cli()
# Memory returned to the device after each run: the supercells nearly fill a 12 GB GPU
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
select_jax_device(params.get("device", "gpu"))
import pillars_fdtdx as pfd  # noqa: E402

s = params["structure"]
p = dict(cell="square", a=s["a"], Dx=s["Dx"], Dy=s["Dy"], h=s["h"], n_layers=1,
         alpha=0.0, n_post=s["n_post"], n_sub=s["n_sub"], n_air=s["n_air"], lam=s["lam"])
geo = pfd.geometry(pfd.params_reference(p))
sc = params["scallop"]


def indent(z):
    u = np.mod(np.asarray(z, dtype=float) - sc.get("offset", 0.0), sc["period"]) \
        - sc["period"] / 2
    R = (sc["period"]**2 / 4 + sc["depth"]**2) / (2 * sc["depth"])
    return np.sqrt(R**2 - u**2) - (R - sc["depth"])


geo["profile"] = lambda z: 2 * indent(z)
m = int(params["m"])
if m > 1:
    angles = np.deg2rad(np.asarray(params["copy_angles_deg"], dtype=float))

    def turn(i, j, k, row):
        return (*row[:4], row[4] + angles[j * m + i])
    geo = pfd.replicate(geo, m, m, modify=turn)
num = dict(Nx=m * int(params["Nx_cell"]), eps="custom", tensor="symmetric",
           continuous=True, dtype=params.get("dtype", "float32"),
           dft_tol=params.get("dft_tol", 1e-4),
           max_time=params.get("max_time_periods", 100) * s["lam"], verbosity=1)

thetas = np.deg2rad(np.asarray(params.get("thetas_deg", [0.0]), dtype=float))
with GpuPeak() as gpu:
    res = pfd.solve_all(thetas, geo, num)
pfd.summary(res)
print(f"GPU peak: {gpu.peak:.2f} GiB", flush=True)
keys = ("thetas", "T", "R", "T_tot", "R_tot", "t_run", "t_solve", "t_compile", "t_ref",
        "steps", "dft_change", "grid", "cell")
out = {k: res[k] for k in keys}
out["gpu_peak_GB"] = gpu.peak
if "T_field" in res:
    out["T_field"] = res["T_field"]
save(output, **out)
