"""FDTDX reference of the pillar unit cells (examples/pillars): zero-order Jones matrices
of an elliptical pillar in a square cell, rotated by θ, at normal incidence from the
substrate, with the code of the paper (pillars_fdtdx.py, its docstring describes the
method). One FDTD run per angle and input polarization, normalized by a run in the bare
substrate. A GPU is strongly recommended.

Parameters (run_reference): structure (as pillar_fmmax.py), scallop (null, or depth,
period, offset: exact continuous profile), thetas_deg, Nx (pixels per side of the cell),
eps ("custom": the smoothed tensor computed at the Yee positions, symmetrized; "fdtdx":
the smoothing of FDTDX), dft_tol (stop when the DFT of the zero orders changes by less
than this over one period), max_time_periods (largest simulated time, in periods),
dtype ("float32" or "float64"), device ("gpu" or "cpu").
Results (npz): thetas, T[k, out, in], R, T_tot, R_tot (same conventions as
pillar_fmmax.py), dft_change, t_solve, t_compile, t_ref (reference run), grid (Nx, Ny,
Nz), resolution (pixels per µm).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import cli, save, select_jax_device  # noqa: E402

params, output = cli()
select_jax_device(params.get("device", "gpu"))
import pillars_fdtdx as pfd  # noqa: E402

s = params["structure"]
p = dict(cell="square", a=s["a"], Dx=s["Dx"], Dy=s["Dy"], h=s["h"], n_layers=1,
         alpha=0.0, n_post=s["n_post"], n_sub=s["n_sub"], n_air=s["n_air"], lam=s["lam"])
geo = pfd.geometry(pfd.params_reference(p))
num = dict(Nx=int(params["Nx"]), eps=params.get("eps", "custom"),
           dtype=params.get("dtype", "float32"), dft_tol=params.get("dft_tol", 1e-6),
           max_time=params.get("max_time_periods", 300) * s["lam"], verbosity=1)
if num["eps"] == "custom":
    num["tensor"] = "symmetric"
sc = params.get("scallop")
if sc is not None:
    def indent(z):
        u = np.mod(np.asarray(z, dtype=float) - sc.get("offset", 0.0), sc["period"]) \
            - sc["period"] / 2
        R = (sc["period"]**2 / 4 + sc["depth"]**2) / (2 * sc["depth"])
        return np.sqrt(R**2 - u**2) - (R - sc["depth"])
    geo["profile"] = lambda z: 2 * indent(z)
    num["continuous"] = True

thetas = np.deg2rad(np.asarray(params["thetas_deg"], dtype=float))
res = pfd.solve_all(thetas, geo, num)
pfd.summary(res)
keys = ("thetas", "T", "R", "T_tot", "R_tot", "dft_change", "t_solve", "t_compile",
        "t_ref", "grid", "resolution")
save(output, **{k: res[k] for k in keys})
