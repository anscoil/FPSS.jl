"""tomo_mstm.py against a reference of the paper repository (mstm_ref.py), same phantom,
window, incidence and mirror: relative differences of T and R, each polarization and
component. Checks the port, oblique incidence included, before the notebooks use it.

    python references/check_tomo_mstm.py PAPER_NPZ --phantom sphere --W 8.7 --N 128 \
        [--tilt 14] [--mirror_gap 0.25]

from examples/, in the conda environment; PAPER_NPZ, e.g.
.../notebooks/mie/data/mstm_sphere_W8.7_N128_m14.npz. The two codes write the same
arrays (pol, component, x, y), divided by the incident phase on their plane.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    a = argparse.ArgumentParser()
    a.add_argument("paper_npz")
    a.add_argument("--phantom", required=True)
    a.add_argument("--W", type=float, required=True)
    a.add_argument("--N", type=int, required=True)
    a.add_argument("--tilt", type=int, default=0)
    a.add_argument("--mirror_gap", type=float, default=None)
    args = a.parse_args()
    ref = np.load(args.paper_npz, allow_pickle=False)
    with tempfile.TemporaryDirectory() as tmp:
        params = Path(tmp) / "params.json"
        out = Path(tmp) / "out.npz"
        params.write_text(json.dumps(dict(phantom=args.phantom, W=args.W, N=args.N,
                                          tilt=args.tilt, mirror_gap=args.mirror_gap)))
        subprocess.run([sys.executable, "-u", str(HERE / "tomo_mstm.py"),
                        "--params", str(params), "--output", str(out)], check=True)
        new = dict(np.load(out))
    print(f"\nsin θ: paper {float(ref['sin_theta']):.6f}, port {float(new['sin_theta']):.6f}")
    worst = 0.0
    for key in ("T", "R"):
        if key not in new or key not in ref.files:
            continue
        a_, b_ = new[key], ref[key]
        if a_.shape != b_.shape:
            print(f"{key}: shapes differ, {a_.shape} against {b_.shape}")
            worst = np.inf
            continue
        for p, pol in enumerate("xy"):
            for c, comp in enumerate("xyz"):
                d = np.linalg.norm(a_[p, c] - b_[p, c])
                n = np.linalg.norm(b_[p, c])
                rel = d / n if n > 0 else d
                worst = max(worst, rel if n > 1e-6 * np.linalg.norm(b_[p]) else 0.0)
                print(f"{key} pol {pol} E{comp}: |port - paper| / |paper| = {rel:.2e}"
                      f"  (|paper| = {n:.3e})")
    print(f"\nlargest relative difference (non-negligible components): {worst:.2e}")
    sys.exit(0 if worst < 1e-4 else 1)


if __name__ == "__main__":
    main()
