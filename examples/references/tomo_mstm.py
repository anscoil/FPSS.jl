"""MSTM reference of a tomography sample (examples/tomography): the fields on the planes
z_in and z_out of the window of the comparison, or, in front of a mirror, the reflected
field by the image theorem.

Parameters (run_reference): phantom (name in tomography/phantoms.toml), W (µm), N,
tilt (order of the window of the incidence, 0: normal), mirror_gap (µm, or null).
Results (npz): x (pixel centers), sin_theta; T (no mirror), R, both (pol, component, x,
y), pol = x, y (incident; p and s at oblique incidence), component = x, y, z, over the
phase of the incident wave on their plane:
  T: total field on z_out = R + margin (transmitted);
  R: total minus incident on z_in = -(R + margin) (reflected); in front of a mirror, the
     field reflected by the object and the mirror minus that of the mirror alone.

Conventions of MSTM: lengths scaled by k0 = 2π/λ0 in its files (converted to µm here),
time factor exp(-iωt), incident plane wave exp(i·k·n_medium·z) with its phase origin at
the common origin of the spheres, polarization "parallel" along x and "perpendicular"
along y at normal incidence. MSTM is built by build_mstm.py.
"""
import subprocess
import sys
import tempfile
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_mstm import BUILD_TAG, EXE  # noqa: E402
from common import cli, save  # noqa: E402

PHANTOMS = HERE.parent / "tomography" / "phantoms.toml"


@dataclass
class Sphere:
    name: str
    center: np.ndarray   # µm
    radius: float        # µm
    n: float


@dataclass
class Phantom:
    name: str
    lambda0: float
    n_medium: float
    spheres: list
    margin: float

    @property
    def k0(self):
        return 2 * np.pi / self.lambda0

    @property
    def radius(self):
        """Radius of the smallest origin-centred sphere that contains the phantom."""
        return max(np.linalg.norm(s.center) + s.radius for s in self.spheres)


def check_nesting(spheres):
    """Raises ValueError if two surfaces cross or touch (condition of MSTM)."""
    for i, s in enumerate(spheres):
        for t in spheres[i + 1:]:
            d = np.linalg.norm(s.center - t.center)
            inside = d + s.radius < t.radius or d + t.radius < s.radius
            if not inside and d <= s.radius + t.radius:
                raise ValueError(f"surfaces of {s.name} and {t.name} cross or touch")


def load_phantom(name):
    d = tomllib.loads(PHANTOMS.read_text())
    opt, p = d["optics"], d[name]
    spheres = [Sphere(s[0], np.array(s[1:4], float), float(s[4]), float(s[5]))
               for s in p["spheres"]]
    check_nesting(spheres)
    return Phantom(name, opt["lambda0"], opt["n_medium"], spheres,
                   float(d.get("comparison", {}).get("margin", 1.0)))


def mirror_phantom(ph, gap):
    """The phantom and its image in a plane z_m = (top of the phantom) + gap (µm), and z_m.
    A perfectly conducting mirror at z_m is, on the side of the phantom, equivalent to
    the phantom and its image in the medium, lit by the incident wave and its image (image
    theorem): if E solves the pair under the incident wave alone, the field of the mirror
    problem for z < z_m is E(x, y, z) - M·E(x, y, 2 z_m - z), M = diag(1, 1, -1)."""
    z_m = max(s.center[2] + s.radius for s in ph.spheres) + gap
    images = [Sphere(s.name + "_image", s.center * np.array([1.0, 1.0, -1.0])
                     + np.array([0.0, 0.0, 2 * z_m]), s.radius, s.n) for s in ph.spheres]
    spheres = list(ph.spheres) + images
    check_nesting(spheres)
    return replace(ph, spheres=spheres), z_m


def _fortran(v):
    return f"{v:.12e}".replace("e", "d")


@dataclass
class Plane:
    """Grid of a plane z = at whose points are x0[a] + j·h, j = 0..n[a]-1, along x and y
    (MSTM puts its points at the centres of n equal intervals between the borders)."""
    at: float
    x0: tuple
    h: float
    n: tuple

    def borders(self):
        lo = [x - self.h / 2 for x in self.x0]
        hi = [x + (k - 0.5) * self.h for x, k in zip(self.x0, self.n)]
        return [lo[0], lo[1], self.at], [hi[0], hi[1], self.at]


def write_input(ph, path, plane, sin_theta):
    # mie_epsilon: MSTM cuts the Mie series of each sphere where the extinction has
    # converged to it, below the order of the patched rule (build_mstm.py); the
    # extinction converges well before the backscattered near field: 1e-15 keeps the
    # order of the rule. solution_epsilon: 1e-10 left 1e-3 in the reflected field of the
    # cell, 1e-12 and 1e-14 agree.
    k0 = ph.k0
    lines = ["output_file", "out.dat", "number_spheres", str(len(ph.spheres)),
             "sphere_data"]
    for s in ph.spheres:
        c = s.center * k0
        lines.append(",".join(_fortran(v) for v in (*c, s.radius * k0))
                     + f",({_fortran(s.n)},0.d0)")
    lines += ["end_of_sphere_data",
              "layer_ref_index", f"({_fortran(ph.n_medium)},0.d0)",
              "mie_epsilon", _fortran(1e-15),
              "solution_epsilon", _fortran(1e-12)]
    if sin_theta:
        # Incidence in the plane xz at θ in the medium: incident_sin_beta is the transverse
        # wavevector in units of k0 (sin θ = s/n in the medium)
        lines += ["incident_sin_beta", _fortran(ph.n_medium * sin_theta),
                  "incident_alpha_deg", "0.d0"]
    mn, mx = plane.borders()
    lines += ["calculate_scattering_matrix", "f",
              "calculate_near_field", "t",
              "near_field_minimum_border", ",".join(_fortran(v * k0) for v in mn),
              "near_field_maximum_border", ",".join(_fortran(v * k0) for v in mx),
              # MSTM takes ceil((max - min)/step) intervals: a step larger by 1e-9 keeps
              # rounding from adding one; the spacing is (max - min)/count
              "near_field_step_size", _fortran(plane.h * k0 * (1 + 1e-9)),
              "near_field_output_file", "nf.dat",
              "end_of_options"]
    Path(path).write_text("\n".join(lines) + "\n")


def parse_near_field(path, nx, ny):
    """Electric field of both incident polarizations, (pol, component, y, x)."""
    with open(path) as f:
        f.readline(), f.readline()                      # run number, spheres
        for _ in range(int(f.readline())):              # sphere lines
            f.readline()
        for _ in range(int(f.readline())):              # boundary lines
            f.readline()
        f.readline(), f.readline()                      # borders
        sizes = [int(v) for v in f.readline().split()]
        if sizes[:2] != [nx, ny] or sizes[2] != 1:
            raise RuntimeError(f"MSTM grid {sizes}, expected {nx} × {ny} × 1")
        d = np.loadtxt(f, max_rows=nx * ny, dtype=np.float64)
    d = d.reshape(ny, nx, 27)                           # x fastest

    def vec(c):
        return np.stack([d[..., c + 2 * k] + 1j * d[..., c + 2 * k + 1] for k in range(3)])

    return np.stack([vec(3), vec(15)])


def run_plane(ph, plane, sin_theta):
    if not EXE.exists() or not (EXE.parent / "mstm.build").exists() or \
            (EXE.parent / "mstm.build").read_text().strip() != BUILD_TAG:
        sys.exit(f"{EXE} missing or of another build: run build_mstm.py")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_input(ph, tmp / "in.inp", plane, sin_theta)
        t0 = time.perf_counter()
        p = subprocess.run([str(EXE), "in.inp"], cwd=tmp, capture_output=True, text=True)
        if p.returncode != 0 or not (tmp / "nf.dat").exists():
            raise RuntimeError(f"MSTM failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
        print(f"  MSTM, plane z = {plane.at:+.3f} µm: {time.perf_counter() - t0:.1f} s",
              flush=True)
        return parse_near_field(tmp / "nf.dat", *plane.n)


def window_axis(W, N):
    """Pixel centres of the FPSS window: x_i = (i - N/2)·W/N, i = 0..N-1."""
    return (np.arange(N) - N // 2) * (W / N)


def incident(ph, z, x, sin_theta):
    """Phase of the incident wave at (x, z): exp(i·k·(x·sin θ + z·cos θ)), k = k0·n."""
    c = np.sqrt(1 - sin_theta**2)
    return np.exp(1j * ph.k0 * ph.n_medium * (np.asarray(x) * sin_theta + z * c))


def polarization_vectors(sin_theta):
    """Incident polarizations (pol, component): p = (cos θ, 0, -sin θ), s = (0, 1, 0)."""
    c = np.sqrt(1 - sin_theta**2)
    return np.array([[c, 0.0, -sin_theta], [0.0, 1.0, 0.0]])


def plane_fields(ph, z, W, N, sin_theta):
    """Total field on the window at z, (pol, component, x, y), and the incident phase."""
    x = window_axis(W, N)
    E = run_plane(ph, Plane(z, (x[0], x[0]), W / N, (N, N)), sin_theta)
    return np.swapaxes(E, 2, 3), incident(ph, z, x[:, None], sin_theta)


def main():
    params, output = cli()
    ph = load_phantom(params["phantom"])
    W, N = float(params["W"]), int(params["N"])
    tilt, gap = int(params.get("tilt", 0)), params.get("mirror_gap")
    sin_theta = tilt / (W * ph.n_medium / ph.lambda0)
    z_in, z_out = -(ph.radius + ph.margin), ph.radius + ph.margin
    ev = polarization_vectors(sin_theta)[:, :, None, None]
    t0 = time.perf_counter()
    print(f"MSTM: {ph.name}, W = {W:g} µm, N = {N}, sin θ = {sin_theta:.4f}"
          + ("" if gap is None else f", mirror {gap:g} µm above the object"), flush=True)
    out = dict(x=window_axis(W, N), sin_theta=sin_theta)
    with ThreadPoolExecutor(max_workers=2) as pool:      # MSTM is serial
        if gap is None:
            f_out = pool.submit(plane_fields, ph, z_out, W, N, sin_theta)
            f_in = pool.submit(plane_fields, ph, z_in, W, N, sin_theta)
            Et, inc_out = f_out.result()
            Er, inc_in = f_in.result()
            out["T"] = (Et / inc_out).astype(np.complex64)
            out["R"] = (Er / inc_in - ev).astype(np.complex64)
        else:
            pair, z_m = mirror_phantom(ph, float(gap))
            fa = pool.submit(plane_fields, pair, z_in, W, N, sin_theta)
            fb = pool.submit(plane_fields, pair, 2 * z_m - z_in, W, N, sin_theta)
            Ea, inc_a = fa.result()
            Eb, inc_b = fb.result()
            M = np.array([1.0, 1.0, -1.0])[None, :, None, None]
            S = (Ea - ev * inc_a) - M * (Eb - ev * inc_b)
            out["R"] = (S / inc_a).astype(np.complex64)
            out["z_mirror"] = z_m
    print(f"MSTM done in {time.perf_counter() - t0:.1f} s", flush=True)
    save(output, **out)


if __name__ == "__main__":
    main()
