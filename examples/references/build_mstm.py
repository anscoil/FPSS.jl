"""Builds MSTM (Mackowski, multiple sphere T matrix, Fortran 90, MIT license), the reference
of the tomography examples: serial build, pinned commit, in examples/references/ext.
Needs git and gfortran (both in the conda environment of environment.yml).

    python examples/references/build_mstm.py

Two patches of the source (version 4.0 of the code folder, described by the 2021 manual):
- the near field file prints 5 digits (es12.4), too coarse for a reflected field of 1e-2
  taken as total minus incident: 16 digits instead;
- MSTM takes the Mie order of a sphere as nstop = x + 4 x^(1/3) + 5 with the vacuum size
  parameter x = k0·r, while the series converges on the size parameter in the host,
  x·n_host: in water, a sphere of radius 5 µm is truncated at order 80 instead of 101 and
  its backscattered near field is wrong by 24%. The patched rule uses the host index.
"""
import shutil
import subprocess
import sys
from pathlib import Path

MSTM_REPO = "https://github.com/dmckwski/MSTM.git"
MSTM_COMMIT = "a0c982121cf9ac352531f4816639a07d814385bd"
BUILD_TAG = "fmt16+order_host"     # read by mstm.py, which refuses another build

HERE = Path(__file__).resolve().parent
EXT = HERE / "ext"
EXE = EXT / ("mstm.exe" if sys.platform == "win32" else "mstm")


def run(*args, **kw):
    print(" ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], check=True, **kw)


def patch(text, old, new):
    count = text.count(old)
    if count != 1:
        sys.exit(f"MSTM source: {old!r} found {count} times, expected once")
    return text.replace(old, new)


def main():
    for tool in ("git", "gfortran"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found: activate the conda environment of environment.yml")
    EXT.mkdir(exist_ok=True)
    repo = EXT / "MSTM"
    if not (repo / ".git").exists():
        run("git", "clone", "-q", MSTM_REPO, repo)
    run("git", "-C", repo, "fetch", "-q", "origin")
    run("git", "-C", repo, "checkout", "-q", MSTM_COMMIT)

    src = repo / "code"
    build = EXT / "build"
    build.mkdir(exist_ok=True)
    text = (src / "mstm-v4.0.f90").read_text()
    text = patch(text, "(27es12.4)", "(27es24.15)")
    text = patch(text, "nstop=nint(x+4.*x**(1./3.))+5.",
                 "nstop=nint(x*dble(rii(1,1))+4.*(x*dble(rii(1,1)))**(1./3.))+5.")
    (build / "mstm-v4.0.f90").write_text(text)

    flags = ["-O2", "-fallow-argument-mismatch", "-J", build]
    for name in ("mstm-intrinsics", "mpidefs-serial"):
        run("gfortran", *flags, "-c", "-o", build / f"{name}.o", src / f"{name}.f90")
    run("gfortran", *flags, "-c", "-o", build / "mstm-v4.0.o", build / "mstm-v4.0.f90")
    run("gfortran", "-O2", "-o", EXE, build / "mstm-intrinsics.o",
        build / "mpidefs-serial.o", build / "mstm-v4.0.o")
    (EXT / "mstm.build").write_text(BUILD_TAG + "\n")
    print(f"MSTM built: {EXE}")


if __name__ == "__main__":
    main()
