"""Shared tools of the reference scripts, called by the notebooks through run_reference
(examples/common.jl): parameters in a JSON file, results in an npz file."""
import argparse
import json
import os
import subprocess
import threading
from pathlib import Path

import numpy as np


def cli():
    """Parameters (dict) and output path given by run_reference."""
    a = argparse.ArgumentParser()
    a.add_argument("--params", required=True, help="JSON file of the parameters")
    a.add_argument("--output", required=True, help="npz file of the results")
    args = a.parse_args()
    return json.loads(Path(args.params).read_text()), Path(args.output)


def select_jax_device(device):
    """JAX on the CPU (default) or the GPU, before jax is imported; on the GPU, memory is
    allocated as needed (by default JAX takes 75% of it at start)."""
    # The CPU stays available on the GPU: FDTDX runs host callbacks (jax.debug.callback)
    # that need a CPU device; the first platform listed is the default one
    os.environ["JAX_PLATFORMS"] = "cuda,cpu" if device == "gpu" else "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


class GpuPeak:
    """Peak GPU memory (GiB) of this process while the block runs, sampled from nvidia-smi
    every 0.2 s: the memory of this process when nvidia-smi lists it, otherwise the memory
    of the device above its level at the start (other processes are assumed idle). NaN
    without nvidia-smi.

        with GpuPeak() as g:
            ...
        g.peak
    """

    def __init__(self, interval=0.2):
        self.interval, self.peak = interval, float("nan")

    @staticmethod
    def _query(args):
        try:
            out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return ""
        return out.stdout if out.returncode == 0 else ""

    def _device_mib(self):
        used = self._query(["--query-gpu=memory.used"]).split()
        return int(used[0]) if used and used[0].isdigit() else None

    def _used_mib(self):
        for line in self._query(["--query-compute-apps=pid,used_memory"]).splitlines():
            pid, _, used = line.partition(",")
            if pid.strip() == str(os.getpid()) and used.strip().isdigit():
                return int(used)
        device = self._device_mib()
        return None if device is None else device - self._base

    def __enter__(self):
        self._base = self._device_mib()
        if self._base is None:
            return self
        self._max = 0
        self._done = threading.Event()

        def sample():
            while not self._done.is_set():
                used = self._used_mib()
                if used is not None:
                    self._max = max(self._max, used)
                self._done.wait(self.interval)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        if hasattr(self, "_thread"):
            self._done.set()
            self._thread.join()
            self.peak = self._max / 1024
        return False


def save(path, **arrays):
    """Numeric arrays only (NPZ.jl does not read numpy strings)."""
    np.savez(path, **{k: np.asarray(v) for k, v in arrays.items()})
    try:
        shown = os.path.relpath(path)      # relative to the directory of the notebook
    except ValueError:                     # another drive (Windows)
        shown = path
    print(f"written: {shown}", flush=True)
