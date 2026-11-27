"""Shared tools of the reference scripts, called by the notebooks through run_reference
(examples/common.jl): parameters in a JSON file, results in an npz file."""
import argparse
import json
import os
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


def save(path, **arrays):
    """Numeric arrays only (NPZ.jl does not read numpy strings)."""
    np.savez(path, **{k: np.asarray(v) for k, v in arrays.items()})
    print(f"written: {path}", flush=True)
