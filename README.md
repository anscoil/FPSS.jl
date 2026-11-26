# FPSS.jl

The fixed-point split-step method (FPSS): bidirectional, scalar and vectorial split-step
propagation closed by a fixed point, from the beam propagation method to full-wave
solutions.

Companion code of the paper *From the beam propagation method to full-wave vectorial
solutions: a fixed-point split-step formulation for tomography and nanophotonics*.

Work in progress.

## The package

Julia 1.12 or later. For the package alone:

```julia
using Pkg
Pkg.add(url = "https://github.com/anscoil/FPSS.jl")
```

The examples do not need it: their environment uses the package of this repository.

## The examples

The notebooks of `examples/` reproduce the results of the paper. They run from a Julia
kernel, and call the reference codes (FMMAX, FDTDX, MSTM, miepython) as separate Python
processes, whose results come back to the notebook as Julia arrays. They run on the CPU
by default; a CUDA GPU is used with `DEVICE = :gpu` in their first cell.

### Installation

1. **Python environment** of the reference codes, with
   [conda](https://conda-forge.org/download/) (Miniforge or Miniconda), from the root of
   this repository:

   ```
   conda env create -f environment.yml
   conda activate fpss
   ```

   It holds JAX for the CPU, FMMAX, FDTDX, miepython, gfortran and JupyterLab, at the
   versions of the paper.

2. **MSTM**, from the same activated environment (needs git and gfortran, both in it):

   ```
   python examples/references/build_mstm.py
   ```

3. **Julia** 1.12 or later, for instance with [juliaup](https://github.com/JuliaLang/juliaup).
   The environment of the examples, and a Jupyter kernel that uses it, from the root of
   this repository:

   ```
   julia --project=examples -e 'using Pkg; Pkg.instantiate(); using IJulia; installkernel("Julia FPSS", "--project=$(abspath("examples"))", "--threads=auto")'
   ```

4. **Notebooks**, from their Literate sources (`examples/literate/`):

   ```
   julia --project=examples examples/make_notebooks.jl
   ```

   With `--execute`, the notebooks are also run, and saved with their outputs (from the
   activated conda environment); names select some of them, e.g.
   `make_notebooks.jl --execute 00 02`.

5. **Check**: start Jupyter from the activated conda environment, so that the notebooks
   find its Python (or set `FPSS_PYTHON` to the Python to use):

   ```
   conda activate fpss
   jupyter lab
   ```

   then open `examples/00_setup.ipynb` with the kernel *Julia FPSS* and run it. In about a
   minute, it prints the versions of the reference codes, compares FPSS and FMMAX with the
   Airy formula on a slab, and checks MSTM.

On a CUDA GPU: `pip install "jax[cuda12]==0.12.0.1"` in the conda environment, and
`julia --project=examples -e 'using Pkg; Pkg.add("CUDA")'`.

The results of the reference codes are kept in `examples/data/` with their parameters,
and computed again only when the parameters change.

## Tests

```
julia --project -e 'using Pkg; Pkg.test()'
```

The non-regression tests against FluxOptics need its reference outputs,
`julia --project=/path/to/FluxOptics.jl test/make_reference.jl`; they are skipped
otherwise.
