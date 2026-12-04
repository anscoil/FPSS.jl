# FPSS.jl

[![Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://anscoil.github.io/FPSS.jl)
[![CI](https://github.com/anscoil/FPSS.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/anscoil/FPSS.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![arXiv](https://img.shields.io/badge/arXiv-2612.06209-b31b1b.svg)](https://arxiv.org/abs/2612.06209)

FPSS.jl is a Julia package for the propagation of optical fields through structures
sampled in slices, from the beam propagation method to full-wave solutions of Maxwell's
equations. It implements the fixed-point split-step method (FPSS), in which the field is
propagated slice by slice in both directions, for scalar and vectorial fields, and the
amplitudes travelling backward are found as the fixed point of a round trip through the
structure.

The same computation thus covers a hierarchy of models. A single forward pass is a
multislice method in the manner of the beam propagation method. A few round trips add
the first reflections, which these methods neglect, and the converged fixed point keeps
every reflection and every interaction between the slices, as a full-wave solver does.
The fixed point is solved by Krylov methods, and the kernels run unchanged on the CPU and
on CUDA GPUs, which makes structures of millions of unknowns, such as tomographic samples
or metasurfaces of a hundred nanopillars, tractable on a single graphics card.

FPSS.jl is the companion code of the paper *From the beam propagation method to full-wave vectorial solutions:
a fixed-point split-step forward model for optical diffraction tomography and nanophotonics*,
whose results its notebooks reproduce. It generalizes to bidirectional propagation the
unidirectional split-step components of [FluxOptics.jl](https://github.com/anscoil/FluxOptics.jl),
a library of differentiable optical simulation, into which it is meant to be integrated.

## Accuracy and cost

![Error against computing time of the models of the hierarchy, on phantoms of tomography and on silicon nanopillars](docs/src/assets/overview.png)

*At the top left, the error on the transmitted field of four phantoms of optical diffraction
tomography against the computing time on the GPU, compared with the multiple-sphere T-matrix
method (MSTM). At the bottom left, the same phantoms below a perfect mirror and the error on
the reflected field, where the BPM and the SSNP make a double pass through the sample, as in
reflection-mode multislice tomography (rMSBP). Each round trip of FPSS adds the next order
of reflections. At the top right, the error on the transmission (Jones) matrix of a
scalloped silicon pillar, the larger of the errors at the orientations 0 and 45°, against
the time per orientation, both codes on the same six CPU cores. At the bottom right, the
time of a solve for one polarization on a random 10×10 supercell of pillars, when every
pillar turns by a small random angle between two solves and FPSS starts from the previous
solution. The notebooks 01, 02, 04 and 06 give the details.*

## The package

Julia 1.12 or later:

```julia
using Pkg
Pkg.add(url = "https://github.com/anscoil/FPSS.jl")
```

The reflection of a dielectric slab at normal incidence, a single pixel:

```julia
using FPSS

λ, E, ds = 0.8, ones(ComplexF64, 1, 1), (1.0, 1.0)   # lengths in µm
u0 = VectorialField(E, (1, 0), ds, λ, 1.0)           # x-polarized, in the air
s = BidirectionalSystem(VectorialSource(u0, 1.0), VectorialSource(zero(u0), 1.0),
                        VectorialPropagator(u0, 0.3, 1.5^2))  # 300 nm of index 1.5
out = propagate(s, GmresSolver(s); rtol = 1e-5)
_, r = split_field(out.reflected, 1.0)

r12, P2 = (1 - 1.5) / (1 + 1.5), cis(4π / λ * 1.5 * 0.3)
airy = abs2(r12 * (1 - P2) / (1 - r12^2 * P2))       # the Airy formula
abs2(r.Ex[1]) - airy                                 # agrees, to machine precision
```

The [documentation](https://anscoil.github.io/FPSS.jl) gives a
[getting started](https://anscoil.github.io/FPSS.jl/stable/getting_started/), the
reference of the API, and the tutorials, which are the notebooks of the paper with their
results:

| Notebook | Content |
|:-------- |:------- |
| [00](examples/notebooks/00_setup.ipynb) | Check of the installation: the reference codes, and a slab against the Airy formula. |
| [01](examples/notebooks/01_tomography.ipynb) | Spheres in water: the hierarchy of models against the exact Mie solution. |
| [02](examples/notebooks/02_tomography_cell.ipynb) | A model cell and a cluster of beads: inclusions, multiple scattering, a mirror. |
| [03](examples/notebooks/03_grating.ipynb) | A resonant grating: resonances, smoothing of the walls, convergence of the solver. |
| [04](examples/notebooks/04_pillars.ipynb) | Nanopillar unit cells against FMMAX and FDTDX: accuracy and cost. |
| [05](examples/notebooks/05_supercells.ipynb) | Supercells of 100 pillars against FDTDX: deviations, cost, gauge and size. |
| [06](examples/notebooks/06_warmstart.ipynb) | Warm start on sequences of nearby problems. |

## The examples

The notebooks of `examples/` reproduce the results of the paper, and
`examples/notebooks/` holds them as run for the paper, with their outputs. They run from a Julia kernel, and
call the reference codes (FMMAX, FDTDX, MSTM, miepython) as separate Python processes,
whose results come back to the notebook as Julia arrays. They run on the CPU by default,
and on a CUDA GPU with `--gpu` (see below) or `FPSS_DEVICE=gpu` set before starting
Jupyter. The longest cases come from results stored in the repository, unless a flag at
the top of the notebook asks for them to be computed again.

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
   activated conda environment), in `examples/` and in `examples/notebooks/`. Names
   select some of them, e.g. `make_notebooks.jl --execute 00 02`, and `--gpu` runs them
   on the GPU.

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
`julia --project=/path/to/FluxOptics.jl test/make_reference.jl`, and they are skipped
otherwise.

## Documentation

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

builds the documentation in `docs/build/`. The getting-started page is run at each
build, and the tutorials are rendered from the executed notebooks of
`examples/notebooks/`.

## Citation

If you use FPSS.jl, please cite the paper:

```bibtex
@misc{barre2026fpss,
      title={From the beam propagation method to full-wave vectorial solutions:
             a fixed-point split-step forward model for optical diffraction tomography and nanophotonics}, 
      author={Nicolas Barré},
      year={2026},
      eprint={2612.06209},
      archivePrefix={arXiv},
      primaryClass={physics.optics},
      doi={10.48550/arXiv.2612.06209}
}
```

The archived code of each release is on Zenodo, [doi:10.5281/zenodo.24791777](https://doi.org/10.5281/zenodo.24791777).

## License

MIT, see [LICENSE](LICENSE).
