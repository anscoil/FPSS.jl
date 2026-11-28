# Tutorials

The tutorials are the notebooks of the paper, shown here with the outputs of their run on
the machine of the paper (a Ryzen 5 5600X and an RTX 4070 of 12 GB). They compare FPSS
with exact or established reference codes: MSTM and miepython for spheres, the rigorous
coupled-wave analysis of FMMAX for gratings and pillars, and the finite-difference
time-domain solver FDTDX for unit cells and supercells.

| Notebook | Content |
|:-------- |:------- |
| 00 | Check of the installation: the reference codes, and a slab against the Airy formula. |
| 01 | Spheres in water: transmitted and reflected fields of the hierarchy of models against the exact Mie solution. |
| 02 | A model cell and a cluster of beads: inclusions, multiple scattering, oblique incidence and a mirror. |
| 03 | A resonant grating: resonances, smoothing of the walls, and convergence of the solver. |
| 04 | Nanopillar unit cells, straight and scalloped, against FMMAX and FDTDX: accuracy and cost. |
| 05 | Supercells of 100 scalloped pillars against FDTDX: deviations from the locally periodic approximation, cost, gauge and size. |
| 06 | Warm start on sequences of nearby problems, as in an optimization. |

To run them, follow the installation of the examples in the
[README](https://github.com/anscoil/FPSS.jl#the-examples): a conda environment for the
reference codes, the Julia environment of `examples/`, and the notebooks generated from
their Literate sources in `examples/literate/`. The notebooks run on the CPU by default,
and on a CUDA GPU with `--gpu`. The cases that need the GPU or several hours, such as
FDTDX and the large supercells, come otherwise from the results of the paper stored in
the repository, and each notebook says which.
