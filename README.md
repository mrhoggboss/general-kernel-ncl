# General-Kernel-NCL: a GPU-compatible generalization of algorithm NCL for large-scale, degenerate NLPs

This repository reproduces the five tables of

> *A GPU-compatible General-Kernel Algorithm NCL for Large-Scale, Degenerate Nonlinear Programming*

By Yifan Xu and Sungho Shin

## Reproducing the tables

Requirements:

- GNU make, bash and Python 3.
- juliaup, with the Julia version recorded at the top of each environment's `Manifest.toml`.
- A licensed HSL (MA57): the CPU and screen environments load it from `benchmarks/envs/hsl/HSL_jll.jl` (gitignored); put or link your `HSL_jll.jl` there and instantiate all three environments.

```bash
mkdir -p benchmarks/envs/hsl && ln -s <absolute path of your HSL_jll.jl> benchmarks/envs/hsl/HSL_jll.jl
for e in cpu gpu screen; do benchmarks/paper/julia.sh benchmarks/envs/$e -e 'using Pkg; Pkg.instantiate()'; done
```

- A C compiler for `cpu`.
- An NVIDIA GPU (cuDSS) for `opf` and `scopf`.

```bash
make -C benchmarks [cpu|opf|scopf] [DEVICE=N]
```

reruns every suite in turn, or only the one named (`DEVICE` picks the GPU, default 0), and then emits the tables from the new results (`benchmarks/out/paper/results/`). Before a SCOPF rerun it downloads the network case files, unless they are already present. The GPU chains resume a cell killed part-way from its finished rows.

The instance breakdown of each suite is as follows:

| suite | instances | configurations × repetitions | max_iter | wall cap per solve |
|---|---|---|---|---|
| `cpu` (CUTEst, MA57, 30 workers) | 1060 | 7 × 1 | 3000 | 3600 s |
| `opf` (PGLIB ACOPF, one GPU) | 66 | 5 × 3 | 3000 | 1800 s |
| `scopf` (one GPU) | 41 | 5 × 3 | 3000 | 1800 s |

The wall cap is checked between iterations only; the stall watchdog `benchmarks/paper/watch.sh` ends a solve hung in a factorization. CPU reruns typically reproduce the result CSVs in every column. GPU reruns reproduce them only up to the nondeterminism of cuDSS, as reported in the paper. 

Times exclude Julia's just-in-time compilation: each worker first solves two warm-up problems (HS71, and SCW1, which has fixed variables). Every row that finished before the 3600 s cap was timed in one pool of 30 workers, with all configurations interleaved problem by problem; rows that reached the cap keep the cap. `make -C benchmarks timing` repeats that timing run. Ipopt's factorizations are counted at its MA57 interface (`benchmarks/hslcount/`).

```bash
make -C benchmarks tables
```

emits the five tables, and the figure of performance profiles (the paper's `figures/fig_profiles.tex`), from the result CSVs in `benchmarks/results/paper/`. It needs only GNU make, bash and Python 3. Expected output:

```
make: Entering directory '<repository>/benchmarks'
emitting the tables of cutest opf scopf from benchmarks/results/paper
benchmarks/out/paper/tables/tab_cutest_ma57.tex
benchmarks/out/paper/tables/fig_profiles.tex
benchmarks/out/paper/tables/tab_gpu_opf.tex
benchmarks/out/paper/tables/tab_pglib_appendix.tex
benchmarks/out/paper/tables/tab_gpu_scopf_summary.tex
benchmarks/out/paper/tables/tab_scopf_all_appendix.tex
make: Leaving directory '<repository>/benchmarks'
```

| table | label | file | emitter |
|---|---|---|---|
| CUTEst | `tab:cutest` | `tab_cutest_ma57.tex` | `benchmarks/tables/tab_cutest.py` |
| CUTEst, performance profiles (figure) | `fig:profiles` | `fig_profiles.tex` | `benchmarks/tables/fig_profiles.py` |
| PGLIB ACOPF | `tab:gpu-opf` | `tab_gpu_opf.tex` | `benchmarks/tables/tab_gpu_opf.py` |
| PGLIB ACOPF, per instance (appendix) | `tab:pglib-appendix` | `tab_pglib_appendix.tex` | `benchmarks/tables/tab_pglib_appendix.py` |
| SCOPF | `tab:gpu-scopf` | `tab_gpu_scopf_summary.tex` | `benchmarks/tables/tab_gpu_scopf_summary.py` |
| SCOPF, per instance (appendix) | `tab:scopf-appendix` | `tab_scopf_all_appendix.tex` | `benchmarks/tables/tab_scopf_all_appendix.py` |

## Solver config naming

| tokens | names in the paper | definition |
|---|---|---|
| `S`, `SP`, `W`, `U6A` | MadNCL, MadNCL + parameters, γ-NCL, φ-NCL | `benchmarks/arms.jl` |
| `liftedkkt` | LiftedKKT | `benchmarks/liftedkkt.jl` (GPU), `benchmarks/cutest.jl` (CPU) |
| `ipopt`, `madnlp` | Ipopt, MadNLP-aug | `benchmarks/cutest.jl` (CPU only) |
