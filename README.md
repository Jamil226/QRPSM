# QRPSM — Quantum-Assisted Residual Power Series Method

Code and data accompanying the paper

> **A quantum-assisted residual power series method for space-time
> fractional partial differential equations: nonlinear formulation,
> conditional residual certification and a replication audit**
> Muhammad Jamil (Department of Computer Engineering, Kocaeli University)
> and Ali Demir (Department of Mathematics, Kocaeli University,
> corresponding author).
> Submitted to *Applied Mathematics and Computation* (under preparation /
> review — update this line on publication).

QRPSM extends the residual power series method (RPSM) of Bayrak & Demir
(2018) for space-time fractional partial differential equations. Classical
RPSM series coefficients provide a warm-start initialisation; a small
variational quantum circuit (VQC, implemented in
[PennyLane](https://pennylane.ai)) then refines coefficient corrections by
minimising a **global residual cost**

```
J(c) = mean(Res(c)^2) + 10 * mean(side-condition mismatch^2)
```

over a 13×13 collocation grid, `x ∈ [0.05, 1]`, `t ∈ [0, 1]` (the grid
starts at `x = 0.05` because the spatial derivative of the fractional basis
is singular at `x = 0`). The formulation covers a nonlinear manufactured
problem that the sequential coefficient extraction of the base study does
not treat, and the residual norm is connected to a conditional
residual-to-error certification.

## Honest headline findings

This repository is deliberately transparent about what the experiments do
and do not show:

- **Replication audit.** Bayrak & Demir's Tables 1, 3 and 4 are reproduced
  essentially exactly (Table 1: 96/96 entries to 5-decimal rounding, under
  the degree-9 truncated-`e^x` convention the published numbers imply;
  Tables 3–4: 80/80 each). Table 2 reproduces 67/80 entries; its final row
  is an unresolved discrepancy in the published table. In all tables
  `x = 0.2` is fixed and rows are `t = 0.2, 0.4, 0.6, 0.8`.
- **No quantum advantage is claimed — and none was found.** Against
  classical optimisers run on the *identical* functional, feasible box and
  initialisation (Adam and SciPy L-BFGS-B), the VQC roughly matches
  classical Adam and usually loses to L-BFGS-B, at ~25–48 s vs < 0.1 s wall
  time in simulation. On the GPU server (RTX 5000 Ada) the improved VQC
  reliably *reaches* the classical box optimum on the linear problems and
  sits 4–38 % above it on the nonlinear problems; three apparent quantum
  "wins" disappeared once the classical baseline was run with matched
  tight tolerances (see `results/server/AUDIT.md`). The contribution is
  the formulation, the nonlinear reach, the warm-start refinement and the
  residual certification — not a speed-up.
- **Basis-consistency caveat.** For Example 1 at fractional orders the
  published-convention basis is not consistent with the termwise Caputo
  operator, so the residual does not decay with truncation even though the
  series error does; minimising that residual worsens the reference error
  for every optimiser, quantum and classical alike. Where the basis is
  consistent (Example 2, nonlinear manufactured problem), residual
  refinement improves both residual and true error.

## Results summary (CPU prototype, 200 iterations, seed 20261227)

Residual RMS / error RMS vs reference (exact where stated):

| Problem | Classical RPSM | VQC | Classical Adam | L-BFGS-B |
|---|---|---|---|---|
| Ex.1 α=0.5, β=1.5 (ref: M=16 series) | 1.111 / 0.00705 | 0.723 / 0.168 | 0.550 / 0.277 | 0.550 / 0.277 |
| Ex.2 α=1, β=2 (exact e^{xt}) | 0.0917 / 0.00615 | 0.0285 / 0.00632 | 0.0277 / 0.00214 | 0.0277 / 0.00100 |
| Nonlinear α=0.5, β=1.5 (manufactured) | 0.334 / 0.00705 | 0.0454 / 0.00511 | 0.0371 / 0.00454 | 0.00394 / 0.000604 |
| Nonlinear α=1, β=2 (exact e^{x+t}) | 0.00612 / 0.000865 | 0.000811 / 0.000120 | 0.00138 / 0.000236 | 0.00186 / 0.000301 |

Exact numbers: `results/prototype/prototype.json`,
`results/prototype/prototype_summary.csv`. Server (GPU) sweep, scaling,
noise and ablation results: `results/server/`, with the full audit in
`results/server/AUDIT.md` and the environment summary in
`results/server/environment.md`.

## Installation

Requires Python 3.12 (tested) and the packages in `requirements.txt`
(NumPy, SciPy, Matplotlib, PennyLane 0.45.1, SymPy).

```bash
git clone https://github.com/<your-username>/QRPSM.git
cd QRPSM
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Quickstart

```bash
python3 tests/test_qrpsm.py          # sanity tests (or: python3 -m pytest tests/)
python3 scripts/run_replication.py   # Bayrak–Demir Tables 1–4 audit
python3 scripts/run_prototype.py     # VQC vs classical ablation (CPU, a few minutes)
python3 scripts/make_figures.py      # Figs. 1–3 (600 DPI PNG + PDF) into figures/
python3 scripts/make_server_figures.py  # Figs. 4–5 from the server results
python3 scripts/tight_classical.py   # tight-tolerance classical reference
```

Seeds and all hyperparameters are fixed in `configs/default.json`
(seed 20261227), so the prototype numbers above are reproducible.

### Server (GPU) runs

`server/` contains the production experiment scripts used on an
NVIDIA RTX 5000 Ada server (scaling, α/β sweep, finite-shot and
depolarising-noise studies, long ablation), including
`server/ANTIGRAVITY-PROMPT.md`, the exact instruction file used to drive
the server run, `server/run_gpu.py` and `server/run_improved.py`.
Outputs are archived under `results/server/gpu_run/` and
`results/server/gpu_improved/`. A CUDA-capable PennyLane Lightning
installation is needed for the `lightning.gpu` device; the noise study
uses the CPU `default.mixed` device.

## Repository structure

```
QRPSM/
├── qrpsm/            # basis.py, problems.py, optimise.py, replication.py
├── scripts/          # replication, prototype, figures, tight classical
├── server/           # GPU experiment scripts + ANTIGRAVITY-PROMPT.md
├── configs/          # default.json (seed + hyperparameters)
├── tests/            # test_qrpsm.py sanity tests
├── results/
│   ├── prototype/    # CPU prototype JSON/CSV
│   └── server/       # GPU results, AUDIT.md, environment.md
├── figures/          # Figs. 1–5, 600 DPI PNG + PDF
├── CITATION.cff
├── LICENSE           # MIT
└── requirements.txt
```

## Citation

If you use this code, please cite the paper (BibTeX to be completed on
publication) and the base study:

```bibtex
@article{jamil_demir_qrpsm,
  title   = {A quantum-assisted residual power series method for space-time
             fractional partial differential equations: nonlinear
             formulation, conditional residual certification and a
             replication audit},
  author  = {Jamil, Muhammad and Demir, Ali},
  journal = {Applied Mathematics and Computation},
  year    = {2026},
  note    = {Manuscript under preparation/review; update volume/pages/DOI
             on publication}
}

@article{bayrak2018new,
  title={A new approach for space-time fractional partial differential equations by residual power series method},
  author={Bayrak, Mine Aylin and Demir, Ali},
  journal={Applied Mathematics and Computation},
  volume={336},
  pages={215--230},
  year={2018},
  publisher={Elsevier}
}
```

## Licence

MIT — see `LICENSE`. Copyright (c) 2026 Muhammad Jamil and Ali Demir.
