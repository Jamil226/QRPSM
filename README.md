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
