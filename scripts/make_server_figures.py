#!/usr/bin/env python3
"""Server-result figures (600 DPI PNG + PDF) at elsarticle figure* size.

Data: results/server/gpu_improved/{sweep,scaling}_improved.json
      results/server/tight_classical.json (tight-tolerance L-BFGS-B on c,
      ftol=1e-18, same J/box; recomputed 2026-12-27, see AUDIT.md S7)
Style matches make_figures.py (Okabe-Ito, B/W-legible markers).
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # repository root
SR = ROOT / "results/server/gpu_improved"
MSFIG = ROOT / "figures"
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "vermillion": "#D55E00", "grey": "#666666", "black": "#1A1A1A"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.linewidth": 0.9, "axes.edgecolor": "#333333", "axes.grid": True,
    "grid.color": "#D9D9D9", "grid.linewidth": 0.55,
    "legend.framealpha": 0.95, "legend.edgecolor": "#CCCCCC",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.04})

tight = json.load(open(ROOT / "results/server/tight_classical.json"))
def tkey(p): return p.replace("alpha1.0", "alpha1").replace("beta2.0", "beta2")

sweep = json.load(open(SR / "sweep_improved.json"))["runs"]
labels, base_r, best_r, med_r = [], [], [], []
for r in sweep:
    tj = tight[tkey(r["problem"])]["cost"]
    seeds = sorted(s["cost"] for s in r["vqc_improved"]["all_seed_costs"])
    kind = "Ex. 1" if r["problem"].startswith("ex1") else "Nonlinear"
    a = r["problem"].split("alpha")[1].split("_")[0]
    labels.append(f"{kind}\n$\\alpha={a}$")
    base_r.append(r["baseline_vqc_cost"] / tj)
    best_r.append(seeds[0] / tj); med_r.append(seeds[1] / tj)

fig, ax = plt.subplots(figsize=(6.5, 2.9))
x = np.arange(len(labels))
ax.semilogy(x, base_r, "s--", color=OI["grey"], ms=5, lw=1.2,
            label="Baseline VQC (200 steps, scale 0.5)")
ax.semilogy(x, med_r, "o-", color=OI["blue"], ms=5, lw=1.4,
            label="Improved VQC, median of 3 seeds")
ax.semilogy(x, best_r, "^", color=OI["vermillion"], ms=6,
            label="Improved VQC, best of 3 seeds")
ax.axhline(1.0, color=OI["black"], lw=1.0)
ax.text(0.02, 0.06, "tight classical optimum", transform=ax.transAxes, fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel(r"Cost ratio $J\,/\,J_{\mathrm{classical,\ tight}}$")
ax.set_title("Server sweep: VQC cost relative to tight-tolerance classical "
             "L-BFGS-B on the identical $J$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2)
for ext in ("png", "pdf"):
    fig.savefig(MSFIG / f"fig4_server_sweep.{ext}", dpi=600)
plt.close(fig)

scaling = json.load(open(SR / "scaling_improved.json"))
runs, adj = scaling["runs"], scaling["adjoint_gradient_timing"]
M = [r["n_coefficients"] for r in runs]
err_init = [r["classical_rpsm_initial"]["error_rms_vs_reference"] for r in runs]
err_vqc = [r["vqc_improved"]["summary"]["error_rms_vs_reference"] for r in runs]
n = [a["n_qubits"] for a in adj]; t = [a["mean_seconds"] for a in adj]
terr = [[a["mean_seconds"] - min(a["seconds_per_gradient"]) for a in adj],
        [max(a["seconds_per_gradient"]) - a["mean_seconds"] for a in adj]]

fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9))
ax = axes[0]
ax.semilogy(M, err_init, "o-", color=OI["green"], ms=5, lw=1.4,
            label="Classical RPSM ($c=\\mathbf{1}$)")
ax.semilogy(M, err_vqc, "s--", color=OI["vermillion"], ms=5, lw=1.4,
            label="After residual minimisation")
ax.set_xlabel("Truncation $M$ (= qubits)")
ax.set_ylabel("Reference-error RMS")
ax.set_title("(a) Example 1, $\\alpha=0.5$: error vs. $M$")
ax.legend(loc="lower left")
ax = axes[1]
ax.errorbar(n, t, yerr=terr, fmt="o-", color=OI["blue"], ms=5, lw=1.4,
            capsize=3, label="Adjoint gradient (simulator)")
ax.set_yscale("log")
ax.set_xlabel("Qubits $n$"); ax.set_ylabel("Seconds per gradient")
ax.set_title("(b) Gradient cost, GPU statevector")
ax.legend(loc="upper left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(MSFIG / f"fig5_server_scaling.{ext}", dpi=600)
plt.close(fig)
print("wrote fig4_server_sweep, fig5_server_scaling (600 DPI PNG + PDF)")
print("ratios base", np.round(base_r, 3))
print("ratios best", np.round(best_r, 3), "median", np.round(med_r, 3))
