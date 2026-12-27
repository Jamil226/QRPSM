#!/usr/bin/env python3
"""Modern professional figures (600 DPI PNG + PDF) from results/prototype/*.json.

Same data as before — rendering only, no numbers changed.
Provenance:
  Fig. 1 <- results/prototype/truncation.json  (residual/error RMS vs truncation M)
  Fig. 2 <- results/prototype/prototype.json   (VQC / classical Adam cost histories)
  Fig. 3 <- results/prototype/prototype.json   (error RMS summaries per method)
Style: Okabe--Ito colourblind-safe palette, distinct markers/linestyles
(B/W-legible), panel labels, shared legends outside axes, no overlap.
Outputs: figures/ (600 DPI PNG + PDF).
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

# Okabe--Ito colourblind-safe palette (restrained, professional)
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
      "vermillion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
      "grey": "#666666", "black": "#1A1A1A"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "grid.color": "#D9D9D9",
    "grid.linewidth": 0.55,
    "grid.alpha": 0.9,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#CCCCCC",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

PROBLEM_LABELS = {
    "ex1_alpha0.5_beta1.5": "Example 1\n$\\alpha=0.5,\\ \\beta=1.5$",
    "ex2_alpha1.0_beta2.0": "Example 2\n$\\alpha=1,\\ \\beta=2$",
    "nonlinear_alpha0.5_beta1.5": "Nonlinear\n$\\alpha=0.5,\\ \\beta=1.5$",
    "nonlinear_alpha1.0_beta2.0": "Nonlinear\n$\\alpha=1,\\ \\beta=2$",
}
PANEL = ["(a)", "(b)", "(c)", "(d)"]


def style_ax(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="out", length=4, width=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext, kw in [("png", {"dpi": 600}), ("pdf", {})]:
        fig.savefig(FIG / f"{name}.{ext}", **kw)
    plt.close(fig)
    print("wrote", name, "600dpi PNG + PDF")


def fig_truncation():
    data = json.loads((ROOT / "results" / "prototype" / "truncation.json").read_text())
    styles = [
        (OI["blue"], "o", "-"),
        (OI["orange"], "s", "--"),
        (OI["green"], "^", "-."),
        (OI["vermillion"], "D", ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.35), sharex=True)
    for (label, s), (colour, mk, ls) in zip(data.items(), styles):
        for ax, key in zip(axes, ["residual_rms", "error_rms"]):
            ax.semilogy(s["M"], s[key], color=colour, marker=mk,
                        linestyle=ls, linewidth=1.9, markersize=6,
                        markerfacecolor="white", markeredgewidth=1.6,
                        label=label, zorder=3)
    titles = ["Residual RMS", "Error RMS vs reference"]
    for ax, title, panel in zip(axes, titles, PANEL):
        ax.set_xlabel("Truncation $M$")
        ax.set_ylabel(title)
        ax.set_title(f"{panel}  {title}", loc="left", fontweight="bold")
        ax.set_xticks(range(1, 10))
        ax.yaxis.set_minor_formatter(NullFormatter())
        style_ax(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.045), handlelength=2.4,
               columnspacing=1.4)
    fig.tight_layout()
    save(fig, "fig1_residual_decay")


def fig_training(proto):
    names = list(proto["problems"].keys())
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.0), sharex=True)
    for ax, name, panel in zip(axes.flat, names, PANEL):
        entry = proto["problems"][name]
        ax.semilogy(entry["vqc"]["history"], color=OI["blue"],
                    linewidth=1.9, label="VQC (Adam, parameter-shift)",
                    zorder=3)
        ax.semilogy(entry["classical_adam"]["history"],
                    color=OI["vermillion"], linestyle="--", linewidth=1.7,
                    label="Classical Adam (identical $J$)", zorder=3)
        title = PROBLEM_LABELS[name].replace("\n", ", ")
        ax.set_title(f"{panel}  {title}", loc="left", fontweight="bold")
        ax.set_xlim(0, 200)
        ax.set_xticks([0, 50, 100, 150, 200])
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_formatter(NullFormatter())
        style_ax(ax)
    for ax in axes[1]:
        ax.set_xlabel("Iteration")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training cost $J$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.015), handlelength=2.6)
    fig.tight_layout()
    save(fig, "fig2_training_curves")


def fig_errors(proto):
    names = list(proto["problems"].keys())
    methods = [
        ("classical_rpsm_initial", "Classical RPSM", OI["grey"], "o"),
        ("vqc", "VQC refined", OI["blue"], "s"),
        ("classical_adam", "Classical Adam", OI["orange"], "^"),
        ("classical_lbfgsb", "Classical L-BFGS-B", OI["green"], "D"),
    ]
    fig, ax = plt.subplots(figsize=(7.3, 3.7))
    xpos = np.arange(len(names), dtype=float)
    offsets = np.linspace(-0.30, 0.30, len(methods))
    for (method, label, colour, mk), off in zip(methods, offsets):
        vals = []
        for name in names:
            entry = proto["problems"][name]
            summary = entry[method] if method == "classical_rpsm_initial" \
                else entry[method]["summary"]
            vals.append(summary["error_rms_vs_reference"])
        ax.scatter(xpos + off, vals, s=95, marker=mk, color=colour,
                   edgecolors="white", linewidths=0.9, label=label,
                   zorder=4)
    for i, x in enumerate(xpos):
        if i % 2 == 0:
            ax.axvspan(x - 0.5, x + 0.5, color="#F2F5F7", zorder=0)
    ax.set_yscale("log")
    ax.set_xticks(xpos)
    ax.set_xticklabels([PROBLEM_LABELS[n] for n in names])
    ax.set_xlim(-0.55, len(names) - 0.45)
    ax.set_ylabel("Error RMS vs reference (log scale)")
    ax.yaxis.set_minor_formatter(NullFormatter())
    style_ax(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4,
              handletextpad=0.25, columnspacing=1.3)
    fig.tight_layout()
    save(fig, "fig3_error_comparison")


def main():
    proto = json.loads((ROOT / "results" / "prototype" / "prototype.json").read_text())
    fig_truncation()
    fig_training(proto)
    fig_errors(proto)


if __name__ == "__main__":
    main()
