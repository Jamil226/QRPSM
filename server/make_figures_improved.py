#!/usr/bin/env python3
"""Generate modern, mathematically oriented 600 DPI PNG figures (no top captions).

Design language: SIAM / PRX Quantum / Quanta-inspired minimalism with STIX
serif mathematical typography, open precision axes, exact log-10 powers,
Cleveland lollipop drops, exponential complexity fits T(n) ~ 2^(gamma*n),
noise-scaling curves, and feasible-box coefficient-vector diagrams.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

IMP_ROOT = Path(__file__).resolve().parent
PKG_ROOT = IMP_ROOT.parents[0]
RES_BASE = PKG_ROOT / "gpu_run" / "results"
RES_IMP = IMP_ROOT / "results"
OUT = IMP_ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Restrained modern academic palette
INK = "#0F172A"
AXIS = "#1E293B"
MUTED = "#64748B"
HAIR = "#E2E8F0"

C_INIT = "#64748B"     # cool slate
C_BASE = "#94A3B8"     # steel grey
C_IMP = "#0D9488"      # Oxford teal (primary)
C_IMP_DK = "#0F766E"   # deep teal
C_IMP_LT = "#CCFBF1"   # airy teal wash
C_REF = "#1E3A8A"      # Prussian navy
C_PS = "#C2410C"       # muted vermilion
C_PS_LT = "#FFEDD5"    # soft vermilion wash
C_WARN = "#B91C1C"     # deep crimson

plt.rcParams.update({
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.titlepad": 8,
    "axes.labelsize": 10.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.size": 2.2,
    "ytick.minor.size": 2.2,
    "xtick.minor.width": 0.55,
    "ytick.minor.width": 0.55,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": HAIR,
    "legend.framealpha": 0.94,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def hair_grid(ax, y=True, x=False):
    ax.grid(False)
    if y:
        ax.yaxis.grid(True, which="major", color=HAIR, lw=0.65, ls="-", zorder=0)
        ax.yaxis.grid(True, which="minor", color="#F1F5F9", lw=0.45, ls=":", zorder=0)
    if x:
        ax.xaxis.grid(True, which="major", color=HAIR, lw=0.55, ls=":", zorder=0)
    ax.set_axisbelow(True)


def math_badge(ax, text, xy=(0.98, 0.94), ha="right", va="top",
               color=C_IMP_DK, bg="#F0FDFA", ec="#99F6E4"):
    ax.text(
        xy[0], xy[1], text, transform=ax.transAxes,
        ha=ha, va=va, fontsize=8.4, color=color,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=bg,
                  edgecolor=ec, lw=0.65, alpha=0.96),
        zorder=7,
    )


def sci_tex(val, digits=2):
    if val == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(val))))
    man = val / (10.0 ** exp)
    if digits == 1:
        return rf"{man:.1f}\!\times\!10^{{{exp}}}"
    return rf"{man:.2f}\!\times\!10^{{{exp}}}"


def fig1_ablation_before_after():
    base = json.loads((RES_BASE / "ablation_long.json").read_text())
    imp = json.loads((RES_IMP / "ablation_improved.json").read_text())

    titles = [
        r"(a)  Ex. 1: $\alpha=0.5,\;\beta=1.5,\;M=5$",
        r"(b)  Ex. 2: $\alpha=1.0,\;\beta=2.0,\;R=4$",
        r"(c)  Nonlinear: $\alpha=0.5,\;\beta=1.5,\;M=5$",
        r"(d)  Nonlinear: $\alpha=1.0,\;\beta=2.0,\;M=5$",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.1))
    for i, (ax, rb, ri, title) in enumerate(
            zip(axes.ravel(), base["runs"], imp["runs"], titles)):
        hair_grid(ax, y=True, x=True)
        hb = np.asarray(rb["vqc"]["history"], dtype=float)
        hi = np.asarray(ri["vqc_improved"]["history"], dtype=float)
        k0 = ri["vqc_improved"]["adam_end_idx"]
        j_ref = ri["classical_lbfgsb_ref"]["summary"]["cost"]
        ratio = hb[-1] / max(hi[-1], 1e-30)
        gap = abs(hi[-1] - j_ref)

        # Stage-2 polishing zone
        ax.axvspan(k0, len(hi) - 1, color=C_IMP_LT, alpha=0.35, zorder=1)
        ax.axvline(k0, color=C_IMP_DK, lw=0.8, ls=(0, (3, 2)), alpha=0.75, zorder=2)

        # Curves
        ax.semilogy(np.arange(len(hb)), hb, color=C_BASE, lw=1.55,
                    ls=(0, (4, 2)), label=rf"Baseline VQC: $J={sci_tex(hb[-1])}$", zorder=3)
        ax.semilogy(np.arange(len(hi)), hi, color=C_IMP, lw=1.9,
                    label=rf"Improved GPU VQC: $J={sci_tex(hi[-1])}$", zorder=4)
        ax.axhline(j_ref, color=C_REF, lw=1.1, ls=(0, (6, 2, 1.5, 2)),
                   label=rf"Ref. L-BFGS-B: $J={sci_tex(j_ref)}$", zorder=3)

        # Endpoint nodes
        ax.scatter([len(hb) - 1], [hb[-1]], s=24, color=C_BASE,
                   edgecolors="white", lw=0.6, zorder=5)
        ax.scatter([len(hi) - 1], [hi[-1]], s=34, color=C_IMP_DK,
                   edgecolors="white", lw=0.75, zorder=6)

        ax.text(k0 + max((len(hi) - 1 - k0) * 0.5, 48), 0.96,
                r"$\mathrm{L\text{-}BFGS\text{-}B}$",
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=7.3, color=C_IMP_DK)

        if hi[-1] < j_ref and (j_ref - hi[-1]) / max(j_ref, 1e-30) > 1e-3:
            badge_txt = rf"$\rho = {ratio:.1f}\times$  (beats ref.)"
        else:
            badge_txt = rf"$\rho = {ratio:.1f}\times,\;\Delta J = {sci_tex(gap, 1)}$"
        math_badge(ax, badge_txt, xy=(0.98, 0.95))

        ax.set_title(title, loc="left", color=INK)
        ax.set_xlim(-20, 1025)
        ax.set_xlabel(r"Iteration $k$  (Adam: $k \leq 200$, then L-BFGS-B)")
        ax.set_ylabel(r"Residual objective $J(\boldsymbol{\theta}_k)$")
        leg = ax.legend(loc="center right" if i in (0, 1) else "upper right",
                        bbox_to_anchor=(0.98, 0.64 if i in (0, 1) else 0.78),
                        fontsize=8.0, borderpad=0.45, handlelength=2.3)
        leg.get_frame().set_linewidth(0.6)

    fig.tight_layout(h_pad=1.9, w_pad=1.7)
    fig.savefig(OUT / "fig1_ablation_before_after.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig2_sweep_improvement():
    """Modern Cleveland lollipop / drop-diagram on log axis."""
    imp = json.loads((RES_IMP / "sweep_improved.json").read_text())
    ex1 = [r for r in imp["runs"] if r["problem"].startswith("ex1_")]
    nl = [r for r in imp["runs"] if r["problem"].startswith("nonlinear_")]

    def lbl(name):
        p = name.split("_")
        return rf"$({p[1].replace('alpha','')},\;{p[2].replace('beta','')})$"

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35), sharey=True)
    for ax, grp, title in [
        (axes[0], ex1, r"(a)  Example 1 — Linear Fractional ($M=5$)"),
        (axes[1], nl, r"(b)  Manufactured Nonlinear PDE ($M=5$)"),
    ]:
        hair_grid(ax, y=True, x=False)
        x = np.arange(len(grp))
        v_init = np.array([r["classical_rpsm_initial"]["cost"] for r in grp])
        v_base = np.array([r["baseline_vqc_cost"] for r in grp])
        v_imp = np.array([r["vqc_improved"]["summary"]["cost"] for r in grp])
        v_ref = np.array([r["classical_lbfgsb_ref"]["summary"]["cost"] for r in grp])

        # Vertical drop stems (init -> base -> improved)
        for xi, vi0, vb, vi, vr in zip(x, v_init, v_base, v_imp, v_ref):
            ax.plot([xi, xi], [vi, vi0], color=HAIR, lw=2.2, zorder=1)
            ax.annotate("", xy=(xi, vi * 1.38), xytext=(xi, vb * 0.85),
                        arrowprops=dict(arrowstyle="-|>", color=C_IMP, lw=1.35,
                                        shrinkA=0, shrinkB=0), zorder=2)

        ax.scatter(x, v_init, s=46, marker="s", color="white", edgecolors=C_INIT,
                   lw=1.35, label=r"Initial RPSM ($\mathbf{c}=\mathbf{1}$)", zorder=4)
        ax.scatter(x, v_base, s=56, marker="^", color=C_BASE, edgecolors=AXIS,
                   lw=0.65, label=r"Baseline VQC ($2\mathrm{L}$, $\mathrm{scale}=0.5$)", zorder=5)
        ax.scatter(x, v_imp, s=66, marker="o", color=C_IMP, edgecolors="white",
                   lw=0.8, label=r"Improved GPU VQC ($4\mathrm{L}$, adjoint)", zorder=6)
        ax.scatter(x + 0.14, v_ref, s=56, marker="D", color="white", edgecolors=C_REF,
                   lw=1.25, label=r"Ref. L-BFGS-B ($[0,2]^M$)", zorder=5)

        for xi, vi, vb in zip(x, v_imp, v_base):
            r = vb / max(vi, 1e-30)
            txt = rf"${r:.0f}\!\times$" if r >= 10 else rf"${r:.1f}\!\times$"
            ax.text(xi - 0.10, vi, txt, ha="right", va="center",
                    fontsize=8.2, color=C_IMP_DK, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="#F0FDFA",
                              edgecolor="#99F6E4", lw=0.55),
                    zorder=7)

        ax.set_yscale("log")
        ax.set_ylim(5e-10, 8.0)
        ax.set_xlim(-0.55, 3.55)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl(r["problem"]) for r in grp])
        ax.set_xlabel(r"Fractional order pair $(\alpha,\;\beta)$")
        ax.set_title(title, loc="left", color=INK)

    axes[0].set_ylabel(r"Final residual objective $J(\mathbf{c}^\star)$")
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper center", ncol=4,
                     bbox_to_anchor=(0.5, 1.07), fontsize=8.8,
                     columnspacing=1.5, handletextpad=0.5, borderpad=0.45)
    leg.get_frame().set_linewidth(0.6)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT / "fig2_sweep_improvement.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig3_scaling_and_adjoint():
    base_sc = json.loads((RES_BASE / "scaling.json").read_text())
    imp_sc = json.loads((RES_IMP / "scaling_improved.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.35))

    # (a) Scaling accuracy vs M
    hair_grid(ax1, y=True, x=True)
    Ms = np.array([r["n_coefficients"] for r in imp_sc["runs"]])
    c_init = np.array([r["classical_rpsm_initial"]["cost"] for r in imp_sc["runs"]])
    c_base = np.array([r["baseline_vqc_cost"] for r in imp_sc["runs"]])
    c_imp = np.array([r["vqc_improved"]["summary"]["cost"] for r in imp_sc["runs"]])
    c_ref = np.array([r["classical_lbfgsb_ref"]["summary"]["cost"] for r in imp_sc["runs"]])

    ax1.fill_between(Ms, c_imp, c_base, color=C_IMP_LT, alpha=0.42,
                     label=r"Eliminated truncation gap", zorder=1)
    ax1.plot(Ms, c_init, "s--", color=C_INIT, lw=1.45, ms=5.0,
             mfc="white", mew=1.2, label=r"Initial RPSM ($\mathbf{c}=\mathbf{1}$)", zorder=3)
    ax1.plot(Ms, c_base, "^--", color=C_BASE, lw=1.55, ms=5.6,
             mec=AXIS, mew=0.55, label=r"Baseline VQC ($2\mathrm{L}$, $\mathrm{scale}=0.5$)", zorder=3)
    ax1.plot(Ms, c_imp, "o-", color=C_IMP, lw=2.0, ms=6.0,
             mec="white", mew=0.75, label=r"Improved GPU VQC ($4\mathrm{L}$, $[0,2]^M$)", zorder=4)
    ax1.plot(Ms, c_ref, "x", color=C_REF, ms=8.5, mew=1.6, ls="none",
             label=r"Global box optimum $J^\star$", zorder=5)

    ax1.set_xticks(Ms)
    ax1.set_ylim(0.20, 1.44)
    ax1.set_xlabel(r"Number of basis terms / qubits $M$")
    ax1.set_ylabel(r"Final residual objective $J(\mathbf{c}^\star)$")
    ax1.set_title(r"(a)  Scaling Accuracy  ($\alpha=0.5,\;\beta=1.5$)", loc="left", color=INK)
    math_badge(ax1, r"$J^\star = 0.302415\;\;(\Delta J \leq 6.1\!\times\!10^{-8})$",
               xy=(0.98, 0.145), ha="right", va="bottom")
    leg1 = ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.65),
                      fontsize=8.1, borderpad=0.45, handlelength=2.2)
    leg1.get_frame().set_linewidth(0.6)

    # (b) Exponential runtime fit T(n) ~ 2^(gamma n) on GPU
    hair_grid(ax2, y=True, x=True)
    n_ps = np.array([g["n_qubits"] for g in base_sc["gradient_timing"]
                     + base_sc["gradient_timing_extended"]], dtype=float)
    t_ps = np.array([g["mean_seconds"] for g in base_sc["gradient_timing"]
                     + base_sc["gradient_timing_extended"]], dtype=float)
    n_adj = np.array([g["n_qubits"] for g in imp_sc["adjoint_gradient_timing"]], dtype=float)
    t_adj = np.array([g["mean_seconds"] for g in imp_sc["adjoint_gradient_timing"]], dtype=float)

    # Asymptotic fit for n >= 16 (statevector exponential regime)
    m_fit = n_adj >= 16
    sl_adj, ic_adj = np.polyfit(n_adj[m_fit], np.log2(t_adj[m_fit]), 1)
    n_line = np.linspace(15.5, 22.3, 60)
    ax2.semilogy(n_line, 2.0 ** (ic_adj + sl_adj * n_line),
                 color=C_IMP_DK, lw=1.0, ls=":", alpha=0.85,
                 label=rf"Fit: $T \propto 2^{{{sl_adj:.2f}n}}$ ($n \geq 16$)", zorder=2)

    ax2.fill_between(n_adj, t_adj, t_ps, color=C_PS_LT, alpha=0.45, zorder=1)
    ax2.semilogy(n_ps, t_ps, "^--", color=C_PS, lw=1.65, ms=5.6,
                 mec="white", mew=0.6, label=r"Param.-shift ($2\mathrm{L}$)", zorder=3)
    ax2.semilogy(n_adj, t_adj, "o-", color=C_IMP, lw=2.0, ms=5.8,
                 mec="white", mew=0.65, label=r"Adjoint ($4\mathrm{L}$, $2\times$ depth)", zorder=4)

    # Speedup vertical connector at n=16
    idx16 = list(n_adj.astype(int)).index(16)
    ratio16 = t_ps[idx16] / t_adj[idx16]
    ax2.annotate("", xy=(16, t_adj[idx16] * 1.12), xytext=(16, t_ps[idx16] * 0.89),
                 arrowprops=dict(arrowstyle="<->", color=AXIS, lw=1.05), zorder=5)
    ax2.annotate(
        rf"${ratio16:.1f}\times$ faster at $n=16$" + "\n" +
        rf"(${t_ps[idx16]:.2f}\,\mathrm{{s}} \rightarrow {t_adj[idx16]:.2f}\,\mathrm{{s}}$)",
        xy=(16, np.sqrt(t_ps[idx16] * t_adj[idx16])),
        xytext=(10.7, 0.0125),
        ha="center", va="center", fontsize=8.1, color=INK,
        arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=0.85,
                        connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white",
                  edgecolor=HAIR, lw=0.7, alpha=0.97),
        zorder=7,
    )

    ax2.set_xticks(n_adj.astype(int))
    ax2.set_ylim(6e-3, 12.0)
    ax2.set_xlabel(r"Qubits $n$")
    ax2.set_ylabel(r"Mean gradient time $T(n)$  [s]")
    ax2.set_title(r"(b)  Asymptotic Gradient Scaling (RTX 5000 Ada)", loc="left", color=INK)
    leg2 = ax2.legend(loc="upper left", fontsize=8.2, borderpad=0.45, handlelength=2.2)
    leg2.get_frame().set_linewidth(0.6)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "fig3_scaling_and_adjoint.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig4_noise_before_after():
    """Two-panel mathematical sensitivity plots: shot sampling & depolarising p."""
    imp_ns = json.loads((RES_IMP / "noise_improved.json").read_text())
    init_c = imp_ns["runs"][0]["classical_rpsm_initial"]["cost"]

    by_cfg = {(r["noise_config"]["shots"], r["noise_config"]["noise_p"]): r
              for r in imp_ns["runs"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.1, 4.25), sharey=True)

    # (a) Finite-shot sampling (p=0): ordered 1000, 10000, Exact (inf)
    hair_grid(ax1, y=True, x=True)
    x_sh = np.array([0, 1, 2])
    sh_keys = [(1000, 0.0), (10000, 0.0), (None, 0.0)]
    sh_lbl = [r"$10^{3}$", r"$10^{4}$", r"$\infty$ (exact)"]
    b_sh = np.array([by_cfg[k]["baseline_vqc_cost"] for k in sh_keys])
    i_sh = np.array([by_cfg[k]["vqc_improved"]["summary"]["cost"] for k in sh_keys])

    ax1.plot(x_sh, b_sh, "^--", color=C_BASE, lw=1.6, ms=6.2, mec=AXIS, mew=0.6,
             label=r"Baseline ($\mathrm{scale}=0.5$, 200 st.)", zorder=3)
    ax1.plot(x_sh, i_sh, "o-", color=C_IMP, lw=2.0, ms=6.4, mec="white", mew=0.7,
             label=r"Improved ($\mathrm{bound}=1.0$, 300 st.)", zorder=4)
    ax1.axhline(init_c, color=C_WARN, ls=(0, (5, 2)), lw=1.15,
                label=rf"Init. RPSM (${sci_tex(init_c)}$)", zorder=2)

    ax1.annotate(r"Variance $\propto \mathrm{bound}^2$" + "\n" + r"($4\times$ at $10^3$ shots)",
                 xy=(0, i_sh[0]), xytext=(0.45, 3.8e-3),
                 arrowprops=dict(arrowstyle="-|>", color=C_PS, lw=0.95),
                 fontsize=8.2, color=C_PS,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor=C_PS_LT,
                           edgecolor="#FDBA74", lw=0.6), zorder=6)

    ax1.set_xticks(x_sh)
    ax1.set_xticklabels(sh_lbl)
    ax1.set_xlim(-0.25, 2.25)
    ax1.set_xlabel(r"Measurement shots $N_{\mathrm{shots}}$  ($p = 0$)")
    ax1.set_ylabel(r"Final residual objective $J(\mathbf{c}^\star)$")
    ax1.set_title(r"(a)  Finite-Shot Sensitivity (Ex. 2)", loc="left", color=INK)
    ax1.legend(loc="upper right", fontsize=8.0, borderpad=0.45)

    # (b) Depolarising noise p = 0, 0.001, 0.01, 0.05
    hair_grid(ax2, y=True, x=True)
    ps = np.array([0.0, 0.001, 0.01, 0.05])
    x_p = np.arange(len(ps))
    b_p = np.array([by_cfg[(None, p)]["baseline_vqc_cost"] for p in ps])
    i_p = np.array([by_cfg[(None, p)]["vqc_improved"]["summary"]["cost"] for p in ps])

    ax2.fill_between(x_p, i_p, b_p, color=C_IMP_LT, alpha=0.45, zorder=1)
    ax2.plot(x_p, b_p, "^--", color=C_BASE, lw=1.6, ms=6.2, mec=AXIS, mew=0.6,
             label=r"Baseline ($\mathrm{scale}=0.5$)", zorder=3)
    ax2.plot(x_p, i_p, "o-", color=C_IMP, lw=2.0, ms=6.4, mec="white", mew=0.7,
             label=r"Improved ($\mathrm{bound}=1.0$, final $R_y$)", zorder=4)
    ax2.axhline(init_c, color=C_WARN, ls=(0, (5, 2)), lw=1.15, zorder=2)

    math_badge(ax2, r"Invariant: $J(p) \approx 7.79\!\times\!10^{-4}$" + "\n" +
               r"($-44\%$ at $p=0.05$)",
               xy=(0.98, 0.62), ha="right", va="center")

    ax2.set_yscale("log")
    ax2.set_ylim(5.8e-4, 1.4e-2)
    ax2.set_xticks(x_p)
    ax2.set_xticklabels([r"$0$", r"$10^{-3}$", r"$10^{-2}$", r"$5\!\times\!10^{-2}$"])
    ax2.set_xlim(-0.25, 3.25)
    ax2.set_xlabel(r"Depolarising probability $p$  ($N_{\mathrm{shots}}=\infty$)")
    ax2.set_title(r"(b)  Depolarising-Channel Robustness (Ex. 2)", loc="left", color=INK)
    ax2.legend(loc="upper left", fontsize=8.0, borderpad=0.45)

    fig.tight_layout(w_pad=1.9)
    fig.savefig(OUT / "fig4_noise_before_after.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig5_coefficient_spectrum():
    """Mathematical proof figure: learned c_r vs baseline asymmetric box bounds."""
    base = json.loads((RES_BASE / "ablation_long.json").read_text())
    imp = json.loads((RES_IMP / "ablation_improved.json").read_text())

    titles = [
        r"(a)  Ex. 1: $\alpha=0.5,\;\beta=1.5$",
        r"(b)  Ex. 2: $\alpha=1.0,\;\beta=2.0$",
        r"(c)  Nonlinear: $\alpha=0.5,\;\beta=1.5$",
        r"(d)  Nonlinear: $\alpha=1.0,\;\beta=2.0$",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8))
    for ax, rb, ri, title in zip(axes.ravel(), base["runs"], imp["runs"], titles):
        hair_grid(ax, y=True, x=False)
        R = ri["n_coefficients"]
        idx = np.arange(1, R + 1)
        z0 = np.asarray(rb["vqc"]["z0"], dtype=float)
        lo = 1.0 + 0.5 * (-1.0 - z0)
        hi = 1.0 + 0.5 * (1.0 - z0)
        c_b = np.asarray(rb["vqc"]["coeffs"], dtype=float)
        c_i = np.asarray(ri["vqc_improved"]["coeffs"], dtype=float)
        c_r = np.asarray(ri["classical_lbfgsb_ref"]["coeffs"], dtype=float)

        # Draw each qubit's restricted baseline feasible interval as a soft band
        for k, l_k, h_k in zip(idx, lo, hi):
            ax.plot([k - 0.14, k - 0.14], [l_k, h_k], color="#CBD5E1",
                    lw=8.0, solid_capstyle="butt", alpha=0.85,
                    label="Baseline reachable interval" if k == 1 else None, zorder=1)

        ax.axhline(1.0, color=C_INIT, ls=":", lw=1.0,
                   label=r"Classical RPSM ($c_r=1$)", zorder=2)

        ax.scatter(idx - 0.14, c_b, s=46, marker="^", color=C_BASE,
                   edgecolors=AXIS, lw=0.6, label=r"Baseline VQC $c_r$", zorder=4)
        ax.scatter(idx + 0.08, c_i, s=56, marker="o", color=C_IMP,
                   edgecolors="white", lw=0.75, label=r"Improved GPU VQC $c_r$", zorder=5)
        ax.scatter(idx + 0.22, c_r, s=52, marker="x", color=C_REF,
                   lw=1.5, label=r"Ref. L-BFGS-B $c_r^\star$", zorder=6)

        ax.set_xticks(idx)
        ax.set_xticklabels([rf"$c_{{{k}}}$" for k in idx])
        ax.set_xlim(0.45, R + 0.55)
        ax.set_ylim(-0.12, 2.15)
        ax.set_ylabel(r"Series coefficient $c_r$")
        ax.set_title(title, loc="left", color=INK)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper center", ncol=5,
                     bbox_to_anchor=(0.5, 1.045), fontsize=8.6,
                     columnspacing=1.3, handletextpad=0.45, borderpad=0.45)
    leg.get_frame().set_linewidth(0.6)

    fig.tight_layout(h_pad=1.8, w_pad=1.6)
    fig.savefig(OUT / "fig5_coefficient_spectrum.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for fn in [
        fig1_ablation_before_after,
        fig2_sweep_improvement,
        fig3_scaling_and_adjoint,
        fig4_noise_before_after,
        fig5_coefficient_spectrum,
    ]:
        fn()
    for p in sorted(OUT.glob("*.png")):
        print(f"wrote {p} ({p.stat().st_size} bytes)")
