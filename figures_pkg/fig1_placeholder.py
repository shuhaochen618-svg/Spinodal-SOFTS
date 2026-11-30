"""Figure 1: End-to-End Architecture & Four-Way Cell-Disjoint Workflow of Spinodal-SOFTS (`fig1_framework`)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from .style_and_data import (
    DQ_WIN_AH,
    PALETTE,
    STAGE2_AUDIT_JSON,
    apply_nature_rcparams,
    load_csv_rows,
    load_json_file,
    save_pub_figure,
)


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 0.85,
    r: float = 0.8,
    ls: str = "-",
    alpha: float = 1.0,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.18,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            alpha=alpha,
            zorder=zorder,
        )
    )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#334155",
    lw: float = 1.0,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 5,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>,head_length=3.8,head_width=2.3",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
    )


def make_fig1_framework_placeholder(manifest: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Generate publication-ready vector schematic of Spinodal-SOFTS (Modules 1-4 + 4-way cell-disjoint protocol)."""
    apply_nature_rcparams()
    st2 = load_json_file(STAGE2_AUDIT_JSON)
    t5_rows = load_csv_rows("table5_efficiency_sensitivity.csv")
    t5_ours = next(
        r for r in t5_rows
        if r["section"] == "5A_Model_Efficiency" and r["model_or_config"] == "Spinodal-SOFTS (Ours)"
    )
    n_params = int(st2["architecture_and_theorem_gates"]["n_params_full_model"])
    lat_ms = float(t5_ours["cpu_1t_jit_median_ms"])

    fig = plt.figure(figsize=(10.2, 5.15))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 54.0)
    ax.axis("off")

    # ==========================================================================
    # TOP PIPELINE ROW: Four Coordinated Modules (a -> b -> c -> d)
    # ==========================================================================
    col_specs = [
        ("a", 0.8, 19.4, "#F4F8FD", PALETTE["ours"], "Fixed-Charge Operational Snippet"),
        ("b", 21.6, 25.0, "#F0F7FF", PALETTE["hinv"], "SS-PC Operator & Sobolev Basis"),
        ("c", 48.0, 26.8, "#FFF8F1", PALETTE["lightgbm"], "Curvature-KAN STAD & Anchor"),
        ("d", 76.2, 23.0, "#F1FBF3", PALETTE["gain"], "JA-CP Interval Calibration"),
    ]
    for tag, x0, w, fc, ec, title in col_specs:
        _box(ax, x0, 14.8, w, 38.2, fc=fc, ec=ec, lw=0.95, r=1.0, zorder=1)
        ax.text(x0 + 1.0, 51.6, tag, fontsize=8.8, fontweight="bold", color=ec, va="top", ha="left", zorder=4)
        ax.text(x0 + 3.2, 51.4, title, fontsize=6.9, fontweight="bold", color=PALETTE["ink"], va="top", ha="left", zorder=4)

    # Inter-module arrows
    _arrow(ax, 20.3, 35.5, 21.5, 35.5, color=PALETTE["ours"], lw=1.25)
    _arrow(ax, 46.7, 35.5, 47.9, 35.5, color=PALETTE["hinv"], lw=1.25)
    _arrow(ax, 74.9, 35.5, 76.1, 35.5, color=PALETTE["lightgbm"], lw=1.25)

    # --- Panel a: Operational Snippet + Mini Schematic Waveform ---
    _box(ax, 1.9, 32.5, 17.2, 15.8, fc="white", ec=PALETTE["border"], lw=0.7, r=0.6, zorder=2)
    qx = np.linspace(0.0, 1.0, 60)
    # Schematic flat plateau + current step jump + constant offset delta_V
    v_clean = 39.2 + 1.2 * np.tanh((qx - 0.62) / 0.12) + 1.3 * (qx > 0.35)
    v_drift = v_clean + 1.65
    xs_w = 2.8 + qx * 15.4
    ax.plot(xs_w, v_clean, color=PALETTE["ours"], lw=1.35, zorder=4)
    ax.plot(xs_w, v_drift, color=PALETTE["warn"], lw=1.05, ls="--", zorder=4)
    ax.annotate("", xy=(6.4, 41.2), xytext=(6.4, 39.1), arrowprops={"arrowstyle": "<->", "color": PALETTE["warn"], "lw": 0.8}, zorder=5)
    ax.text(6.9, 40.2, "$+\\delta_V$", fontsize=5.8, fontweight="bold", color=PALETTE["warn"], va="center", zorder=5)
    ax.text(10.5, 46.8, "Raw $V(t), I(t), T(t), M_T$", fontsize=5.8, fontweight="bold", color=PALETTE["ink"], ha="center", va="center", zorder=5)
    ax.text(13.0, 34.0, "Step $\\Delta I$ + plateau", fontsize=5.4, color=PALETTE["muted"], ha="center", va="center", zorder=5)
    # Mini current step trace
    ax.plot([2.8, 8.2, 8.2, 18.2], [36.8, 36.8, 35.4, 35.4], color=PALETTE["hinv"], lw=0.9, alpha=0.85, zorder=4)

    _box(ax, 1.9, 16.5, 17.2, 14.0, fc="#EBF4FF", ec=PALETTE["ours"], lw=0.75, r=0.6, zorder=2)
    ax.text(
        10.5, 27.6, "End-of-Snippet Truncation",
        fontsize=6.0, fontweight="bold", color=PALETTE["ours"], ha="center", va="center", zorder=4,
    )
    ax.text(
        10.5, 21.8,
        "Fixed span $\\Delta Q_{\\mathrm{win}} < Q_{\\mathrm{nom}}$\n"
        "$\\mathrm{Var}(\\Delta Q_{\\mathrm{win}}) = 0$\n"
        "Unknown $\\mathrm{SOC}_0$, $0$ RPT inputs\n"
        "Monotonic raw discrete frames",
        fontsize=5.55, color=PALETTE["ink"], ha="center", va="center", linespacing=1.36, zorder=4,
    )
    _arrow(ax, 10.5, 32.3, 10.5, 30.8, color=PALETTE["ours"], lw=0.95)

    # --- Panel b: SS-PC Operator & Inner-Train Sobolev Modes ---
    _box(ax, 22.8, 39.2, 22.6, 9.2, fc="white", ec=PALETTE["hinv"], lw=0.75, r=0.6, zorder=2)
    ax.text(34.1, 46.5, "1. Step-Resistance & Prior Refinement", fontsize=5.9, fontweight="bold", color=PALETTE["ours"], ha="center", va="center", zorder=4)
    ax.text(
        34.1, 42.3,
        "$\\hat{R}_{\\mathrm{eff}} = \\lambda_{\\mathrm{step}}\\hat{R}_{\\mathrm{step}} + (1-\\lambda_{\\mathrm{step}})\\hat{R}_{\\mathrm{prior}}(\\mathbf{x}_{\\mathrm{phys}})$\n"
        "Nadaraya–Watson kernel $\\mathbf{K}$ on $N_q$ knots ($\\mathcal{L}_{\\mathrm{phys}}$)",
        fontsize=5.35, color=PALETTE["charcoal"], ha="center", va="center", linespacing=1.35, zorder=4,
    )

    _box(ax, 22.8, 26.8, 10.9, 10.4, fc="#EBF4FF", ec=PALETTE["ours"], lw=0.8, r=0.6, zorder=2)
    ax.text(28.25, 35.4, "$\\mathcal{H}_{\\mathrm{inv}}$ ($C_{\\mathrm{inv}}$ ch)", fontsize=6.0, fontweight="bold", color=PALETTE["ours"], ha="center", va="center", zorder=4)
    ax.text(
        28.25, 30.8,
        "$\\tilde{U}, D^{(1)}, D^{(2)}, \\hat{R}_{\\mathrm{eff}}$\n"
        "$\\lambda_{\\mathrm{step}}, \\Delta T, I, \\ln(1+\\Delta t), \\frac{\\mathrm{d}I}{\\mathrm{d}q}$\n"
        "Exact $\\delta_V$-invariant (Prop. 1a)",
        fontsize=5.0, color=PALETTE["ink"], ha="center", va="center", linespacing=1.30, zorder=4,
    )

    _box(ax, 34.5, 26.8, 10.9, 10.4, fc="#FFF3E0", ec=PALETTE["lightgbm"], lw=0.8, r=0.6, zorder=2)
    ax.text(39.95, 35.4, "$\\mathcal{H}_{\\mathrm{Gibbs}}$ ($C_{\\mathrm{Gibbs}}$ ch)", fontsize=6.0, fontweight="bold", color=PALETTE["lightgbm"], ha="center", va="center", zorder=4)
    ax.text(
        39.95, 30.8,
        "$\\tanh(U_{\\mathrm{dev}}), \\tanh(\\eta)$\n"
        "$T_{\\mathrm{exc}}, M_T$ + temp. gate\n"
        "Damped $g_{\\mathrm{Gibbs}}(\\|\\mathcal{J}_q\\|)$ (Prop. 1b)",
        fontsize=5.0, color=PALETTE["ink"], ha="center", va="center", linespacing=1.30, zorder=4,
    )
    _arrow(ax, 28.25, 39.0, 28.25, 37.4, color=PALETTE["ours"], lw=0.9)
    _arrow(ax, 39.95, 39.0, 39.95, 37.4, color=PALETTE["lightgbm"], lw=0.9)

    _box(ax, 22.8, 16.5, 22.6, 8.6, fc="white", ec=PALETTE["hinv"], lw=0.75, ls="--", r=0.6, zorder=2)
    ax.text(34.1, 23.4, "2. Inner-Train Sobolev Modes $\\mathbf{\\Psi}_{\\mathrm{CH}}$", fontsize=5.85, fontweight="bold", color=PALETTE["hinv"], ha="center", va="center", zorder=4)
    ax.text(
        34.1, 19.3,
        "SVD of $\\bar{\\mathbf{D}}^{(1)}\\mathbf{S}_{\\mathrm{CH}}^{1/2}$ ($\\mathbf{S}_{\\mathrm{CH}} = (\\mathbf{I}+\\ell_s^4\\mathbf{L}_2^\\top\\mathbf{L}_2)^{-1}$)\n"
        "Rank $K^*$ via Bai–Ng-inspired $\\mathrm{IC}_{p1}$ + $\\|\\mathcal{J}_q\\|$ proxy",
        fontsize=5.2, color=PALETTE["charcoal"], ha="center", va="center", linespacing=1.32, zorder=4,
    )
    _arrow(ax, 28.25, 26.6, 28.25, 25.3, color=PALETTE["hinv"], lw=0.85, ls="--")

    # --- Panel c: Curvature-KAN STAD Backbone & Gated Anchor ---
    _box(ax, 49.2, 41.2, 24.4, 7.2, fc="white", ec=PALETTE["ours"], lw=0.75, r=0.6, zorder=2)
    ax.text(61.4, 46.6, "Channel Token Embedding ($C \\times d_{\\mathrm{model}}$)", fontsize=5.85, fontweight="bold", color=PALETTE["ink"], ha="center", va="center", zorder=4)
    ax.text(61.4, 43.2, "$\\mathbf{S}^{(0)} = \\tilde{\\mathbf{X}}\\mathbf{W}_{\\mathrm{emb}} + \\beta_{\\mathrm{ch}}g_b(\\tilde{\\mathbf{X}}\\mathbf{\\Psi}_{\\mathrm{CH}}^\\top)\\mathbf{W}_{\\mathrm{basis}}$", fontsize=5.35, color=PALETTE["charcoal"], ha="center", va="center", zorder=4)

    _box(ax, 49.2, 27.6, 24.4, 11.8, fc="white", ec=PALETTE["lightgbm"], lw=0.85, r=0.6, zorder=2)
    ax.text(61.4, 37.6, "$L$ Curvature-KAN STAD Blocks ($\\mathcal{O}(C)$)", fontsize=5.9, fontweight="bold", color=PALETTE["lightgbm"], ha="center", va="center", zorder=4)
    ax.text(
        61.4, 32.3,
        "$\\mathbf{H}^{(\\ell)} = \\mathrm{MLP}_1(\\mathbf{S}) + \\gamma_{\\mathrm{kan}}\\mathbf{B}_3(\\mathbf{U})\\mathbf{W}_{\\mathrm{spline}}$ (zero-init)\n"
        "Obs.-biased pooling $\\pi_c(\\kappa_{\\mathrm{obs}})$ $\\to$ core $\\mathbf{c}^{(\\ell)}$\n"
        "Dispatch: $\\mathrm{LN}(\\mathbf{S} + \\mathrm{MLP}_2([\\mathbf{H}^{(\\ell)} \\,\\|\\, \\mathbf{c}^{(\\ell)}]))$",
        fontsize=5.2, color=PALETTE["ink"], ha="center", va="center", linespacing=1.35, zorder=4,
    )
    _arrow(ax, 61.4, 41.0, 61.4, 39.6, color=PALETTE["lightgbm"], lw=0.9)

    _box(ax, 49.2, 16.5, 24.4, 9.3, fc="#FEF5EB", ec=PALETTE["lightgbm"], lw=0.8, r=0.6, zorder=2)
    ax.text(61.4, 24.1, "Readout + Gated Linear Anchor & EMA", fontsize=5.85, fontweight="bold", color=PALETTE["ink"], ha="center", va="center", zorder=4)
    ax.text(
        61.4, 19.6,
        "$\\hat{y} = f_{\\mathrm{head}}([\\mathrm{vec}(\\mathbf{Z}), \\gamma_{\\mathrm{kan}}\\mathbf{x}_{\\mathrm{stat}}]) + \\gamma_{\\mathrm{kan}}\\alpha_{\\mathrm{anc}}y_{\\mathrm{anc}}$\n"
        "Validation-gated $\\alpha_{\\mathrm{anc}}$; causal $\\hat{\\mu}_k = \\mathrm{EMA}(\\hat{y}_k)$\n"
        "Composite Huber + $\\mathcal{L}_{\\mathrm{phys}}$ + spline loss",
        fontsize=5.15, color=PALETTE["charcoal"], ha="center", va="center", linespacing=1.30, zorder=4,
    )
    _arrow(ax, 61.4, 27.4, 61.4, 26.0, color=PALETTE["lightgbm"], lw=0.9)

    # --- Panel d: Split-Validation Cell-Balanced JA-CP ---
    _box(ax, 77.4, 38.6, 20.6, 9.8, fc="white", ec=PALETTE["gain"], lw=0.75, r=0.6, zorder=2)
    ax.text(87.7, 46.6, "Inverse-Slope Scale ($\\mathcal{C}_{\\mathrm{Val\\!-\\!Calib}}$)", fontsize=5.8, fontweight="bold", color=PALETTE["gain"], ha="center", va="center", zorder=4)
    ax.text(
        87.7, 42.1,
        "$\\hat{\\sigma}(J) = \\sigma_{\\mathrm{floor}} + \\alpha_J/(J + \\epsilon_J)^{\\nu}$\n"
        "Scores $s_i = |y_i - \\hat{\\mu}_i|/\\hat{\\sigma}(J_i)$\n"
        "$B$ ordered strata $\\mathcal{B}_1, \\ldots, \\mathcal{B}_B$ from $\\|\\mathcal{J}_q\\|$",
        fontsize=5.2, color=PALETTE["ink"], ha="center", va="center", linespacing=1.32, zorder=4,
    )

    _box(ax, 77.4, 26.8, 20.6, 9.8, fc="white", ec=PALETTE["gain"], lw=0.75, r=0.6, zorder=2)
    ax.text(87.7, 34.8, "Cell-Balanced Antitonic Pooling", fontsize=5.8, fontweight="bold", color=PALETTE["gain"], ha="center", va="center", zorder=4)
    ax.text(
        87.7, 30.3,
        "Equal cell weights $w_i = (N_{\\mathcal{B}}n_{c,\\mathcal{B}})^{-1}$\n"
        "Dispersion-adjusted $N_{\\mathrm{eff}}$ + PAVA pooling\n"
        "Ordered multipliers $q_1 \\geq \\ldots \\geq q_B > 0$",
        fontsize=5.2, color=PALETTE["ink"], ha="center", va="center", linespacing=1.32, zorder=4,
    )
    _arrow(ax, 87.7, 38.4, 87.7, 36.8, color=PALETTE["gain"], lw=0.9)

    _box(ax, 77.4, 16.5, 20.6, 8.6, fc="#EBFBEE", ec=PALETTE["gain"], lw=0.85, r=0.6, zorder=2)
    ax.text(87.7, 23.2, "Output Point Estimate & Interval", fontsize=5.85, fontweight="bold", color=PALETTE["ink"], ha="center", va="center", zorder=4)
    ax.text(
        87.7, 19.1,
        "$\\hat{C}_{1-\\alpha}(\\mathcal{W}) = \\hat{\\mu}(\\mathcal{W}) \\pm q_{b(J)}\\hat{\\sigma}(J)$\n"
        "Finite, non-increasing $W(J)$ (Prop. 2)",
        fontsize=5.25, color=PALETTE["charcoal"], ha="center", va="center", linespacing=1.35, zorder=4,
    )
    _arrow(ax, 87.7, 26.6, 87.7, 25.3, color=PALETTE["gain"], lw=0.9)

    # ==========================================================================
    # BOTTOM STRIP: Four-Way Pairwise-Disjoint Cell Partition Protocol
    # ==========================================================================
    _box(ax, 0.8, 1.0, 98.4, 12.0, fc="#F8FAFC", ec=PALETTE["charcoal"], lw=0.85, r=0.8, zorder=1)
    ax.text(
        2.0, 11.4,
        "Four-Way Pairwise-Disjoint Cell Partition ($\\mathcal{C}_a \\cap \\mathcal{C}_b = \\emptyset\\;\\forall a \\neq b$): Strict Role Separation",
        fontsize=6.4, fontweight="bold", color=PALETTE["ink"], ha="left", va="center", zorder=4,
    )

    roles = [
        (2.0, 22.8, "#EBF4FF", PALETTE["ours"], "1. Inner-Train ($\\mathcal{C}_{\\mathrm{Inner\\!-\\!Train}}$)",
         "Fits channel scaler, Sobolev modes $\\mathbf{\\Psi}_{\\mathrm{CH}}$,\nanchor weights, and network parameters"),
        (26.2, 22.8, "#F0F7FF", PALETTE["hinv"], "2. Val-Select ($\\mathcal{C}_{\\mathrm{Val\\!-\\!Select}}$)",
         "Selects early-stopping epoch, anchor $\\lambda_{\\mathrm{anc}}$,\nlinearity gate $\\alpha_{\\mathrm{anc}}$, and EMA $\\alpha_{\\mathrm{EMA}}$"),
        (50.4, 22.8, "#EBFBEE", PALETTE["gain"], "3. Val-Calib ($\\mathcal{C}_{\\mathrm{Val\\!-\\!Calib}}$)",
         "Frozen predictor & $\\alpha_{\\mathrm{EMA}}$; fits $\\hat{\\sigma}(J)$,\nstrata $(\\tau_b)$, and PAVA multipliers $q_b$"),
        (74.6, 23.4, "#FEF5EB", PALETTE["lightgbm"], "4. Outer-Test ($\\mathcal{C}_{\\mathrm{Outer\\!-\\!Test}}$)",
         "Held-out evaluation of OOF RMSE, PICP,\nMPIW, stress tests, and physical checks"),
    ]
    for rx, rw, rfc, rec, rtitle, rdesc in roles:
        _box(ax, rx, 2.0, rw, 7.6, fc=rfc, ec=rec, lw=0.75, r=0.55, zorder=2)
        ax.text(rx + rw / 2.0, 7.9, rtitle, fontsize=5.75, fontweight="bold", color=rec, ha="center", va="center", zorder=4)
        ax.text(rx + rw / 2.0, 4.4, rdesc, fontsize=5.15, color=PALETTE["ink"], ha="center", va="center", linespacing=1.28, zorder=4)

    _arrow(ax, 24.9, 5.8, 26.1, 5.8, color=PALETTE["charcoal"], lw=0.9)
    _arrow(ax, 49.1, 5.8, 50.3, 5.8, color=PALETTE["charcoal"], lw=0.9)
    _arrow(ax, 73.3, 5.8, 74.5, 5.8, color=PALETTE["charcoal"], lw=0.9)

    return save_pub_figure(fig, "fig1_framework", manifest)


if __name__ == "__main__":
    make_fig1_framework_placeholder()
