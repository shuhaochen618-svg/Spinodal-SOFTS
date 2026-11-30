"""Shared Publication Visual Design System, Reusable High-Craft Primitives, and Certified Data Loaders."""
from __future__ import annotations

import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Enforce low-thread memory-safe execution (< 85% system RAM at all times)
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.stats import gaussian_kde

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config import (
    CKPT_DIR,
    DQ_WIN_AH,
    FIGURES_DIR,
    HUST_CACHE_NPZ,
    INGEST_REPORT_JSON,
    MATR_CACHE_NPZ,
    NAION_CACHE_NPZ,
    PROJECT_ROOT,
    RESULTS_DIR,
    SNL_CACHE_NPZ,
    SPINODAL_BASIS_NPZ,
    STAGE1B_REPORT_JSON,
    STAGE2_AUDIT_JSON,
    TABLES_DIR,
)

# ==============================================================================
# UNIFIED HUE-FAMILY PALETTE (COLORBLIND-SAFE, ZERO RAINBOW CLUTTER)
# ==============================================================================
PALETTE: Dict[str, str] = {
    # Primary Hero Family (Oxford Navy -> Cobalt -> Ice)
    "ours": "#0F3D6E",
    "hinv": "#2B6CB0",
    "ours_soft": "#63B3ED",
    "ours_pale": "#EBF4FF",
    # Key Tree / Star-Core Challengers (Warm Copper & Golden Amber)
    "lightgbm": "#C86D25",
    "vanilla_softs": "#D9822B",
    "challenger_pale": "#FEF5EB",
    # Secondary Deep Time-Series Baselines (Controlled Teal / Slate / Violet Family)
    "bigru": "#3B7A8C",
    "timekan": "#1D7874",
    "timemixer": "#6B5B95",
    "patchtst": "#5C6BC0",
    "itransformer": "#7986CB",
    "rescnn1d": "#64748B",
    "dlinear": "#94A3B8",
    "ridge": "#CBD5E1",
    # Cohort Identity Colors
    "MATR": "#0F3D6E",
    "HUST": "#2B6CB0",
    "SNL": "#1D7874",
    "NAION": "#C86D25",
    # Strictly Semantic Callouts & Structural Surfaces
    "gain": "#2E9E44",
    "gain_bg": "#EBFBEE",
    "warn": "#C53030",
    "warn_bg": "#FFF5F5",
    "blind_fill": "#FDE8E8",
    "band_alt": "#F4F7FA",
    "ink": "#1A202C",
    "charcoal": "#2D3748",
    "muted": "#64748B",
    "grid": "#CBD5E1",
    "border": "#CBD5E0",
}

LATEX_CH_MAP: Dict[str, str] = {
    "U_tilde": "$\\tilde{U}$",
    "D1": "$D^{(1)}$",
    "D2": "$D^{(2)}$",
    "R_step": "$\\hat{R}_{\\mathrm{step}}$",
    "lambda_step": "$\\lambda_{\\mathrm{step}}$",
    "dT_rel": "$\\Delta T_{\\mathrm{rel}}$",
    "I_rel": "$I_{\\mathrm{rel}}$",
    "log_dt": "$\\ln(1+\\Delta t)$",
    "dI_dq": "$dI/dq$",
    "U_Gibbs_dev": "$U_{\\mathrm{Gibbs}}$",
    "eta_Gibbs": "$\\eta_{\\mathrm{Gibbs}}$",
    "T_exc": "$T_{\\mathrm{exc}}$",
    "M_T": "$M_T$",
}

TESLA_SESSION_LABELS: Dict[str, str] = {
    "Tesla_AC_5A_C17_w_cv": "AC 5A (C/17)",
    "Tesla_JB_6A_CEE16_C13_outside_w_cv": "Outdoor 6A (12°C)",
    "Tesla_AC_8A_C10_w_cv": "AC 8A (C/10)",
    "Tesla_AC_10A_C8_w_cv": "AC 10A (C/8)",
    "Tesla_AC_16A_C5_w_cv": "AC 16A (C/5)",
}

COHORT_CACHE_MAP: Dict[str, str] = {
    "MATR": MATR_CACHE_NPZ,
    "HUST": HUST_CACHE_NPZ,
    "SNL": SNL_CACHE_NPZ,
    "NAION": NAION_CACHE_NPZ,
}


def apply_nature_rcparams() -> None:
    """Apply clean sans-serif vector typography and minimalist axis styling."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
            "font.size": 7.3,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.titlepad": 5.5,
            "axes.labelsize": 7.3,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.color": PALETTE["charcoal"],
            "ytick.color": PALETTE["charcoal"],
            "legend.fontsize": 6.1,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": PALETTE["charcoal"],
            "axes.linewidth": 0.72,
            "xtick.major.width": 0.68,
            "ytick.major.width": 0.68,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


apply_nature_rcparams()


def format_channel_latex(raw_name: str) -> str:
    token = raw_name.split(" (")[0].strip()
    return LATEX_CH_MAP.get(token, token.replace("_", " "))


def format_clean_cell_id(raw_cid: str) -> str:
    s = str(raw_cid).replace(".pkl", "")
    if s.startswith("SNL_18650_LFP_"):
        parts = s.replace("SNL_18650_LFP_", "").split("_")
        if len(parts) >= 4:
            return f"SNL {parts[0].replace('C', '°C')} {parts[2]} ({parts[3]})"
    return s.replace("_", " ")


def format_model_short(raw_label: str) -> str:
    return (
        raw_label.replace(" + JA-CP", "")
        .replace("Spinodal-SOFTS (Ours)", "Ours (Full)")
        .replace("Spinodal-SOFTS (H_inv)", "Ours ($\\mathcal{H}_{\\mathrm{inv}}$)")
        .replace("(H_inv)", "($\\mathcal{H}_{\\mathrm{inv}}$)")
    )


def panel_tag(ax: plt.Axes, letter: str, x: float = -0.13, y: float = 1.06) -> None:
    """Place bold lowercase panel label (`a`..`f`) outside top-left of 2D axes."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PALETTE["ink"],
        clip_on=False,
    )


def panel_tag_3d(ax: Any, letter: str, x: float = 0.01, y: float = 0.96) -> None:
    """Place bold lowercase panel label (`a`..`f`) on 3D Axes3D using text2D."""
    ax.text2D(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PALETTE["ink"],
    )


def style_3d_axis(ax: Any, elev: float = 23.0, azim: float = -52.0) -> None:
    """Style a 3D matplotlib axis with ultra-clean white/ice panes and subtle gridlines."""
    ax.view_init(elev=elev, azim=azim)
    pane_rgb = (0.973, 0.980, 0.992, 0.85)
    for axis_obj in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis_obj.pane.set_facecolor(pane_rgb)
        axis_obj.pane.set_edgecolor("#E2E8F0")
        axis_obj._axinfo["grid"]["color"] = "#CBD5E1"
        axis_obj._axinfo["grid"]["linewidth"] = 0.45
        axis_obj._axinfo["grid"]["linestyle"] = ":"
    ax.tick_params(axis="both", which="major", labelsize=5.9, pad=0.5)
    ax.tick_params(axis="z", which="major", labelsize=5.9, pad=1.0)


def draw_callout_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    fg: str = "#1E6F34",
    bg: str = "#EBFBEE",
    ec: str = "#8CE99A",
    fontsize: float = 5.6,
    ha: str = "center",
    va: str = "center",
    use_axes_coords: bool = True,
) -> None:
    """Draw a rounded callout pill badge for relative % gains or statistical notes."""
    tr = ax.transAxes if use_axes_coords else ax.transData
    ax.text(
        x, y, text,
        transform=tr,
        fontsize=fontsize,
        fontweight="bold",
        color=fg,
        ha=ha,
        va=va,
        bbox={
            "boxstyle": "round,pad=0.20,rounding_size=0.35",
            "facecolor": bg,
            "edgecolor": ec,
            "linewidth": 0.6,
            "alpha": 0.95,
        },
        zorder=8,
    )


def draw_raincloud(
    ax: plt.Axes,
    datasets: Sequence[np.ndarray],
    positions: Sequence[float],
    colors: Sequence[str],
    horizontal: bool = True,
    violin_width: float = 0.36,
    jitter_width: float = 0.09,
    point_size: float = 5.5,
    point_alpha: float = 0.38,
    seed: int = 2026,
    clip_quantiles: Tuple[float, float] = (0.005, 0.992),
) -> None:
    """Render Nature-style Raincloud distributions (half-violin KDE + jittered scatter + median/IQR box)."""
    rng = np.random.RandomState(seed)
    for vals_raw, pos, col in zip(datasets, positions, colors):
        vals = np.asarray(vals_raw, dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 4:
            continue
        q_lo, q_hi = np.quantile(vals, clip_quantiles)
        grid = np.linspace(q_lo, q_hi, 120)
        if np.std(vals) > 1e-8:
            kde = gaussian_kde(vals, bw_method="scott")
            dens = kde(grid)
            dens = dens / (np.max(dens) + 1e-12) * violin_width
        else:
            dens = np.zeros_like(grid)

        q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        jit = rng.uniform(-jitter_width, jitter_width, size=len(vals))
        mask_vis = (vals >= q_lo) & (vals <= q_hi)

        if horizontal:
            ax.fill_between(grid, pos + 0.04, pos + 0.04 + dens, color=col, alpha=0.34, lw=0.0, zorder=3)
            ax.plot(grid, pos + 0.04 + dens, color=col, lw=0.95, zorder=4)
            ax.scatter(
                vals[mask_vis],
                np.full(np.sum(mask_vis), pos - 0.14) + jit[mask_vis],
                s=point_size,
                color=col,
                alpha=point_alpha,
                edgecolors="none",
                rasterized=True,
                zorder=2,
            )
            ax.plot([q25, q75], [pos + 0.01, pos + 0.01], color=PALETTE["ink"], lw=2.1, solid_capstyle="round", zorder=5)
            ax.scatter([med], [pos + 0.01], s=18, facecolor="white", edgecolor=PALETTE["ink"], linewidths=1.1, zorder=6)
        else:
            ax.fill_betweenx(grid, pos + 0.04, pos + 0.04 + dens, color=col, alpha=0.34, lw=0.0, zorder=3)
            ax.plot(pos + 0.04 + dens, grid, color=col, lw=0.95, zorder=4)
            ax.scatter(
                np.full(np.sum(mask_vis), pos - 0.14) + jit[mask_vis],
                vals[mask_vis],
                s=point_size,
                color=col,
                alpha=point_alpha,
                edgecolors="none",
                rasterized=True,
                zorder=2,
            )
            ax.plot([pos + 0.01, pos + 0.01], [q25, q75], color=PALETTE["ink"], lw=2.1, solid_capstyle="round", zorder=5)
            ax.scatter([pos + 0.01], [med], s=18, facecolor="white", edgecolor=PALETTE["ink"], linewidths=1.1, zorder=6)


def sig_star(delta_signed: float, p_boot: float) -> str:
    """Guarded significance marker: requires BOTH delta_signed < 0 (Ours improves) AND p_boot < 0.05."""
    if delta_signed >= 0.0:
        return ""
    if p_boot < 0.001:
        return "***"
    if p_boot < 0.01:
        return "**"
    if p_boot < 0.05:
        return "*"
    return ""


def load_csv_rows(filename: str) -> List[Dict[str, str]]:
    path = os.path.join(TABLES_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_per_cell_oof_metrics(models: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Compute exact 5-seed OOF per-cell RMSE, MAE, and coverage across all 298 physical cells."""
    oof_path = os.path.join(RESULTS_DIR, "stage3_oof_predictions.npz")
    out: Dict[str, Dict[str, Any]] = {
        m: {"cell_rmse": [], "cell_cov95": [], "cohort": [], "cell_id": [], "win_abs_err": []}
        for m in models
    }
    with np.load(oof_path, allow_pickle=False) as doof:
        for cohort, c_path in COHORT_CACHE_MAP.items():
            with np.load(c_path, allow_pickle=False) as dc:
                y_true = dc["y_soh"].astype(np.float64)
                cids = dc["cell_id"]
            uniq_cids = np.unique(cids)
            for m in models:
                pred_5s = doof[f"{cohort}_{m}_pred"].astype(np.float64)  # (5, N)
                lo_5s = doof[f"{cohort}_{m}_lo"].astype(np.float64)
                hi_5s = doof[f"{cohort}_{m}_hi"].astype(np.float64)
                pred_mean = np.mean(pred_5s, axis=0)
                out[m]["win_abs_err"].append(np.abs(y_true - pred_mean))
                cov_5s = ((y_true[None, :] >= lo_5s) & (y_true[None, :] <= hi_5s)).astype(np.float64) * 100.0
                for cid in uniq_cids:
                    mask = cids == cid
                    # Mean over 5 seeds of per-cell RMSE (matches Stage 3 cell-level evaluation!)
                    c_rmse_seeds = np.sqrt(np.mean((pred_5s[:, mask] - y_true[None, mask]) ** 2, axis=1))
                    c_cov_seeds = np.mean(cov_5s[:, mask], axis=1)
                    out[m]["cell_rmse"].append(float(np.mean(c_rmse_seeds)))
                    out[m]["cell_cov95"].append(float(np.mean(c_cov_seeds)))
                    out[m]["cohort"].append(cohort)
                    out[m]["cell_id"].append(str(cid))
    for m in models:
        out[m]["cell_rmse"] = np.asarray(out[m]["cell_rmse"], dtype=np.float64)
        out[m]["cell_cov95"] = np.asarray(out[m]["cell_cov95"], dtype=np.float64)
        out[m]["cohort"] = np.asarray(out[m]["cohort"])
        out[m]["win_abs_err"] = np.concatenate(out[m]["win_abs_err"], axis=0)
    return out


def save_pub_figure(
    fig: plt.Figure,
    stem: str,
    manifest_list: Optional[List[Dict[str, Any]]] = None,
    is_ga: bool = False,
    dpi: int = 450,
) -> Dict[str, Any]:
    """Export vector PDF, editable SVG (`svg.fonttype='none'`), and high-DPI PNG."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    pdf_p = os.path.join(FIGURES_DIR, f"{stem}.pdf")
    svg_p = os.path.join(FIGURES_DIR, f"{stem}.svg")
    png_p = os.path.join(FIGURES_DIR, f"{stem}.png")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    # Also sync immediately into 01_Submission_Packages/01_Applied_Energy/figures if present
    ae_figs = os.path.join(
        PROJECT_ROOT,
        "01_Submission_Packages",
        "01_Applied_Energy",
        "figures",
    )
    if os.path.isdir(ae_figs):
        import shutil
        shutil.copy2(pdf_p, os.path.join(ae_figs, f"{stem}.pdf"))
        shutil.copy2(png_p, os.path.join(ae_figs, f"{stem}.png"))

    entry = {
        "stem": stem,
        "is_graphical_abstract": is_ga,
        "pdf": pdf_p,
        "svg": svg_p,
        "png": png_p,
        "pdf_kb": round(os.path.getsize(pdf_p) / 1024.0, 1),
        "png_kb": round(os.path.getsize(png_p) / 1024.0, 1),
    }
    if manifest_list is not None:
        manifest_list.append(entry)
    print(f"  [SAVED] {stem} (.pdf={entry['pdf_kb']}KB, .png={entry['png_kb']}KB)", flush=True)
    return entry
