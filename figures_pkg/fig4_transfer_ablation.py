"""Figure 4: Cross-Protocol Transfer, Per-Cell Calibration Slopegraph, Progressive Ablations, Selectivity, Edge Pareto & Stability."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

from .style_and_data import (
    CKPT_DIR,
    HUST_CACHE_NPZ,
    MATR_CACHE_NPZ,
    PALETTE,
    apply_nature_rcparams,
    draw_callout_pill,
    format_model_short,
    load_csv_rows,
    panel_tag,
    save_pub_figure,
    sig_star,
)


def _compute_cross_protocol_cell_rmse() -> Dict[str, Dict[str, np.ndarray]]:
    """Compute exact 5-seed per-cell OOF RMSE from stage3_cross_protocol_oof.npz across HUST and MATR cells."""
    cross_npz = os.path.join(CKPT_DIR, "stage3_cross_protocol_oof.npz")
    stage_specs = [
        ("zs_ours", "zs_spinodal_full_pred"),
        ("fs_softs", "vanilla_softs_pred"),
        ("fs_lgbm", "lgbm_5cell_pred"),
        ("fs_ours", "spinodal_full_pred"),
    ]
    out: Dict[str, Dict[str, np.ndarray]] = {"MATR_to_HUST": {}, "HUST_to_MATR": {}}

    with np.load(cross_npz, allow_pickle=False) as dcross:
        for direction, cache_path in (("MATR_to_HUST", HUST_CACHE_NPZ), ("HUST_to_MATR", MATR_CACHE_NPZ)):
            with np.load(cache_path, allow_pickle=False) as dc:
                y_true = dc["y_soh"].astype(np.float64)
                cids = dc["cell_id"]
            uniq_cids = np.unique(cids)
            for st_key, suffix in stage_specs:
                pred_5s = dcross[f"{direction}_{suffix}"].astype(np.float64)
                cell_errs = np.empty(len(uniq_cids), dtype=np.float64)
                for idx_c, cid in enumerate(uniq_cids):
                    m = cids == cid
                    c_rmse_seeds = np.sqrt(np.mean((pred_5s[:, m] - y_true[None, m]) ** 2, axis=1))
                    cell_errs[idx_c] = float(np.mean(c_rmse_seeds))
                out[direction][st_key] = cell_errs
    return out


def make_fig4_transfer_ablations_and_edge_pareto(
    manifest: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Render Figure 4 (`a`--`f`): Bidirectional Transfer, Per-Cell Slopegraph, Ablations, Selectivity, Pareto & Surface."""
    apply_nature_rcparams()
    mpl.rcParams["hatch.linewidth"] = 0.48

    t2b_rows = load_csv_rows("table2b_cross_protocol_transfer.csv")
    t3_rows = load_csv_rows("table3_ablations.csv")
    t5_rows = load_csv_rows("table5_efficiency_sensitivity.csv")

    t3_map = {(r["cohort"], r["ablation_key"]): r for r in t3_rows}
    cross_cells = _compute_cross_protocol_cell_rmse()

    fig = plt.figure(figsize=(10.2, 7.80))
    gs_outer = GridSpec(3, 1, figure=fig, height_ratios=[1.06, 1.12, 1.06], hspace=0.49)
    gs_r0 = gs_outer[0].subgridspec(1, 2, width_ratios=[1.34, 1.0], wspace=0.33)
    gs_r1 = gs_outer[1].subgridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.34)
    gs_r2 = gs_outer[2].subgridspec(1, 2, width_ratios=[1.24, 1.0], wspace=0.33)

    # ==========================================================================
    # Panel a: Bidirectional Cross-Protocol & Cross-Polarity Transfer (0c vs 10c)
    # ==========================================================================
    ax_a = fig.add_subplot(gs_r0[0, 0])
    panel_tag(ax_a, "a", x=-0.10, y=1.06)

    m2h_zs = [r for r in t2b_rows if r["transfer_direction"] == "MATR_to_HUST" and r["protocol"].startswith("Zero-Shot")]
    m2h_fs = [r for r in t2b_rows if r["transfer_direction"] == "MATR_to_HUST" and r["protocol"].startswith("Few-Shot")]
    h2m_all = {
        (r["protocol"].startswith("Zero-Shot"), r["model"]): r
        for r in t2b_rows
        if r["transfer_direction"] == "HUST_to_MATR"
    }

    # Order Few-Shot models cleanly from highest to lowest MATR->HUST RMSE so Ours (Full) anchors right
    m2h_fs = sorted(m2h_fs, key=lambda r: float(r["rmse_pct"]), reverse=True)
    ordered_m2h = m2h_zs + m2h_fs
    n_zs = len(m2h_zs)
    n_tot_a = len(ordered_m2h)

    n_hust_target = int(m2h_fs[0]["n_target_test_cells"])
    n_matr_target = int(h2m_all[(False, m2h_fs[0]["model"])]["n_target_test_cells"])
    fs_match = re.search(r"(\d+)\s*(?:Target\s*)?Cells", m2h_fs[0]["protocol"])
    n_fewshot_cells = int(fs_match.group(1)) if fs_match else 10

    ax_a.axvspan(-0.52, n_zs - 0.50, color=PALETTE["band_alt"], alpha=0.95, zorder=0)
    ax_a.axvline(n_zs - 0.50, color=PALETTE["charcoal"], lw=0.85, ls="--", zorder=2)

    xa = np.arange(n_tot_a, dtype=np.float64)
    wa = 0.36

    vals_m2h = [float(r["rmse_pct"]) for r in ordered_m2h]
    stds_m2h = [float(r["rmse_seed_std"]) for r in ordered_m2h]
    rows_h2m = [h2m_all[(r["protocol"].startswith("Zero-Shot"), r["model"])] for r in ordered_m2h]
    vals_h2m = [float(r["rmse_pct"]) for r in rows_h2m]
    stds_h2m = [float(r["rmse_seed_std"]) for r in rows_h2m]

    b_m2h = ax_a.bar(
        xa - wa / 2.0,
        vals_m2h,
        width=wa * 0.90,
        yerr=stds_m2h,
        capsize=1.5,
        color=PALETTE["MATR"],
        edgecolor=PALETTE["ink"],
        linewidth=0.45,
        label=f"MATR Fast-Chg $\\to$ HUST Dis. ({n_hust_target}c)",
        error_kw={"lw": 0.6, "ecolor": PALETTE["charcoal"]},
        zorder=3,
    )
    b_h2m = ax_a.bar(
        xa + wa / 2.0,
        vals_h2m,
        width=wa * 0.90,
        yerr=stds_h2m,
        capsize=1.5,
        color=PALETTE["lightgbm"],
        edgecolor=PALETTE["ink"],
        linewidth=0.45,
        label=f"HUST 4-Stage Dis. $\\to$ MATR Chg. ({n_matr_target}c)",
        error_kw={"lw": 0.6, "ecolor": PALETTE["charcoal"]},
        zorder=3,
    )

    best_fs_m2h = min(vals_m2h[n_zs:])
    best_fs_h2m = min(vals_h2m[n_zs:])

    for idx_i in range(n_tot_a):
        rm = ordered_m2h[idx_i]
        rh = rows_h2m[idx_i]
        stm = sig_star(float(rm["delta_rmse_ours_minus_model_pct"]), float(rm["p_cluster_boot_10k"]))
        sth = sig_star(float(rh["delta_rmse_ours_minus_model_pct"]), float(rh["p_cluster_boot_10k"]))
        if idx_i >= n_zs and abs(vals_m2h[idx_i] - best_fs_m2h) < 1e-6:
            ax_a.text(
                b_m2h[idx_i].get_x() + b_m2h[idx_i].get_width() / 2.0,
                vals_m2h[idx_i] + stds_m2h[idx_i] + 0.18,
                "#1",
                ha="center",
                va="bottom",
                fontsize=5.6,
                fontweight="bold",
                color=PALETTE["MATR"],
            )
        elif stm:
            ax_a.text(
                b_m2h[idx_i].get_x() + b_m2h[idx_i].get_width() / 2.0,
                vals_m2h[idx_i] + stds_m2h[idx_i] + 0.12,
                stm,
                ha="center",
                va="bottom",
                fontsize=5.6,
                color=PALETTE["MATR"],
            )
        if idx_i >= n_zs and abs(vals_h2m[idx_i] - best_fs_h2m) < 1e-6:
            ax_a.text(
                b_h2m[idx_i].get_x() + b_h2m[idx_i].get_width() / 2.0,
                vals_h2m[idx_i] + stds_h2m[idx_i] + 0.18,
                "#1",
                ha="center",
                va="bottom",
                fontsize=5.6,
                fontweight="bold",
                color=PALETTE["lightgbm"],
            )
        elif sth:
            ax_a.text(
                b_h2m[idx_i].get_x() + b_h2m[idx_i].get_width() / 2.0,
                vals_h2m[idx_i] + stds_h2m[idx_i] + 0.12,
                sth,
                ha="center",
                va="bottom",
                fontsize=5.6,
                color=PALETTE["lightgbm"],
            )

    # Dynamic callout pill for Few-Shot MATR->HUST gain vs Vanilla SOFTS
    fs_ours_m2h = next(float(r["rmse_pct"]) for r in m2h_fs if "(Ours)" in r["model"])
    fs_softs_m2h = next(float(r["rmse_pct"]) for r in m2h_fs if "Vanilla SOFTS" in r["model"])
    gain_m2h_pct = (fs_ours_m2h - fs_softs_m2h) / fs_softs_m2h * 100.0

    ax_a.text(
        0.32,
        max(vals_m2h[:n_zs] + vals_h2m[:n_zs]) + 2.45,
        "0-Cell\nZero-Shot",
        ha="center",
        va="center",
        fontsize=5.7,
        fontweight="bold",
        color=PALETTE["charcoal"],
    )
    draw_callout_pill(
        ax_a,
        x=float(n_tot_a - 1.55),
        y=max(vals_m2h[n_zs:] + vals_h2m[n_zs:]) + 2.15,
        text=f"{n_fewshot_cells}-Cell Calib: {gain_m2h_pct:.1f}% vs SOFTS (M$\\to$H)",
        fg="#1E6F34",
        bg=PALETTE["gain_bg"],
        ec="#8CE99A",
        fontsize=5.6,
        use_axes_coords=False,
    )

    x_labels_a = []
    for r in ordered_m2h:
        s = format_model_short(r["model"]).replace(" (Zero-Shot)", "")
        if r["protocol"].startswith("Zero-Shot"):
            s = f"0c {s}"
        x_labels_a.append(s)

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(x_labels_a, rotation=20, ha="right", fontsize=5.9)
    ax_a.set_xlim(-0.55, n_tot_a - 0.42)
    ax_a.set_ylim(0.0, max(vals_m2h + vals_h2m) * 1.42)
    ax_a.set_ylabel("Target Test SOH RMSE (pp)")
    ax_a.set_title(f"Cross-Polarity Transfer (0c vs. {n_fewshot_cells}c Budget: 5Tr/2Val/3Cal)")
    ax_a.legend(loc="upper right", fontsize=5.6, handlelength=1.2, labelspacing=0.22)
    ax_a.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel b: Per-Cell Cross-Polarity Calibration Slopegraph / Paired Distribution
    # ==========================================================================
    ax_b = fig.add_subplot(gs_r0[0, 1])
    panel_tag(ax_b, "b", x=-0.16, y=1.06)

    st_keys = ["zs_ours", "fs_softs", "fs_lgbm", "fs_ours"]
    st_labels = [
        "0-Cell\nOurs",
        f"{n_fewshot_cells}c\nVan. SOFTS",
        f"{n_fewshot_cells}c\nLightGBM",
        f"{n_fewshot_cells}c\nOurs (Full)",
    ]
    xb = np.arange(len(st_keys), dtype=np.float64)

    # Plot individual paired cell trajectories for MATR->HUST (77 physical cells) + HUST->MATR subsample/all
    hust_mat = np.column_stack([cross_cells["MATR_to_HUST"][k] for k in st_keys])
    matr_mat = np.column_stack([cross_cells["HUST_to_MATR"][k] for k in st_keys])

    y_cap = float(np.percentile(np.concatenate([hust_mat.ravel(), matr_mat.ravel()]), 96.5)) * 1.16

    # Individual paired lines (77 HUST cells in soft cobalt, 169 MATR cells in soft warm amber)
    for row_vals in matr_mat:
        ax_b.plot(xb + 0.05, np.minimum(row_vals, y_cap * 0.98), color=PALETTE["lightgbm"], lw=0.40, alpha=0.10, zorder=1)
    for row_vals in hust_mat:
        ax_b.plot(xb - 0.05, np.minimum(row_vals, y_cap * 0.98), color=PALETTE["hinv"], lw=0.52, alpha=0.20, zorder=2)

    # Overlay bold median trajectories + vertical IQR error bars for both directions
    for dir_key, mat_c, col_m, mk_m, x_shift, lbl_m in [
        ("MATR_to_HUST", hust_mat, PALETTE["MATR"], "o", -0.07, f"M$\\to$H ({len(hust_mat)}c Med/IQR)"),
        ("HUST_to_MATR", matr_mat, PALETTE["lightgbm"], "s", +0.07, f"H$\\to$M ({len(matr_mat)}c Med/IQR)"),
    ]:
        meds = np.median(mat_c, axis=0)
        q25 = np.percentile(mat_c, 25.0, axis=0)
        q75 = np.percentile(mat_c, 75.0, axis=0)
        ax_b.plot(xb + x_shift, meds, ls="-", lw=1.75, color=col_m, zorder=5)
        ax_b.errorbar(
            xb + x_shift,
            meds,
            yerr=[meds - q25, q75 - meds],
            fmt=mk_m,
            color=col_m,
            mfc="white" if dir_key == "HUST_to_MATR" else col_m,
            mec=col_m,
            mew=1.1,
            ms=4.3,
            lw=1.15,
            capsize=2.0,
            label=lbl_m,
            zorder=6,
        )

    # Annotate exact 0-Cell -> 10-Cell Ours median calibration drop
    med_m2h_0 = float(np.median(hust_mat[:, 0]))
    med_m2h_10 = float(np.median(hust_mat[:, 3]))
    med_h2m_0 = float(np.median(matr_mat[:, 0]))
    med_h2m_10 = float(np.median(matr_mat[:, 3]))
    draw_callout_pill(
        ax_b,
        x=0.98,
        y=0.97,
        text=f"Med M$\\to$H: {med_m2h_0:.1f}$\\to${med_m2h_10:.2f}%\nMed H$\\to$M: {med_h2m_0:.1f}$\\to${med_h2m_10:.2f}%",
        fg=PALETTE["ours"],
        bg=PALETTE["ours_pale"],
        ec=PALETTE["hinv"],
        fontsize=5.45,
        ha="right",
        va="top",
        use_axes_coords=True,
    )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(st_labels, fontsize=5.9)
    ax_b.set_xlim(-0.38, len(st_keys) - 0.62)
    ax_b.set_ylim(0.0, y_cap * 1.26)
    ax_b.set_ylabel("Per-Cell OOF SOH RMSE (%)")
    ax_b.set_title("Paired Per-Cell Cross-Polarity Calibration")
    ax_b.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        fontsize=5.45,
        handlelength=1.1,
        labelspacing=0.16,
        borderpad=0.22,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["border"],
        framealpha=0.94,
    )
    ax_b.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=0)

    # ==========================================================================
    # Panel c: 4-Cohort 5-Seed Progressive Mechanism Ablation (Hatch-Encoded)
    # ==========================================================================
    ax_c = fig.add_subplot(gs_r1[0, 0])
    panel_tag(ax_c, "c", x=-0.26, y=1.06)

    # (ablation_key, display_label, hatch_pattern, mechanism_family)
    ab_specs: List[Tuple[str, str, str, str]] = [
        ("wo_sspc", "w/o SS-PC ($X_{\\mathrm{time}}$)", "///", "SS-PC / Prior"),
        ("wo_rprior", "w/o $\\hat{R}_{\\mathrm{prior}}$ Refinement", "///", "SS-PC / Prior"),
        ("wo_curv", "w/o Curvature ($D^{(1)},D^{(2)}=0$)", "...", "Curvature / Basis"),
        ("wo_basis", "w/o Sobolev Basis $\\mathbf{\\Psi}_{\\mathrm{CH}}$", "...", "Curvature / Basis"),
        ("wo_obsgate", "w/o ObsGate ($\\eta_{\\mathrm{obs}}=0$)", "xxx", "Obs. Routing"),
        ("wo_kan", "w/o Curvature-KAN ($\\gamma_{\\mathrm{kan}}=0$)", "", "KAN / Baseline"),
        ("degen_13ch", "13-Ch Baseline Reduction", "", "KAN / Baseline"),
    ]
    n_ab = len(ab_specs)
    yc = np.arange(n_ab, dtype=np.float64)[::-1]
    hc_bar = 0.195

    for idx_r, yi in enumerate(yc):
        if idx_r % 2 == 1:
            ax_c.axhspan(yi - 0.5, yi + 0.5, color=PALETTE["band_alt"], alpha=0.80, zorder=0)

    ax_c.axvline(0.0, color=PALETTE["ink"], lw=0.85, ls="--", zorder=2)

    cohort_ab_specs = [
        ("MATR", PALETTE["MATR"], "MATR (Iso. LFP)"),
        ("HUST", PALETTE["HUST"], "HUST (Dyn. LFP)"),
        ("SNL", PALETTE["SNL"], "SNL (120s LFP)"),
        ("NAION", PALETTE["NAION"], "Na-ion (Sloping)"),
    ]

    min_deg, max_deg = 0.0, 0.0
    for ci_idx, (cname, col_c, _) in enumerate(cohort_ab_specs):
        y_offsets = yc + (1.5 - ci_idx) * hc_bar
        for yi_pos, (ak, _, h_pat, _) in zip(y_offsets, ab_specs):
            # RMSE_Variant - RMSE_Full = -delta_rmse_full_minus_variant_pct (>0 means removing module hurts!)
            deg_val = -float(t3_map[(cname, ak)]["delta_rmse_full_minus_variant_pct"])
            min_deg = min(min_deg, deg_val)
            max_deg = max(max_deg, deg_val)
            ax_c.barh(
                yi_pos,
                deg_val,
                height=hc_bar * 0.88,
                color=col_c,
                alpha=0.88,
                edgecolor="white" if h_pat else PALETTE["ink"],
                linewidth=0.35 if h_pat else 0.25,
                hatch=h_pat,
                zorder=3,
            )

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([lbl for _, lbl, _, _ in ab_specs], fontsize=5.95)
    ax_c.set_xlim(min_deg - 0.14, max_deg + 0.22)
    ax_c.set_ylim(-0.56, n_ab - 0.44)
    ax_c.set_xlabel("$\\mathrm{RMSE}_{\\mathrm{Abl}} - \\mathrm{RMSE}_{\\mathrm{Full}}$ (pp SOH) [$>0$: higher error without module]")
    ax_c.set_title("4-Cohort 5-Seed Component Ablation")
    ax_c.grid(axis="x", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    cohort_handles = [Patch(facecolor=col_c, edgecolor=PALETTE["ink"], lw=0.3, label=clbl) for _, col_c, clbl in cohort_ab_specs]
    hatch_handles = [
        Patch(facecolor="#E2E8F0", edgecolor=PALETTE["charcoal"], lw=0.45, hatch="///", label="SS-PC/Prior"),
        Patch(facecolor="#E2E8F0", edgecolor=PALETTE["charcoal"], lw=0.45, hatch="...", label="Curv./Basis"),
        Patch(facecolor="#E2E8F0", edgecolor=PALETTE["charcoal"], lw=0.45, hatch="xxx", label="Routing"),
        Patch(facecolor="#E2E8F0", edgecolor=PALETTE["charcoal"], lw=0.45, hatch="", label="KAN/Base."),
    ]
    leg_c1 = ax_c.legend(
        handles=cohort_handles,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.02),
        fontsize=5.55,
        handlelength=1.1,
        labelspacing=0.18,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["border"],
        framealpha=0.94,
    )
    ax_c.add_artist(leg_c1)
    ax_c.legend(
        handles=hatch_handles,
        loc="center right",
        bbox_to_anchor=(0.99, 0.54),
        title="Mechanism Family",
        title_fontsize=5.55,
        fontsize=5.5,
        handlelength=1.2,
        labelspacing=0.18,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["border"],
        framealpha=0.94,
    )

    # ==========================================================================
    # Panel d: Chemistry & Chamber Selectivity Contrast (Anchor & ObsGate)
    # ==========================================================================
    ax_d = fig.add_subplot(gs_r1[0, 1])
    panel_tag(ax_d, "d", x=-0.16, y=1.06)

    cohorts_d = [
        ("MATR", "MATR\n(Iso. 30°C\nLFP)"),
        ("HUST", "HUST\n(4-Stage\nLFP)"),
        ("SNL", "SNL\n(Multi-$T$\nLFP)"),
        ("NAION", "Na-ion\n(Sloping\nControl)"),
    ]
    xd = np.arange(len(cohorts_d), dtype=np.float64)
    wd = 0.34

    # Shade Flat Two-Phase LFP zone vs Sloping Single-Phase zone
    ax_d.axvspan(-0.48, 2.48, color=PALETTE["ours_pale"], alpha=0.45, zorder=0)
    ax_d.axvspan(2.52, 3.48, color=PALETTE["challenger_pale"], alpha=0.65, zorder=0)
    ax_d.axvline(2.50, color=PALETTE["charcoal"], lw=0.80, ls="--", zorder=2)
    ax_d.axhline(0.0, color=PALETTE["ink"], lw=0.80, ls="-", zorder=2)

    anc_deg = [-float(t3_map[(c, "wo_anchor")]["delta_rmse_full_minus_variant_pct"]) for c, _ in cohorts_d]
    obs_deg = [-float(t3_map[(c, "wo_obsgate")]["delta_rmse_full_minus_variant_pct"]) for c, _ in cohorts_d]

    b_anc = ax_d.bar(
        xd - wd / 2.0,
        anc_deg,
        width=wd * 0.90,
        color=PALETTE["ours"],
        edgecolor=PALETTE["ink"],
        linewidth=0.5,
        label="w/o Physics Anchor ($\\alpha_{\\mathrm{anc}}=0$)",
        zorder=4,
    )
    b_obs = ax_d.bar(
        xd + wd / 2.0,
        obs_deg,
        width=wd * 0.90,
        color=PALETTE["lightgbm"],
        edgecolor=PALETTE["ink"],
        linewidth=0.5,
        hatch="xxx",
        label="w/o ObsGate Routing ($\\eta_{\\mathrm{obs}}=0$)",
        zorder=4,
    )

    # Annotate exact 0.000% LFP selectivity & sloping NA-ion blowup + ObsGate chamber contrast
    for idx_c, (c_code, _) in enumerate(cohorts_d):
        av = anc_deg[idx_c]
        ov = obs_deg[idx_c]
        p_anc = float(t3_map[(c_code, "wo_anchor")]["p_cluster_boot_10k"])
        p_obs = float(t3_map[(c_code, "wo_obsgate")]["p_cluster_boot_10k"])
        st_a = sig_star(-av, p_anc)
        st_o = sig_star(-ov, p_obs)

        if abs(av) < 1e-6:
            ax_d.text(
                b_anc[idx_c].get_x() + b_anc[idx_c].get_width() / 2.0,
                0.025,
                "0.000",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=5.55,
                fontweight="bold",
                color=PALETTE["ours"],
            )
        else:
            ax_d.text(
                b_anc[idx_c].get_x() + b_anc[idx_c].get_width() / 2.0,
                av + 0.025,
                f"+{av:.2f}{st_a}",
                ha="center",
                va="bottom",
                fontsize=5.6,
                fontweight="bold",
                color=PALETTE["ours"],
            )

        if ov >= 0.0:
            ax_d.text(
                b_obs[idx_c].get_x() + b_obs[idx_c].get_width() / 2.0,
                ov + 0.025,
                f"+{ov:.2f}{st_o}",
                ha="center",
                va="bottom",
                fontsize=5.55,
                fontweight="bold",
                color=PALETTE["lightgbm"],
            )
        else:
            ax_d.text(
                b_obs[idx_c].get_x() + b_obs[idx_c].get_width() / 2.0,
                ov - 0.025,
                f"{ov:.2f}",
                ha="center",
                va="top",
                fontsize=5.55,
                color=PALETTE["charcoal"],
            )

    ax_d.text(
        1.0,
        max(anc_deg + obs_deg) * 1.33,
        "Flat Two-Phase LFP ($\\alpha_{\\mathrm{anc}}=0$)",
        ha="center",
        va="center",
        fontsize=5.6,
        fontweight="bold",
        color=PALETTE["ours"],
    )
    ax_d.text(
        3.0,
        max(anc_deg + obs_deg) * 1.33,
        "Sloping\nNa-ion",
        ha="center",
        va="center",
        fontsize=5.6,
        fontweight="bold",
        color=PALETTE["lightgbm"],
    )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl in cohorts_d], fontsize=5.8)
    ax_d.set_xlim(-0.50, 3.50)
    ax_d.set_ylim(min(obs_deg) * 1.56, max(anc_deg + obs_deg) * 1.52)
    ax_d.set_ylabel("$\\mathrm{RMSE}_{\\mathrm{Abl}} - \\mathrm{RMSE}_{\\mathrm{Full}}$ (pp)")
    ax_d.set_title("Anchor & Temperature-Gate Contrast")
    ax_d.legend(
        loc="lower right",
        fontsize=5.5,
        handlelength=1.15,
        labelspacing=0.20,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["border"],
        framealpha=0.94,
    )
    ax_d.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel e: Edge BMS 1-Thread CPU Latency-Accuracy Pareto (JIT + Eager)
    # ==========================================================================
    ax_e = fig.add_subplot(gs_r2[0, 0])
    panel_tag(ax_e, "e", x=-0.12, y=1.06)

    eff_rows = [
        r for r in t5_rows if r["section"] == "5A_Model_Efficiency" and r["model_or_config"] != "Ridge + JA-CP"
    ]
    ridge_row = next(r for r in t5_rows if r["section"] == "5A_Model_Efficiency" and r["model_or_config"] == "Ridge + JA-CP")

    budget_ms = 1.50
    ax_e.axvspan(0.023, budget_ms, color=PALETTE["gain_bg"], alpha=0.42, zorder=0)
    ax_e.axvline(budget_ms, color=PALETTE["gain"], lw=1.05, ls="--", zorder=2)
    ax_e.text(
        budget_ms * 1.07,
        1.555,
        f"Reference\n{budget_ms:.1f} ms Line",
        fontsize=5.6,
        fontweight="bold",
        color="#1E6F34",
        ha="left",
        va="bottom",
    )

    # Compute Pareto-optimal JIT frontier dynamically
    jit_pts = sorted([(float(r["cpu_1t_jit_median_ms"]), float(r["rmse_flat_B1_pct"])) for r in eff_rows])
    pareto_x, pareto_y = [], []
    best_so_far = 1e9
    for lx, by in jit_pts:
        if by < best_so_far - 1e-9:
            pareto_x.append(lx)
            pareto_y.append(by)
            best_so_far = by
    ax_e.step(pareto_x, pareto_y, where="post", color=PALETTE["ours"], lw=1.15, ls="-.", alpha=0.75, zorder=2)

    # Carefully tuned non-overlapping label offsets (in points relative to JIT bubble)
    pareto_label_offsets: Dict[str, Tuple[float, float, str]] = {
        "Spinodal-SOFTS (Ours)": (-8.0, -10.5, "right"),
        "Spinodal-SOFTS (H_inv)": (-8.0, 6.5, "right"),
        "BiGRU + JA-CP": (-6.0, 8.0, "right"),
        "LightGBM + JA-CP": (6.5, -8.5, "left"),
        "TimeKAN + JA-CP": (-7.5, -8.5, "right"),
        "Vanilla SOFTS + JA-CP": (-7.5, 5.5, "right"),
        "PatchTST + JA-CP": (7.5, 5.5, "left"),
        "TimeMixer + JA-CP": (-6.5, 13.5, "right"),
        "1D-ResCNN + JA-CP": (7.0, 4.5, "left"),
        "iTransformer + JA-CP": (-7.0, 4.0, "right"),
        "DLinear + JA-CP": (-2.0, -10.5, "left"),
    }

    for r in eff_rows:
        m_lbl = r["model_or_config"]
        lat_jit = float(r["cpu_1t_jit_median_ms"])
        lat_eag = float(r["cpu_1t_eager_median_ms"])
        b1_err = float(r["rmse_flat_B1_pct"])
        n_par = float(r["n_params"])

        if "(Ours)" in m_lbl:
            col_p = PALETTE["ours"]
        elif "H_inv" in m_lbl:
            col_p = PALETTE["hinv"]
        elif "LightGBM" in m_lbl:
            col_p = PALETTE["lightgbm"]
        elif "Vanilla SOFTS" in m_lbl:
            col_p = PALETTE["vanilla_softs"]
        elif "BiGRU" in m_lbl:
            col_p = PALETTE["bigru"]
        elif "TimeKAN" in m_lbl:
            col_p = PALETTE["timekan"]
        else:
            col_p = PALETTE["rescnn1d"]

        is_ours = "Spinodal-SOFTS" in m_lbl
        bubble_s = max(24.0, n_par / 1100.0)

        # Connector from Python Eager latency to TorchScript JIT latency (log-scale separation threshold)
        if abs(np.log10(lat_eag / max(lat_jit, 1e-6))) > 0.06:
            ax_e.plot([lat_jit, lat_eag], [b1_err, b1_err], color=col_p, lw=0.80, ls=":", alpha=0.75, zorder=3)
            ax_e.scatter(
                [lat_eag],
                [b1_err],
                s=15.0,
                facecolors="white",
                edgecolors=col_p,
                linewidths=0.85,
                zorder=4,
            )

        ax_e.scatter(
            [lat_jit],
            [b1_err],
            s=bubble_s,
            color=col_p,
            alpha=0.90 if is_ours else 0.78,
            edgecolors=PALETTE["ink"],
            linewidths=0.70 if is_ours else 0.50,
            zorder=5 if is_ours else 4,
        )

        dx, dy, ha_lbl = pareto_label_offsets.get(m_lbl, (6.0, 3.0, "left"))
        arr_kw = (
            {"arrowstyle": "-", "lw": 0.45, "color": PALETTE["muted"], "shrinkA": 0, "shrinkB": 3}
            if abs(dy) > 12.0
            else None
        )
        ax_e.annotate(
            format_model_short(m_lbl),
            (lat_jit, b1_err),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha_lbl,
            va="center",
            fontsize=5.6,
            fontweight="bold" if is_ours else "normal",
            color=col_p if is_ours else PALETTE["ink"],
            arrowprops=arr_kw,
            zorder=6,
        )

    # Truthful off-scale note for linear Ridge baseline
    ax_e.text(
        0.027,
        1.896,
        f"Note: Linear Ridge ({float(ridge_row['rmse_flat_B1_pct']):.2f}% $\\mathcal{{B}}_1$, {float(ridge_row['cpu_1t_jit_median_ms']):.4f} ms) off-scale $\\uparrow$",
        fontsize=5.5,
        color=PALETTE["muted"],
        ha="left",
        va="top",
    )

    pareto_handles = [
        Line2D([0], [0], marker="o", color="none", mfc=PALETTE["ours"], mec=PALETTE["ink"], ms=5.2, label="1T TorchScript JIT (Sized by Params)"),
        Line2D([0], [0], marker="o", color=PALETTE["ours"], ls=":", mfc="white", mec=PALETTE["ours"], ms=4.0, lw=0.85, label="Python Eager $\\to$ JIT Speedup"),
        Line2D([0], [0], color=PALETTE["ours"], ls="-.", lw=1.15, label="JIT Pareto Frontier"),
    ]
    ax_e.legend(
        handles=pareto_handles,
        loc="upper right",
        fontsize=5.5,
        handlelength=1.25,
        labelspacing=0.18,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["border"],
        framealpha=0.94,
    )

    ax_e.set_xscale("log")
    ax_e.set_xlim(0.025, 6.2)
    ax_e.set_ylim(1.545, 1.908)
    ax_e.set_xlabel("Desktop 1-Thread CPU Network Forward Latency (ms, log)")
    ax_e.set_ylabel("MATR Flat-$\\mathcal{B}_1$ RMSE (pp)")
    ax_e.set_title("Desktop 1-Thread CPU Forward Latency vs. Accuracy")
    ax_e.grid(True, which="major", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel f: 5-Seed 3x3 (N_q x G) Hyperparameter Stability Surface
    # ==========================================================================
    ax_f = fig.add_subplot(gs_r2[0, 1])
    panel_tag(ax_f, "f", x=-0.20, y=1.06)

    grid_rows = [r for r in t5_rows if r["section"] == "5B_Grid_Sensitivity_Nq_G"]
    grid_map = {(int(r["n_q"]), int(r["n_spline_grids_G"])): r for r in grid_rows}
    nqs = sorted({int(r["n_q"]) for r in grid_rows})
    gs_vals = sorted({int(r["n_spline_grids_G"]) for r in grid_rows})

    matr_surf = np.array([[float(grid_map[(nq, g)]["rmse_pct"]) for g in gs_vals] for nq in nqs])
    hust_surf = np.array([[float(grid_map[(nq, g)]["hust_rmse_pct"]) for g in gs_vals] for nq in nqs])
    comb_surf = 0.5 * (matr_surf + hust_surf)

    navy_seq_cmap = LinearSegmentedColormap.from_list(
        "spinodal_ice_navy",
        ["#F0F7FF", "#B9DAF8", "#4A90D9", PALETTE["ours"]],
    )
    vmin_s = float(np.min(comb_surf)) - 0.012
    vmax_s = float(np.max(comb_surf)) + 0.012
    im = ax_f.imshow(comb_surf, cmap=navy_seq_cmap, aspect="auto", vmin=vmin_s, vmax=vmax_s)
    cb = fig.colorbar(im, ax=ax_f, pad=0.025, fraction=0.048)
    cb.set_label("Mean (MATR, HUST) RMSE (%)", fontsize=6.0)
    cb.ax.tick_params(labelsize=5.6)

    mid_thresh = 0.5 * (vmin_s + vmax_s) + 0.018
    for i, nq in enumerate(nqs):
        for j, g in enumerate(gs_vals):
            rg = grid_map[(nq, g)]
            m_mu, m_sd = float(rg["rmse_pct"]), float(rg["rmse_seed_std"])
            h_mu, h_sd = float(rg["hust_rmse_pct"]), float(rg["hust_rmse_seed_std"])
            is_default = nq == 64 and g == 6
            if is_default:
                ax_f.add_patch(
                    Rectangle(
                        (j - 0.48, i - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor=PALETTE["vanilla_softs"],
                        linewidth=1.85,
                        zorder=5,
                    )
                )
            txt_col = "white" if comb_surf[i, j] > mid_thresh else PALETTE["ink"]
            ax_f.text(
                j,
                i,
                f"M: {m_mu:.2f}±{m_sd:.2f}\nH: {h_mu:.2f}±{h_sd:.2f}",
                ha="center",
                va="center",
                fontsize=5.65,
                fontweight="bold" if is_default else "normal",
                color=txt_col,
                zorder=6,
            )

    matr_spread = float(np.max(matr_surf) - np.min(matr_surf))
    hust_spread = float(np.max(hust_surf) - np.min(hust_surf))

    ax_f.set_xticks(range(len(gs_vals)))
    ax_f.set_xticklabels([f"$G={g}$" + ("*" if g == 6 else "") for g in gs_vals], fontsize=6.0)
    ax_f.set_yticks(range(len(nqs)))
    ax_f.set_yticklabels([f"$N_q={nq}$" + ("*" if nq == 64 else "") for nq in nqs], fontsize=6.0)
    ax_f.set_xlabel("Spline Grid Knots $G$ (*Default $N_q=64, G=6$)")
    ax_f.set_title(f"5-Seed $(N_q, G)$ Stability ($\\Delta_M={matr_spread:.2f}\\%$, $\\Delta_H={hust_spread:.2f}\\%$)")

    return save_pub_figure(fig, "fig4_transfer_ablations_and_edge_pareto", manifest)


if __name__ == "__main__":
    make_fig4_transfer_ablations_and_edge_pareto()
