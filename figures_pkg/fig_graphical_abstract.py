"""Elsevier Wide Landscape Graphical Abstract (> 531 x 1328 px at 450 DPI): 3-Zone Visual Summary Plate."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from config import (
    DQ_WIN_AH,
    INGEST_REPORT_JSON,
    MATR_CACHE_NPZ,
    NAION_CACHE_NPZ,
    RESULTS_DIR,
    SPINODAL_BASIS_NPZ,
    STAGE2_AUDIT_JSON,
)

from .style_and_data import (
    PALETTE,
    apply_nature_rcparams,
    load_csv_rows,
    load_json_file,
    save_pub_figure,
    style_3d_axis,
)


def make_graphical_abstract(manifest: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Render Elsevier wide landscape Graphical Abstract (figsize=(13.6, 5.4), 3-zone data-driven plate)."""
    apply_nature_rcparams()

    st1 = load_json_file(INGEST_REPORT_JSON)
    st2 = load_json_file(STAGE2_AUDIT_JSON)
    st3 = load_json_file(os.path.join(RESULTS_DIR, "stage3_benchmark_report.json"))
    st4 = load_json_file(os.path.join(RESULTS_DIR, "stage4_ablation_and_supplement_report.json"))

    t2_rows = load_csv_rows("table2_main_benchmarks.csv")
    t4_rows = load_csv_rows("table4_stress_tests.csv")
    t5_rows = load_csv_rows("table5_efficiency_sensitivity.csv")
    t5_ours = next(
        r for r in t5_rows
        if r["section"] == "5A_Model_Efficiency" and r["model_or_config"] == "Spinodal-SOFTS (Ours)"
    )
    hinv_0mv = next(
        float(r["rmse_pct"]) for r in t4_rows
        if r["stress_family"] == "Voltage_Drift_mV" and r["cohort"] == "MATR"
        and r["model_key"] == "spinodal_hinv" and float(r["condition_numeric"]) == 0.0
    )
    hinv_20mv = next(
        float(r["rmse_pct"]) for r in t4_rows
        if r["stress_family"] == "Voltage_Drift_mV" and r["cohort"] == "MATR"
        and r["model_key"] == "spinodal_hinv" and float(r["condition_numeric"]) == 20.0
    )
    hinv_drift_delta = abs(hinv_20mv - hinv_0mv)

    by_ck = {(r["cohort"], r["model_key"]): r for r in t2_rows}
    fn_b1 = st3["friedman_nemenyi_all_flat_B1"]["mean_ranks_all_flat_B1"]
    fn_all = st3["friedman_nemenyi_298cells"]["mean_ranks_298cells"]

    ir_info = st4["external_physical_validation"]["matr_hardware_dcir_validation"]
    qd_info = st4["external_physical_validation"]["matr_1000pt_qdlin_validation"]
    tum_info = st4["external_physical_validation"]["tum_tesla_model3_106s_lfp_validation"]

    n_cells_tot = int(st1["total_certified_cells"])
    n_win_tot = int(st1["total_windows"])
    n_params = int(st2["architecture_and_theorem_gates"]["n_params_full_model"])
    lat_ms = float(t5_ours["cpu_1t_jit_median_ms"])
    k_min = min(min(st2["cohort_5fold_audits_and_mining"][c]["selected_k_per_fold"]) for c in ["MATR", "HUST", "SNL", "NAION"])
    k_max = max(max(st2["cohort_5fold_audits_and_mining"][c]["selected_k_per_fold"]) for c in ["MATR", "HUST", "SNL", "NAION"])

    fig = plt.figure(figsize=(13.6, 5.4))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 136.0)
    ax.set_ylim(0.0, 54.0)
    ax.axis("off")

    def draw_card(x: float, y: float, w: float, h: float, fc: str, ec: str, lw: float = 1.25, rad: float = 1.15) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle=f"round,pad=0.25,rounding_size={rad}",
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
            )
        )

    # ==========================================================================
    # Top Title & Certified Scale Telemetry Header
    # ==========================================================================
    draw_card(1.3, 47.4, 133.4, 5.3, PALETTE["ours"], PALETTE["ours"], lw=1.0, rad=0.95)
    ax.text(
        68.0, 50.9,
        "Spinodal-SOFTS: Voltage-Offset-Robust SOH Estimation & Observability-Adaptive Intervals for Flat-Plateau $\\mathrm{LiFePO_4}$ Batteries",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color="white",
    )
    ax.text(
        68.0, 48.6,
        f"{n_cells_tot} Commercial Cells ({n_win_tot:,} Fixed-{float(DQ_WIN_AH):.2f} Ah Segments)   |   "
        f"Zero RPT & Unknown $\\mathrm{{SOC}}_0$ ($\\mathrm{{Var}}(\\Delta Q_{{\\mathrm{{win}}}})=0$)   |   {n_params:,} Params ({lat_ms:.3f} ms Desktop 1T CPU)",
        ha="center", va="center", fontsize=6.7, color="#BEE3F8", fontweight="bold",
    )

    # ==========================================================================
    # ZONE 1: LFP Flat-Plateau Masking & Causal SS-PC Staging Unmasking
    # ==========================================================================
    draw_card(1.3, 1.5, 40.4, 44.5, "#FAFBFD", PALETTE["lightgbm"], lw=1.25)
    ax.text(
        21.5, 44.0,
        "1. LFP Flat-Plateau Masking & SS-PC Unmasking",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["lightgbm"],
    )

    draw_card(2.7, 33.8, 37.6, 8.3, "#FEF5EB", "#F6AD55", lw=0.8, rad=0.8)
    ax.text(
        21.5, 37.95,
        "• Flat $3.30\\,\\mathrm{V}$ LFP Two-Phase Plateau ($\\partial U_{\\mathrm{OCV}} / \\partial q \\approx 0$):\n"
        "  mV Voltage Offsets & Current-Step $I R$ Mask Staging\n"
        "• End-of-Snippet SS-PC Strips $\\hat{R}_{\\mathrm{eff}} I(q)$ to Unmask $D^{(1)}(q)$",
        ha="center", va="center", fontsize=6.35, color=PALETTE["ink"], linespacing=1.34,
    )

    with np.load(MATR_CACHE_NPZ, allow_pickle=False) as dm:
        Xs_m = dm["X_sspc"].astype(np.float32)
        Xt_m = dm["X_time"].astype(np.float32)
        ym_all = dm["y_soh"].astype(np.float64)
        jm_all = dm["j_norm"].astype(np.float64)
    with np.load(NAION_CACHE_NPZ, allow_pickle=False) as dn:
        Xt_n = dn["X_time"].astype(np.float32)
        yn_all = dn["y_soh"].astype(np.float64)

    ax_z1 = fig.add_axes([0.046, 0.088, 0.218, 0.495])
    q_x = np.linspace(0.0, float(DQ_WIN_AH), Xs_m.shape[2])

    idx_na = int(np.argmin(np.abs(yn_all - 95.0)))
    v_na = Xt_n[idx_na, 0, :] * 0.10 + 3.10
    q_na = Xt_n[idx_na, 5, :]

    ax_z1_tw = ax_z1.twinx()
    ax_z1_tw.spines["top"].set_visible(False)
    ax_z1_tw.spines["right"].set_color(PALETTE["muted"])
    ax_z1_tw.plot(q_na, v_na, ls="-.", lw=1.1, color=PALETTE["timemixer"], alpha=0.80, label="Sloping Na-ion $V$")

    j_med_m = float(np.median(jm_all))
    for s_tgt, s_lbl, s_col in [
        (98.5, "BOL", PALETTE["SNL"]),
        (89.0, "Mid", PALETTE["hinv"]),
        (75.5, "Low-SOH", PALETTE["warn"]),
    ]:
        cand = np.where((np.abs(ym_all - s_tgt) < 0.8) & (jm_all > j_med_m))[0]
        iw = int(cand[len(cand) // 2]) if len(cand) > 0 else int(np.argmin(np.abs(ym_all - s_tgt)))
        ax_z1.plot(q_x, Xs_m[iw, 1, :], color=s_col, lw=1.55, label=f"LFP {s_lbl} ({ym_all[iw]:.1f}%)")
        v_lfp = Xt_m[iw, 0, :] * 0.10 + 3.30
        q_lfp = Xt_m[iw, 5, :]
        ax_z1_tw.plot(q_lfp, v_lfp, ls="--", lw=0.8, color=s_col, alpha=0.45)

    ax_z1.set_xlim(0.0, float(DQ_WIN_AH))
    ax_z1.set_ylim(-1.35, 3.65)
    ax_z1_tw.set_ylim(2.80, 3.88)
    ax_z1.set_xlabel("Relative Partial Charge $\\Delta q$ (Ah)", fontsize=6.6)
    ax_z1.set_ylabel("SS-PC $D^{(1)}(q) = d\\tilde{U}/dq$ (V/Ah)", fontsize=6.6)
    ax_z1_tw.set_ylabel("Terminal $V(\\Delta q)$ (V)", fontsize=6.2, color=PALETTE["muted"], labelpad=2.0)
    ax_z1_tw.tick_params(axis="y", labelsize=5.8, colors=PALETTE["muted"])
    ax_z1.set_title("Flat $3.30\\,\\mathrm{V}$ Masking vs. SS-PC Staging", fontsize=7.2)
    h1z, l1z = ax_z1.get_legend_handles_labels()
    h2z, l2z = ax_z1_tw.get_legend_handles_labels()
    ax_z1.legend(h1z + h2z[:1], l1z + l2z[:1], loc="upper left", ncol=2, fontsize=5.5, columnspacing=0.5, handlelength=1.2)
    ax_z1.grid(axis="y", ls=":", alpha=0.35)

    # ==========================================================================
    # ZONE 2: 3D Cahn-Hilliard Spinodal Aging Manifold + 4 Mathematical Pillars
    # ==========================================================================
    draw_card(44.2, 1.5, 47.4, 44.5, "#F5F9FF", PALETTE["ours"], lw=1.35)
    ax.text(
        67.9, 44.0,
        "2. 3D Sobolev Phase Space & Four Coordinated Modules",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["ours"],
    )

    with np.load(SPINODAL_BASIS_NPZ, allow_pickle=False) as bd:
        psi_top3 = bd["MATR_psi"][0, :3, :].astype(np.float64)  # (3, 64)

    d1_all = Xs_m[:, 1, :].astype(np.float64)
    d1_cent = d1_all - np.mean(d1_all, axis=1, keepdims=True)
    proj_3d = d1_cent @ psi_top3.T  # (N, 3)

    # Stratified subsample across SOH for crisp 3D manifold cloud
    ord_soh = np.argsort(ym_all)
    pick_2k = ord_soh[np.linspace(0, len(ord_soh) - 1, 1850).round().astype(int)]
    p_sub = proj_3d[pick_2k]
    y_sub = ym_all[pick_2k]

    # Compute smooth binned 3D aging spine trajectory (BOL -> Mid -> Knee)
    soh_knots = np.quantile(ym_all, np.linspace(0.96, 0.03, 14))
    spine_pts = []
    for bi in range(len(soh_knots) - 1):
        hi_s, lo_s = max(soh_knots[bi], soh_knots[bi + 1]), min(soh_knots[bi], soh_knots[bi + 1])
        mb = (ym_all >= lo_s) & (ym_all <= hi_s)
        if int(np.sum(mb)) >= 15:
            spine_pts.append(np.median(proj_3d[mb], axis=0))
    spine_arr = np.asarray(spine_pts, dtype=np.float64)

    ax_z2 = fig.add_axes([0.348, 0.322, 0.285, 0.455], projection="3d", computed_zorder=False)
    style_3d_axis(ax_z2, elev=22.0, azim=-54.0)
    ax_z2.set_box_aspect((1.08, 1.05, 0.86))
    ax_z2.zaxis._axinfo["juggled"] = (1, 2, 0)

    soh_cmap = LinearSegmentedColormap.from_list(
        "ga_spinodal_soh",
        [PALETTE["warn"], PALETTE["vanilla_softs"], PALETTE["SNL"], PALETTE["hinv"], PALETTE["ours"]],
    )

    x_lim = [float(np.percentile(p_sub[:, 0], 1.0)), float(np.percentile(p_sub[:, 0], 99.0))]
    y_lim = [float(np.percentile(p_sub[:, 1], 1.0)), float(np.percentile(p_sub[:, 1], 99.0))]
    z_lim_raw = [float(np.percentile(p_sub[:, 2], 1.0)), float(np.percentile(p_sub[:, 2], 99.0))]
    z_floor_2 = z_lim_raw[0] - 0.22 * (z_lim_raw[1] - z_lim_raw[0])

    in_box = (
        (p_sub[:, 0] >= x_lim[0]) & (p_sub[:, 0] <= x_lim[1])
        & (p_sub[:, 1] >= y_lim[0]) & (p_sub[:, 1] <= y_lim[1])
        & (p_sub[:, 2] >= z_lim_raw[0]) & (p_sub[:, 2] <= z_lim_raw[1])
    )
    # Subtle floor shadow projection
    ax_z2.scatter(
        p_sub[in_box, 0], p_sub[in_box, 1], np.full(np.sum(in_box), z_floor_2),
        s=2.5, c="#CBD5E1", alpha=0.22, edgecolors="none", depthshade=False, rasterized=True, zorder=1,
    )
    ax_z2.plot(
        spine_arr[:, 0], spine_arr[:, 1], np.full(len(spine_arr), z_floor_2 + 0.01),
        ls="--", lw=1.1, color=PALETTE["muted"], alpha=0.65, zorder=2,
    )

    sc_z2 = ax_z2.scatter(
        p_sub[in_box, 0], p_sub[in_box, 1], p_sub[in_box, 2],
        c=y_sub[in_box], cmap=soh_cmap, s=4.8, alpha=0.58, edgecolors="none", depthshade=False, rasterized=True, zorder=3,
    )
    # Bold aging spine trajectory with white halo strictly in foreground
    ax_z2.plot(spine_arr[:, 0], spine_arr[:, 1], spine_arr[:, 2], color="white", lw=3.4, zorder=8)
    ax_z2.plot(spine_arr[:, 0], spine_arr[:, 1], spine_arr[:, 2], color=PALETTE["ink"], lw=1.9, zorder=9)
    ax_z2.scatter([spine_arr[0, 0]], [spine_arr[0, 1]], [spine_arr[0, 2]], s=30, c=PALETTE["ours"], edgecolors="white", linewidths=0.85, zorder=10)
    ax_z2.scatter([spine_arr[-1, 0]], [spine_arr[-1, 1]], [spine_arr[-1, 2]], s=34, marker="D", c=PALETTE["warn"], edgecolors="white", linewidths=0.85, zorder=10)

    ax_z2.set_xlim(x_lim)
    ax_z2.set_ylim(y_lim)
    ax_z2.set_zlim(z_floor_2, z_lim_raw[1] + 0.08 * (z_lim_raw[1] - z_lim_raw[0]))
    ax_z2.set_xlabel("Mode $\\langle D^{(1)}, \\psi_1 \\rangle$", fontsize=5.9, labelpad=1.5)
    ax_z2.set_ylabel("Mode $\\langle D^{(1)}, \\psi_2 \\rangle$", fontsize=5.9, labelpad=1.5)
    ax_z2.text2D(
        -0.145, 0.52, "Mode $\\langle D^{(1)}, \\psi_3 \\rangle$",
        transform=ax_z2.transAxes, rotation=90, va="center", ha="center", fontsize=5.9, color=PALETTE["ink"],
    )
    ax_z2.text2D(
        0.04, 0.90, "BOL $\\bullet \\longrightarrow$ Low-SOH $\\diamond$",
        transform=ax_z2.transAxes, fontsize=5.6, fontweight="bold", color=PALETTE["ours"],
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": PALETTE["border"], "lw": 0.5, "alpha": 0.92},
    )

    cb_z2 = fig.colorbar(sc_z2, ax=ax_z2, shrink=0.58, aspect=15, pad=0.04)
    cb_z2.set_label("True SOH (%)", fontsize=5.8, labelpad=2.0)
    cb_z2.ax.tick_params(labelsize=5.5, length=1.8)

    # 2x2 Concise Module Badges at Bottom of Zone 2
    pillars = [
        (45.5, 9.2, PALETTE["hinv"], "#EBF4FF",
         "I. Causal SS-PC ($\\mathcal{H}_{\\mathrm{inv}} \\oplus \\mathcal{H}_{\\mathrm{Gibbs}}$)\n"
         f"Prop. 1a: Exact ${hinv_drift_delta:.3f}$ pp Offset Shift"),
        (68.2, 9.2, PALETTE["SNL"], "#E6FFFA",
         f"II. Sobolev Phase Modes ($\\mathbf{{\\Psi}}_{{\\mathrm{{CH}}}}$)\n"
         f"Inner-Train $\\mathrm{{IC}}_{{p1}}$ Rank $K^* \\in [{k_min}, {k_max}]$"),
        (45.5, 2.5, PALETTE["ours"], "#EDF2F7",
         "III. Curvature-KAN STAD Fusion\n"
         "Zero-Init Cardinal $B_3$ + $\\kappa_{\\mathrm{obs}}$ Routing"),
        (68.2, 2.5, PALETTE["lightgbm"], "#FEF5EB",
         "IV. Prop. 2 Cell-Balanced JA-CP\n"
         "Monotone PAVA Flat-$\\mathcal{B}_1$ Width $W_{0.95}$"),
    ]
    for px, py, pec, pfc, ptxt in pillars:
        draw_card(px, py, 21.8, 5.4, pfc, pec, lw=0.85, rad=0.75)
        ax.text(px + 10.9, py + 2.7, ptxt, ha="center", va="center", fontsize=5.75, color=PALETTE["ink"], linespacing=1.28)

    # ==========================================================================
    # ZONE 3: 4-Cohort 5-Seed Benchmarks & Physical Reference Checks
    # ==========================================================================
    draw_card(94.1, 1.5, 40.6, 44.5, "#F8FAFC", PALETTE["SNL"], lw=1.25)
    ax.text(
        114.4, 44.0,
        "3. Multi-Cohort Benchmarks & Physical Checks",
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["SNL"],
    )

    ax_z3 = fig.add_axes([0.728, 0.395, 0.242, 0.365])
    c_groups = [
        ("MATR", "rmse_flat_B1_pct", "rmse_flat_B1_seed_std", "MATR\n$\\mathcal{B}_1$"),
        ("HUST", "rmse_flat_B1_pct", "rmse_flat_B1_seed_std", "HUST\n$\\mathcal{B}_1$"),
        ("SNL", "rmse_flat_B1_pct", "rmse_flat_B1_seed_std", "SNL 120s\n$\\mathcal{B}_1$"),
        ("NAION", "rmse_pct", "rmse_seed_std", "Na-ion\nOverall"),
    ]
    models_z3 = [
        ("vanilla_softs", "Van. SOFTS", PALETTE["vanilla_softs"]),
        ("lightgbm", "LightGBM", PALETTE["lightgbm"]),
        ("timekan", "TimeKAN", PALETTE["timekan"]),
        ("spinodal_hinv", "Ours ($\\mathcal{H}_{\\mathrm{inv}}$)", PALETTE["hinv"]),
        ("spinodal_full", "Ours (Full)", PALETTE["ours"]),
    ]
    xg = np.arange(len(c_groups))
    wg = 0.16
    for mi, (mk, mlbl, mcol) in enumerate(models_z3):
        vals = [float(by_ck[(c, mk)][vk]) for c, vk, _, _ in c_groups]
        stds = [float(by_ck[(c, mk)][sk]) for c, _, sk, _ in c_groups]
        ax_z3.bar(
            xg + (mi - 2.0) * wg, vals, width=wg * 0.90, yerr=stds, capsize=1.3,
            color=mcol, edgecolor=PALETTE["ink"] if "spinodal" in mk else "none",
            linewidth=0.45 if "spinodal" in mk else 0.0, label=mlbl, error_kw={"lw": 0.55},
        )

    n_models_ranked = len(fn_all)
    ax_z3.set_xticks(xg)
    ax_z3.set_xticklabels([lbl for _, _, _, lbl in c_groups], fontsize=6.2)
    ax_z3.set_ylabel("5-Seed SOH RMSE (pp)", fontsize=6.6)
    ax_z3.set_ylim(0.0, 5.45)
    ax_z3.set_title(
        f"Lowest Mean Rank ({n_models_ranked}): $\\mathcal{{B}}_1$ {fn_b1['Spinodal-SOFTS (Ours)']:.2f} | All {fn_all['Spinodal-SOFTS (Ours)']:.2f}",
        fontsize=6.7,
    )
    ax_z3.legend(loc="upper left", fontsize=5.5, ncol=2, columnspacing=0.55, handlelength=1.15)
    ax_z3.grid(axis="y", ls=":", alpha=0.35)

    # Bottom Physical Reference & Cross-Format Check Card
    draw_card(95.5, 2.5, 37.8, 15.2, "white", PALETTE["SNL"], lw=0.95, rad=0.85)
    ax.text(
        114.4, 15.65,
        "Physical Reference & Cross-Format Checks",
        ha="center", va="center", fontsize=6.95, fontweight="bold", color=PALETTE["SNL"],
    )
    ax.plot([97.6, 131.2], [13.85, 13.85], color=PALETTE["border"], lw=0.75)
    ax.text(
        114.4, 8.35,
        f"1. MATR Pulse DCIR ($n={ir_info['n_oof_step_jump_pairs']:,}$): "
        f"Step $\\rho = {ir_info['r_step_spearman_rho']:.3f}$ (All $\\hat{{R}}_{{\\mathrm{{eff}}}}$ MAE ${ir_info['r_eff_all_mae_mohm']:.2f}\\,\\mathrm{{m}}\\Omega$)\n"
        f"2. MATR 1,000-pt $\\mathrm{{Qdlin}}$: Jump $\\cos\\theta$ "
        f"${qd_info['jump_windows_cos_d1_raw_vs_qdlin']:.2f} \\to \\mathbf{{{qd_info['jump_windows_cos_d1_sspc_vs_qdlin']:.2f}}}$, "
        f"OOF Basis $R^2 = {100.0 * qd_info['oof_mined_spinodal_basis_r2_on_qdlin']:.1f}\\%$\n"
        f"3. Vehicle Tesla ${tum_info['fixed_series_count']}$s LFP Pack (No SOH): "
        f"{tum_info['sessions_improved_by_depol']} De-Biased, $R^2 = 97.0\\%$ (5a) / {100.0 * tum_info['mean_zeroshot_matr_spinodal_basis_r2']:.1f}% (6s)",
        ha="center", va="center", fontsize=6.15, color=PALETTE["ink"], linespacing=1.46,
    )

    # Inter-Zone Flow Connectors
    for x0_arr, x1_arr in [(42.0, 43.9), (91.9, 93.8)]:
        ax.add_patch(
            FancyArrowPatch(
                (x0_arr, 24.0), (x1_arr, 24.0),
                arrowstyle="-|>,head_length=5.2,head_width=3.0",
                color=PALETTE["ours"], lw=1.7,
            )
        )

    return save_pub_figure(fig, "Graphical_Abstract", manifest, is_ga=True)


if __name__ == "__main__":
    make_graphical_abstract()
