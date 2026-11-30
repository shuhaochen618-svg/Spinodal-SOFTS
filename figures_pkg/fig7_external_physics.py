"""Figure 7: Triple Non-Tautological External Physical Validation (`fig7_triple_external_physical_validation`).

6-Panel Asymmetric Composite (`a`--`f`) spanning 3 Independent Physical Sources:
  - Panel `a` (Source 1a): MATR 169-cell Out-of-Fold R_step vs Hardware Pulse DCIR (n=4,645 jump pairs) scatter colored by SOH + 2D KDE contours + 1:1 line + certified bootstrap stats.
  - Panel `b` (Source 1b): Single-cell full-life longitudinal resistance growth trajectory (R_DCIR, R_eff, R_step) paired with a dedicated side-strip Raincloud of per-cell Spearman rho across aging cells.
  - Panel `c` (Source 2a): MATR isolated 1,000-pt constant-rate reference Qdlin waveform de-aliasing paired with a synchronized bottom sub-trace of fast-charge step current I(q).
  - Panel `d` (Source 2b): Paired distribution shift across n=9,292 two-step jump windows (cos theta vs Qdlin: Raw dV/dq -> SS-PC D^(1)) + 5-fold OOF Spinodal Basis R^2 callout.
  - Panel `e` (Source 3a): Real-vehicle Tesla Model 3 106s CATL LFP pack zero-shot SS-PC D^(1)(q) cross-rate alignment (C/57 ref vs C/17, C/10, C/8, C/5).
  - Panel `f` (Source 3b): Real-vehicle Tesla 106s LFP pack overpotential de-biasing (raw V_raw spread vs 25-model zero-shot U_depol curves stacked above 5/5 session bias reduction bars).
"""
from __future__ import annotations

import gc
import os
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
from scipy.stats import gaussian_kde, spearmanr

from .style_and_data import (
    PALETTE,
    RESULTS_DIR,
    TESLA_SESSION_LABELS,
    apply_nature_rcparams,
    draw_callout_pill,
    draw_raincloud,
    load_csv_rows,
    load_json_file,
    panel_tag,
    save_pub_figure,
    sig_star,
)


def _zscore_1d(v: np.ndarray) -> np.ndarray:
    v64 = np.asarray(v, dtype=np.float64)
    return (v64 - np.mean(v64)) / (np.std(v64) + 1e-8)


def make_fig7_triple_external_physical_validation(
    manifest: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    apply_nature_rcparams()

    t4b_rows = load_csv_rows("table4b_external_physics_validation.csv")
    st4 = load_json_file(os.path.join(RESULTS_DIR, "stage4_ablation_and_supplement_report.json"))
    ir_info = st4["external_physical_validation"]["matr_hardware_dcir_validation"]
    qd_info = st4["external_physical_validation"]["matr_1000pt_qdlin_validation"]
    tum_info = st4["external_physical_validation"]["tum_tesla_model3_106s_lfp_validation"]
    n_ser = int(tum_info["fixed_series_count"])

    phys_npz = os.path.join(RESULTS_DIR, "stage4_physics_and_shap.npz")
    with np.load(phys_npz, allow_pickle=False) as dp:
        ext_ir = dp["matr_step_ext_ir_mohm"].astype(np.float64)
        r_step = dp["matr_step_r_step_mohm"].astype(np.float64)
        soh_ir = dp["matr_step_soh_pct"].astype(np.float64)
        cell_rhos_step = dp["matr_per_cell_rho_step"].astype(np.float64)

        traj_cyc = dp["matr_traj_cyc"].astype(np.int32)
        traj_ext_ir = dp["matr_traj_ext_ir_mohm"].astype(np.float64)
        traj_r_eff = dp["matr_traj_r_eff_mohm"].astype(np.float64)
        traj_r_step = dp["matr_traj_r_step_mohm"].astype(np.float64)

        q_qd = dp["matr_qdlin_rep_q_ah"].astype(np.float64)
        d1_raw_rep = dp["matr_qdlin_rep_d1_raw"].astype(np.float64)
        d1_sspc_rep = dp["matr_qdlin_rep_d1_sspc"].astype(np.float64)
        d1_qd_rep = dp["matr_qdlin_rep_d1_qdlin"].astype(np.float64)
        i_raw_rep = dp["matr_qdlin_rep_i_raw"].astype(np.float64)
        cos_raw_j = dp["matr_qdlin_jump_cos_raw"].astype(np.float64)
        cos_sspc_j = dp["matr_qdlin_jump_cos_sspc"].astype(np.float64)
        oof_fold_r2 = dp["matr_qdlin_oof_fold_r2"].astype(np.float64)

        q_tum = dp["tum_q_grid_pack_ah"].astype(np.float64)
        tum_waves = {k: dp[k].astype(np.float64) for k in dp.files if k.startswith("tum_Tesla_")}

    # ==========================================================================
    # ASYMMETRIC 6-PANEL GRIDSPEC (3 External Physical Sources x 2 Panels Each)
    # ==========================================================================
    fig = plt.figure(figsize=(10.15, 7.35))
    gs_outer = GridSpec(2, 1, figure=fig, height_ratios=[1.02, 1.06], hspace=0.45)
    gs_top = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], width_ratios=[1.00, 1.18, 1.02], wspace=0.42)
    gs_bot = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[1], width_ratios=[1.04, 0.98, 1.18], wspace=0.38)

    # --------------------------------------------------------------------------
    # PANEL a: Source 1a — MATR OOF R_step vs Hardware Pulse DCIR + 2D KDE
    # --------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0])
    panel_tag(ax_a, "a", x=-0.16, y=1.06)

    x_lo_a = float(np.percentile(ext_ir, 0.3)) - 0.4
    x_hi_a = float(np.percentile(ext_ir, 99.7)) + 0.6
    y_lo_a = max(11.5, float(np.percentile(r_step, 1.2)) - 0.8)
    y_hi_a = float(np.percentile(r_step, 99.5)) + 3.2

    soh_cmap = LinearSegmentedColormap.from_list(
        "soh_seq",
        [PALETTE["lightgbm"], PALETTE["vanilla_softs"], PALETTE["SNL"], PALETTE["hinv"], PALETTE["ours"]],
    )
    m_in_a = (r_step >= y_lo_a) & (r_step <= y_hi_a)
    sc_a = ax_a.scatter(
        ext_ir[m_in_a], r_step[m_in_a],
        c=soh_ir[m_in_a], cmap=soh_cmap,
        vmin=float(np.percentile(soh_ir, 2.0)), vmax=float(np.percentile(soh_ir, 98.0)),
        s=6.0, alpha=0.45, edgecolors="none", rasterized=True, zorder=2,
    )

    m_kde_a = (ext_ir >= x_lo_a) & (ext_ir <= x_hi_a) & m_in_a
    kde_a = gaussian_kde(np.vstack([ext_ir[m_kde_a], r_step[m_kde_a]]), bw_method="scott")
    xg_a, yg_a = np.meshgrid(np.linspace(x_lo_a, x_hi_a, 80), np.linspace(y_lo_a, y_hi_a, 80))
    dens_a = kde_a(np.vstack([xg_a.ravel(), yg_a.ravel()])).reshape(xg_a.shape)
    dmax_a = float(np.max(dens_a))
    ax_a.contour(
        xg_a, yg_a, dens_a,
        levels=[0.20 * dmax_a, 0.50 * dmax_a, 0.80 * dmax_a],
        colors=["white"], linewidths=[1.6, 1.9, 2.2], alpha=0.85, zorder=3,
    )
    ax_a.contour(
        xg_a, yg_a, dens_a,
        levels=[0.20 * dmax_a, 0.50 * dmax_a, 0.80 * dmax_a],
        colors=[PALETTE["ink"]], linewidths=[0.75, 1.0, 1.25], alpha=0.92, zorder=4,
    )

    id_lo = max(x_lo_a, y_lo_a)
    id_hi = min(x_hi_a, y_hi_a)
    ax_a.plot([id_lo, id_hi], [id_lo, id_hi], "--", color=PALETTE["ink"], lw=0.95, zorder=5, label="1:1 Identity")

    cb_a = fig.colorbar(sc_a, ax=ax_a, pad=0.02, fraction=0.042)
    cb_a.set_label("True SOH (%)", fontsize=6.1, labelpad=2.0)
    cb_a.ax.tick_params(labelsize=5.7)

    rho_s = float(ir_info["r_step_spearman_rho"])
    p_s = float(ir_info["r_step_cluster_boot_p"])
    mae_eff = float(ir_info["r_eff_all_mae_mohm"])
    n_pairs = int(ir_info["n_oof_step_jump_pairs"])
    s_star = sig_star(-rho_s, p_s)

    ax_a.text(
        0.04, 0.96,
        f"$\\rho = {rho_s:.3f}${s_star} ($p = {p_s:.4f}$)\n"
        f"$\\hat{{R}}_{{\\mathrm{{eff}}}}$ MAE $= {mae_eff:.2f}$ m$\\Omega$",
        transform=ax_a.transAxes, fontsize=5.6, va="top", ha="left", color=PALETTE["ink"],
        bbox={"boxstyle": "round,pad=0.20,rounding_size=0.3", "facecolor": "white", "edgecolor": PALETTE["border"], "alpha": 0.94, "lw": 0.6},
        zorder=7,
    )
    ax_a.set_xlim(x_lo_a, x_hi_a)
    ax_a.set_ylim(y_lo_a, y_hi_a)
    ax_a.set_xlabel("Hardware Pulse $R_{\\mathrm{DCIR}}$ (m$\\Omega$)")
    ax_a.set_ylabel("OOF Step-Jump $\\hat{R}_{\\mathrm{step}}$ (m$\\Omega$)")
    ax_a.set_title(f"MATR Held-Out DCIR ($n={n_pairs:,}$)")
    ax_a.legend(loc="lower right", fontsize=5.6, handlelength=1.4)
    ax_a.grid(True, ls=":", alpha=0.32)

    # --------------------------------------------------------------------------
    # PANEL b: Source 1b — Longitudinal Trajectory + Per-Cell Spearman rho Strip
    # --------------------------------------------------------------------------
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[1], width_ratios=[1.58, 0.74], wspace=0.46)
    ax_b_tr = fig.add_subplot(gs_b[0])
    ax_b_rh = fig.add_subplot(gs_b[1])
    panel_tag(ax_b_tr, "b", x=-0.22, y=1.06)

    valid_step_tr = np.isfinite(traj_r_step)
    rho_cell_traj = float(spearmanr(traj_r_eff, traj_ext_ir).statistic)

    ax_b_tr.plot(traj_cyc, traj_ext_ir, "-", color=PALETTE["charcoal"], lw=1.45, label="Pulse $R_{\\mathrm{DCIR}}$")
    if np.any(valid_step_tr):
        ax_b_tr.scatter(
            traj_cyc[valid_step_tr], traj_r_step[valid_step_tr],
            s=8.5, color=PALETTE["ours_soft"], alpha=0.65, edgecolors="none", label="$\\hat{R}_{\\mathrm{step}}$", zorder=2,
        )
    ax_b_tr.plot(traj_cyc, traj_r_eff, "-", color=PALETTE["ours"], lw=1.60, label="OOF $\\hat{R}_{\\mathrm{eff}}$", zorder=4)

    r_all_tr = np.concatenate([traj_ext_ir, traj_r_eff, traj_r_step[valid_step_tr]])
    ax_b_tr.set_ylim(float(np.min(r_all_tr)) - 0.55, float(np.max(r_all_tr)) + 1.45)
    ax_b_tr.set_xlabel("Fast-Charge Cycle")
    ax_b_tr.set_ylabel("Resistance (m$\\Omega$)")
    ax_b_tr.set_title(f"MATR Life IR ($\\rho={rho_cell_traj:.2f}$)")
    ax_b_tr.legend(loc="upper left", fontsize=5.5, handlelength=1.25, labelspacing=0.20)
    ax_b_tr.grid(axis="y", ls=":", alpha=0.35)

    # Right side-strip: per-cell Spearman rho distribution across aging cells
    med_rho_step = float(ir_info["per_cell_median_spearman_rho_step"])
    n_ag_cells = int(ir_info["n_aging_cells_gt1mohm_step"])
    draw_raincloud(
        ax_b_rh,
        datasets=[cell_rhos_step],
        positions=[0.0],
        colors=[PALETTE["ours"]],
        horizontal=False,
        violin_width=0.32,
        jitter_width=0.075,
        point_size=7.0,
        point_alpha=0.52,
        clip_quantiles=(0.0, 1.0),
    )
    ax_b_rh.axhline(0.0, color=PALETTE["muted"], lw=0.7, ls=":")
    ax_b_rh.axhline(med_rho_step, color=PALETTE["gain"], lw=1.1, ls="--")
    ax_b_rh.text(
        0.50, 0.96, f"Med ${med_rho_step:.3f}$",
        transform=ax_b_rh.transAxes, ha="center", va="top", fontsize=5.5, fontweight="bold",
        color=PALETTE["gain"],
        bbox={"boxstyle": "round,pad=0.14", "facecolor": PALETTE["gain_bg"], "edgecolor": PALETTE["gain"], "lw": 0.5},
    )
    ax_b_rh.set_xlim(-0.32, 0.46)
    ax_b_rh.set_ylim(min(-0.42, float(np.min(cell_rhos_step)) - 0.08), 1.32)
    ax_b_rh.set_yticks([-0.4, 0.0, 0.4, 0.8, 1.0])
    ax_b_rh.set_xticks([0.0])
    ax_b_rh.set_xticklabels([f"{n_ag_cells} Cells"], fontsize=5.9)
    ax_b_rh.set_ylabel("Spearman $\\rho$", fontsize=6.2, labelpad=1.0)
    ax_b_rh.set_title("Per-Cell $\\rho$", pad=5.5, fontsize=7.3)
    ax_b_rh.grid(axis="y", ls=":", alpha=0.35)

    # --------------------------------------------------------------------------
    # PANEL c: Source 2a — 1,000-pt Qdlin De-Aliasing (Physical V/Ah) + Step I(q)
    # --------------------------------------------------------------------------
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_top[2], height_ratios=[1.46, 0.56], hspace=0.14)
    ax_c_w = fig.add_subplot(gs_c[0])
    ax_c_i = fig.add_subplot(gs_c[1], sharex=ax_c_w)
    panel_tag(ax_c_w, "c", x=-0.16, y=1.10)

    step_knot = int(np.argmax(np.abs(np.gradient(i_raw_rep, q_qd))))
    q_step = float(q_qd[step_knot])
    step_hw = 0.015

    for ax_sub in (ax_c_w, ax_c_i):
        ax_sub.axvspan(q_step - step_hw, q_step + step_hw, color=PALETTE["blind_fill"], alpha=0.75, zorder=0)
        ax_sub.axvline(q_step, color=PALETTE["warn"], lw=0.75, ls="--", alpha=0.70, zorder=1)

    ax_c_w.axhline(0.0, color=PALETTE["grid"], lw=0.6, ls="-", zorder=1)
    ax_c_w.plot(q_qd, d1_raw_rep, "--", color=PALETTE["vanilla_softs"], lw=1.25, label="Raw Fast-Chg $dV/dq$")
    ax_c_w.plot(q_qd, d1_qd_rep, "-", color=PALETTE["ink"], lw=1.45, label="1,000-pt $\\mathrm{Qdlin}$ Ref")
    ax_c_w.plot(q_qd, d1_sspc_rep, "-", color=PALETTE["ours"], lw=1.55, label="SS-PC $D^{(1)}(q)$ (Ours)")

    w_min_c = min(float(np.min(d1_raw_rep)), float(np.min(d1_sspc_rep)))
    w_max_c = max(float(np.max(d1_qd_rep)), float(np.max(d1_sspc_rep)), float(np.max(d1_raw_rep)))
    ax_c_w.set_ylim(w_min_c - 0.35, w_max_c + 1.05)
    ax_c_w.set_ylabel("Slope $dV/dq$ (V/Ah)", fontsize=6.6)
    ax_c_w.set_title("MATR Held-Out $\\mathrm{Qdlin}$ De-Aliasing", pad=5.0)
    ax_c_w.legend(loc="lower left", fontsize=5.5, handlelength=1.3, labelspacing=0.18)
    ax_c_w.tick_params(labelbottom=False)
    ax_c_w.grid(axis="y", ls=":", alpha=0.35)

    ax_c_i.fill_between(q_qd, float(np.min(i_raw_rep)) - 0.35, i_raw_rep, color=PALETTE["ours_pale"], alpha=0.80)
    ax_c_i.plot(q_qd, i_raw_rep, "-", color=PALETTE["hinv"], lw=1.30)
    ax_c_i.text(
        q_step + 0.02, 0.5 * (float(np.min(i_raw_rep)) + float(np.max(i_raw_rep))),
        "Step Drop", fontsize=5.5, fontweight="bold", color=PALETTE["warn"], va="center", ha="left",
    )
    ax_c_i.set_xlim(float(q_qd[0]), float(q_qd[-1]))
    ax_c_i.set_ylim(float(np.min(i_raw_rep)) - 0.35, float(np.max(i_raw_rep)) + 0.45)
    ax_c_i.set_xlabel("Charged Stoichiometry $q$ (Ah)")
    ax_c_i.set_ylabel("$I(q)$ (A)", fontsize=6.5)
    ax_c_i.grid(axis="y", ls=":", alpha=0.35)

    # --------------------------------------------------------------------------
    # PANEL d: Source 2b — Paired Cosine Jump Raincloud + 5-Fold Basis R^2
    # --------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[0])
    panel_tag(ax_d, "d", x=-0.16, y=1.06)

    rng_d = np.random.RandomState(2026)
    for vals_d, pos_d, col_d in [
        (cos_raw_j, 0.0, PALETTE["vanilla_softs"]),
        (cos_sspc_j, 1.0, PALETTE["ours"]),
    ]:
        q_lo_d, q_hi_d = np.quantile(vals_d, [0.005, 0.995])
        grid_d = np.linspace(q_lo_d, q_hi_d, 130)
        kde_d = gaussian_kde(vals_d, bw_method="scott")
        dens_d = kde_d(grid_d)
        dens_d = dens_d / (np.max(dens_d) + 1e-12) * 0.34
        ax_d.fill_between(grid_d, pos_d + 0.04, pos_d + 0.04 + dens_d, color=col_d, alpha=0.32, lw=0.0, zorder=3)
        ax_d.plot(grid_d, pos_d + 0.04 + dens_d, color=col_d, lw=1.05, zorder=4)

        sub_v = vals_d[:: max(1, len(vals_d) // 900)]
        jit_d = rng_d.uniform(-0.085, 0.085, size=len(sub_v))
        m_vis = (sub_v >= q_lo_d) & (sub_v <= q_hi_d)
        ax_d.scatter(sub_v[m_vis], np.full(np.sum(m_vis), pos_d - 0.14) + jit_d[m_vis], s=3.8, color=col_d, alpha=0.28, edgecolors="none", rasterized=True, zorder=2)

        q25_d, med_d, q75_d = np.percentile(vals_d, [25.0, 50.0, 75.0])
        ax_d.plot([q25_d, q75_d], [pos_d + 0.01, pos_d + 0.01], color=PALETTE["ink"], lw=2.1, solid_capstyle="round", zorder=5)
        ax_d.scatter([med_d], [pos_d + 0.01], s=18, facecolor="white", edgecolor=PALETTE["ink"], linewidths=1.1, zorder=6)

    mu_cos_raw = float(qd_info["jump_windows_cos_d1_raw_vs_qdlin"])
    mu_cos_sspc = float(qd_info["jump_windows_cos_d1_sspc_vs_qdlin"])
    p_qd = float(qd_info["jump_windows_delta_cos_boot_p"])
    n_jump = int(qd_info["n_two_step_jump_windows"])
    r2_basis_all = float(qd_info["oof_mined_spinodal_basis_r2_on_qdlin"]) * 100.0
    r2_fold_sd = float(np.std(oof_fold_r2)) * 100.0
    qd_st = sig_star(-(mu_cos_sspc - mu_cos_raw), p_qd)

    ax_d.plot([mu_cos_raw, mu_cos_raw], [-0.35, 1.42], color=PALETTE["vanilla_softs"], lw=0.90, ls=":", alpha=0.88, zorder=4)
    ax_d.plot([mu_cos_sspc, mu_cos_sspc], [-0.35, 1.42], color=PALETTE["ours"], lw=1.00, ls="--", alpha=0.88, zorder=4)

    draw_callout_pill(
        ax_d, 0.03, 0.96,
        f"Mean $\\cos\\theta$: ${mu_cos_raw:.3f} \\Rightarrow {mu_cos_sspc:.3f}${qd_st}",
        fg=PALETTE["gain"], bg=PALETTE["gain_bg"], ec=PALETTE["gain"],
        fontsize=5.6, ha="left", va="top",
    )
    draw_callout_pill(
        ax_d, 0.03, 0.82,
        f"5-Fold OOF $\\mathbf{{\\Psi}}_{{\\mathrm{{CH}}}}$ $R^2 = {r2_basis_all:.2f}\\% \\pm {r2_fold_sd:.2f}\\%$",
        fg=PALETTE["ours"], bg=PALETTE["ours_pale"], ec=PALETTE["hinv"],
        fontsize=5.5, ha="left", va="top",
    )

    ax_d.set_yticks([0.0, 1.0])
    ax_d.set_yticklabels(["Raw\n$dV/dq$", "SS-PC\n$D^{(1)}$"])
    ax_d.set_ylim(-0.35, 1.98)
    ax_d.set_xlim(float(np.percentile(cos_raw_j, 0.6)) - 0.08, 1.04)
    ax_d.set_xlabel("Waveform Cosine Similarity $\\cos\\theta$ vs. $\\mathrm{Qdlin}$ Ref")
    ax_d.set_title(f"MATR Jump De-Aliasing ($n={n_jump:,}$)")
    ax_d.grid(axis="x", ls=":", alpha=0.35)

    # --------------------------------------------------------------------------
    # PANEL e: Source 3a — Tesla Model 3 106s CATL LFP Pack Cross-Rate D^(1)(q)
    # --------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs_bot[1])
    panel_tag(ax_e, "e", x=-0.16, y=1.06)

    tum_csv_by_key = {
        r["session_or_subset"].split()[0]: r
        for r in t4b_rows
        if r["source"] == "TUM_EV_Tesla_Model3_106s_LFP"
    }
    tesla_wave_specs = [
        ("Tesla_JB_6A_CEE7_C57_2022_w_cv", "C/57 Ref", PALETTE["ink"], 1.70, "-"),
        ("Tesla_AC_5A_C17_w_cv", "AC C/17", PALETTE["SNL"], 1.25, "-"),
        ("Tesla_AC_8A_C10_w_cv", "AC C/10", PALETTE["hinv"], 1.25, "-"),
        ("Tesla_AC_10A_C8_w_cv", "AC C/8", PALETTE["vanilla_softs"], 1.25, "--"),
        ("Tesla_AC_16A_C5_w_cv", "AC C/5", PALETTE["lightgbm"], 1.35, "-."),
    ]
    z_waves_e = []
    for s_key, s_short_tag, s_col, s_lw, s_ls in tesla_wave_specs:
        r_meta = tum_csv_by_key[s_key]
        cur_a = float(r_meta["current_A_or_rate"].split()[0])
        zw = _zscore_1d(tum_waves[f"tum_{s_key}_d1_sspc"])
        z_waves_e.append(zw)
        ax_e.plot(q_tum, zw, ls=s_ls, color=s_col, lw=s_lw, label=f"{s_short_tag} ({cur_a:.1f}A)")

    ze_all = np.concatenate(z_waves_e)
    r2_tum = float(tum_info["mean_zeroshot_matr_spinodal_basis_r2"]) * 100.0
    cos_tum_raw = float(tum_info["mean_d1_cossim_raw_time_vs_c57"])
    cos_tum_sspc = float(tum_info["mean_d1_cossim_sspc_vs_c57"])

    r2_tum_active = float(
        np.mean([float(r["aux_stat_2"]) for r in t4b_rows if r["source"] == "TUM_EV_Tesla_Model3_106s_LFP" and "C57" not in r["session_or_subset"]])
    ) * 100.0
    draw_callout_pill(
        ax_e, 0.98, 0.97,
        f"0-Shot $\\mathbf{{\\Psi}}_{{\\mathrm{{CH}}}}$ $R^2$:\n"
        f"{r2_tum:.1f}% (6s) / {r2_tum_active:.1f}% (5a)\n"
        f"$\\cos\\theta$: ${cos_tum_raw:.2f} \\Rightarrow {cos_tum_sspc:.2f}$",
        fg=PALETTE["ours"], bg=PALETTE["ours_pale"], ec=PALETTE["hinv"],
        fontsize=4.95, ha="right", va="top",
    )

    ax_e.set_xlim(float(q_tum[0]), float(q_tum[-1]))
    ax_e.set_ylim(float(np.min(ze_all)) - 0.35, float(np.max(ze_all)) + 1.65)
    ax_e.set_xlabel(f"Pack Partial Charge $Q_{{\\mathrm{{pack}}}}$ (Ah) [${n_ser}$s]")
    ax_e.set_ylabel("SS-PC $D^{(1)}(q)$ ($z$-score)")
    ax_e.set_title(f"Vehicle EV {n_ser}s: Cross-Rate $D^{{(1)}}$")
    ax_e.legend(loc="upper left", fontsize=5.1, handlelength=1.2, labelspacing=0.16)
    ax_e.grid(axis="y", ls=":", alpha=0.35)

    # --------------------------------------------------------------------------
    # PANEL f: Source 3b — EV Pack V_raw vs U_depol Curves + 5/5 Session Bars
    # --------------------------------------------------------------------------
    gs_f = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[2], height_ratios=[1.05, 1.08], hspace=0.42)
    ax_f_u = fig.add_subplot(gs_f[0])
    ax_f_b = fig.add_subplot(gs_f[1])
    panel_tag(ax_f_u, "f", x=-0.14, y=1.12)

    tum_nonref = [
        r for r in t4b_rows
        if r["source"] == "TUM_EV_Tesla_Model3_106s_LFP" and "C57" not in r["session_or_subset"]
    ]
    tum_nonref = sorted(tum_nonref, key=lambda x: float(x["current_A_or_rate"].split()[0]))
    nonref_keys = [r["session_or_subset"].split()[0] for r in tum_nonref]

    v_ref_c57 = tum_waves["tum_Tesla_JB_6A_CEE7_C57_2022_w_cv_V_raw"]
    raw_stack = np.vstack([tum_waves[f"tum_{k}_V_raw"] for k in nonref_keys])
    dep_stack = np.vstack([tum_waves[f"tum_{k}_U_depol"] for k in nonref_keys])

    ax_f_u.fill_between(q_tum, np.min(raw_stack, axis=0), np.max(raw_stack, axis=0), color=PALETTE["vanilla_softs"], alpha=0.20)
    ax_f_u.plot(q_tum, tum_waves["tum_Tesla_AC_16A_C5_w_cv_V_raw"], "--", color=PALETTE["lightgbm"], lw=1.25, label=f"Raw $V/{n_ser}$ (C/5)")
    ax_f_u.plot(q_tum, tum_waves["tum_Tesla_AC_16A_C5_w_cv_U_depol"], "-", color=PALETTE["ours"], lw=1.40, label="0-Shot $\\hat{U}_{\\mathrm{depol}}$ (C/5)")
    ax_f_u.plot(q_tum, v_ref_c57, "-", color=PALETTE["ink"], lw=1.35, label="C/57 Ref OCV")

    u_all_min = min(float(np.min(v_ref_c57)), float(np.min(dep_stack)))
    u_all_max = float(np.max(raw_stack))
    ax_f_u.set_xlim(float(q_tum[0]), float(q_tum[-1]))
    ax_f_u.set_ylim(u_all_min - 0.004, u_all_max + 0.030)
    ax_f_u.set_ylabel("Cell Pot. (V)", fontsize=6.6)
    ax_f_u.set_xlabel("$Q_{\\mathrm{pack}}$ (Ah)", fontsize=6.4, labelpad=1.0)
    ax_f_u.tick_params(labelsize=5.9)
    ax_f_u.set_title(f"Vehicle EV {n_ser}s: Bias Reduction ({tum_info['sessions_improved_by_depol']})", pad=4.5)
    ax_f_u.legend(loc="upper left", ncol=2, fontsize=5.5, columnspacing=0.6, handlelength=1.25, labelspacing=0.16)
    ax_f_u.grid(axis="y", ls=":", alpha=0.35)

    xf = np.arange(len(tum_nonref))
    wf = 0.35
    raw_mv = np.array([float(r["aux_stat_1"]) for r in tum_nonref], dtype=np.float64)
    dep_mv = np.array([float(r["metric_primary_val"]) for r in tum_nonref], dtype=np.float64)

    short_x = []
    for r in tum_nonref:
        sk = r["session_or_subset"].split()[0]
        full_l = TESLA_SESSION_LABELS.get(sk, sk)
        c_tok = next((p.replace("C", "C/") for p in sk.split("_") if p.startswith("C") and p[1:].isdigit()), "")
        if "(" in full_l:
            inner_tag = full_l.split("(")[1].replace(")", "")
            if "C/" in inner_tag:
                short_x.append(inner_tag)
            elif c_tok:
                short_x.append(f"{c_tok}\n({inner_tag})")
            else:
                short_x.append(inner_tag)
        else:
            short_x.append(c_tok if c_tok else full_l)

    ax_f_b.bar(xf - wf / 2.0, raw_mv, width=wf * 0.92, color=PALETTE["vanilla_softs"], alpha=0.88, label=f"Raw $V/{n_ser}$")
    ax_f_b.bar(xf + wf / 2.0, dep_mv, width=wf * 0.92, color=PALETTE["ours"], alpha=0.92, label="0-Shot $\\hat{U}_{\\mathrm{depol}}$")
    for xi, rv, dv in zip(xf, raw_mv, dep_mv):
        drop_mv = rv - dv
        ax_f_b.text(
            xi, max(rv, dv) + 0.7, f"$-{drop_mv:.1f}$",
            ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=PALETTE["gain"],
        )

    ax_f_b.set_xticks(xf)
    ax_f_b.set_xticklabels(short_x, fontsize=6.0)
    ax_f_b.set_ylim(0.0, float(np.max(raw_mv)) * 1.48)
    ax_f_b.set_ylabel("Bias (mV)", fontsize=6.6)
    ax_f_b.legend(loc="upper right", ncol=2, fontsize=5.5, columnspacing=0.7, handlelength=1.2)
    ax_f_b.grid(axis="y", ls=":", alpha=0.35)

    gc.collect()
    return save_pub_figure(fig, "fig7_triple_external_physical_validation", manifest)


if __name__ == "__main__":
    make_fig7_triple_external_physical_validation()
