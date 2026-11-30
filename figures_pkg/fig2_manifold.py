"""Figure 2: Flat-Plateau Observability Singularity & 3D Cahn-Hilliard Spinodal Manifold (`fig2_singularity_and_spinodal_manifold`).

6-Panel Asymmetric Composite (`a`--`f`):
  - Panel `a`: Sloping single-phase Na-ion vs flat 3.30 V two-phase LFP voltage masking + causal SS-PC D^(1)(q) staging unmasking across BOL, Mid, and Knee windows.
  - Panel `b`: Empirical Phase-Jacobian observability singularity ||J_q|| across all MATR OOF windows (5-seed Vanilla SOFTS vs Spinodal-SOFTS RMSE + JA-CP W_0.95).
  - Panel `c` (3D Hero Axes3D): 3D Cahn-Hilliard Spinodal Phase-Space Aging Manifold on MATR top-3 inner-train modes (psi_1, psi_2, psi_3) with stratified SOH scatter, smooth 3D aging spine (BOL -> Mid -> Knee), and floor shadow projection.
  - Panel `d`: Cross-Cohort 2D Spinodal Latent KDE Contour Map (MATR, HUST, SNL LFP co-alignment vs sloping Na-ion separation).
  - Panel `e`: 5-Fold Out-of-Core Sobolev Bai-Ng Delta IC_p1(K) rank selection curves across all 4 cohorts.
  - Panel `f`: Top-4 orthonormal Cahn-Hilliard Spinodal Modes psi_1(q)--psi_4(q) with shaded graphite staging bands and 5-fold inner-train cumulative energy inset.
"""
from __future__ import annotations

import gc
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde

from .style_and_data import (
    DQ_WIN_AH,
    HUST_CACHE_NPZ,
    MATR_CACHE_NPZ,
    NAION_CACHE_NPZ,
    PALETTE,
    RESULTS_DIR,
    SNL_CACHE_NPZ,
    SPINODAL_BASIS_NPZ,
    STAGE2_AUDIT_JSON,
    apply_nature_rcparams,
    draw_callout_pill,
    load_json_file,
    panel_tag,
    panel_tag_3d,
    save_pub_figure,
    style_3d_axis,
)


def _fold_inner_train_mask(fold_ids: np.ndarray, sub_parities: np.ndarray, outer_fold: int, n_unique_cells: int) -> np.ndarray:
    """Reconstruct exact Stage 1/2 cell-disjoint inner_train mask for fold `outer_fold`."""
    n_folds = int(np.max(fold_ids)) + 1
    te_m = fold_ids == outer_fold
    val_fold = (outer_fold + n_folds - 1) % n_folds
    if n_unique_cells >= 60:
        return (~te_m) & (fold_ids != val_fold)
    vs_fold = (outer_fold + n_folds - 2) % n_folds
    return (~te_m) & (fold_ids != vs_fold) & (fold_ids != val_fold)


def _compute_5fold_ch_cumulative_energy(
    d1_all: np.ndarray,
    fold_ids: np.ndarray,
    sub_parities: np.ndarray,
    n_unique_cells: int,
    k_max: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 5-fold inner-train Cahn-Hilliard Sobolev cumulative variance explained (%)."""
    n_q = d1_all.shape[1]
    lap = np.zeros((n_q, n_q), dtype=np.float64)
    for i in range(1, n_q - 1):
        lap[i, i - 1] = -1.0
        lap[i, i] = 2.0
        lap[i, i + 1] = -1.0
    smooth_op = np.linalg.inv(np.eye(n_q) + 16.0 * (lap.T @ lap))
    eigvals, eigvecs = np.linalg.eigh(smooth_op)
    smooth_sqrt = (eigvecs * np.sqrt(np.maximum(eigvals, 1e-12))) @ eigvecs.T

    n_folds = int(np.max(fold_ids)) + 1
    cum_folds = []
    for f in range(n_folds):
        tr_m = _fold_inner_train_mask(fold_ids, sub_parities, f, n_unique_cells)
        dc = d1_all[tr_m] - np.mean(d1_all[tr_m], axis=0, keepdims=True)
        svals = np.linalg.svd(dc @ smooth_sqrt, full_matrices=False, compute_uv=False)
        ev = svals ** 2
        cum_folds.append((np.cumsum(ev[:k_max]) / np.sum(ev)) * 100.0)
    arr = np.asarray(cum_folds, dtype=np.float64)
    return np.mean(arr, axis=0), np.std(arr, axis=0)


def _polarity_aligned_d1(npz_path: str) -> np.ndarray:
    """Load memory-light polarity-aligned D^(1)(q) = sign(I_mean) * X_sspc[:, 1, :] in thermodynamic frame."""
    with np.load(npz_path, allow_pickle=False) as dc:
        d1 = dc["X_sspc"][:, 1, :].astype(np.float64)
        i_rel = dc["X_sspc"][:, 6, :].astype(np.float64)
    sgn = np.where(np.mean(i_rel, axis=1, keepdims=True) >= 0.0, 1.0, -1.0)
    return sgn * d1


def make_fig2_singularity_and_spinodal_manifold(
    manifest: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    apply_nature_rcparams()
    st2 = load_json_file(STAGE2_AUDIT_JSON)

    with np.load(SPINODAL_BASIS_NPZ, allow_pickle=False) as bd:
        psi_matr_f0 = bd["MATR_psi"][0].astype(np.float64)  # (K_cap, N_Q)
        k_cap, n_q = psi_matr_f0.shape

    with np.load(MATR_CACHE_NPZ, allow_pickle=False) as dm:
        d1_m = dm["X_sspc"][:, 1, :].astype(np.float64)
        irel_m = dm["X_sspc"][:, 6, :].astype(np.float64)
        lam_m = dm["lam_step"].astype(np.float64)
        xt_m_v = dm["X_time"][:, 0, :].astype(np.float64)
        xt_m_q = dm["X_time"][:, 5, :].astype(np.float64)
        y_m = dm["y_soh"].astype(np.float64)
        j_m = dm["j_norm"].astype(np.float64)
        cid_m = dm["cell_id"]
        fid_m = dm["fold_id"].astype(np.int32)
        par_m = dm["sub_parity"].astype(np.int32)
        n_cells_m = len(np.unique(cid_m))

    with np.load(NAION_CACHE_NPZ, allow_pickle=False) as dn:
        xt_n_v = dn["X_time"][:, 0, :].astype(np.float64)
        xt_n_q = dn["X_time"][:, 5, :].astype(np.float64)
        y_n = dn["y_soh"].astype(np.float64)

    oof_path = os.path.join(RESULTS_DIR, "stage3_oof_predictions.npz")
    with np.load(oof_path, allow_pickle=False) as doof:
        p_ours_5s = doof["MATR_spinodal_full_pred"].astype(np.float64)
        p_van_5s = doof["MATR_vanilla_softs_pred"].astype(np.float64)
        is_flat_b1_m = doof["MATR_is_flat_b1"].astype(bool)
        hw_ours = np.mean(
            0.5 * (doof["MATR_spinodal_full_hi"] - doof["MATR_spinodal_full_lo"]).astype(np.float64),
            axis=0,
        )

    q_ah = np.linspace(0.0, float(DQ_WIN_AH), n_q)

    # ==========================================================================
    # ASYMMETRIC 6-PANEL GRIDSPEC (Hero 3D Manifold in Panel c)
    # ==========================================================================
    fig = plt.figure(figsize=(10.15, 7.35))
    gs_outer = GridSpec(2, 1, figure=fig, height_ratios=[1.12, 0.96], hspace=0.43)
    gs_top = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], width_ratios=[0.96, 0.98, 1.28], wspace=0.40)
    gs_bot = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[1], width_ratios=[1.06, 0.94, 1.14], wspace=0.36)

    # --------------------------------------------------------------------------
    # PANEL a: Terminal Voltage Masking (Top Sub-Strip) + SS-PC D^(1)(q) Unmasking
    # --------------------------------------------------------------------------
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_top[0], height_ratios=[0.80, 1.20], hspace=0.14)
    ax_a_v = fig.add_subplot(gs_a[0])
    ax_a_d = fig.add_subplot(gs_a[1], sharex=ax_a_v)
    panel_tag(ax_a_v, "a", x=-0.17, y=1.12)

    q_bol_na = float(np.quantile(y_n, 0.85))
    idx_na = int(np.argmin(np.abs(y_n - q_bol_na)))
    v_na = xt_n_v[idx_na] * 0.10 + 3.10
    q_na = xt_n_q[idx_na]
    ax_a_v.plot(q_na, v_na, color=PALETTE["NAION"], lw=1.45, ls="-.", label=f"Na-ion ({y_n[idx_na]:.0f}%)")

    # Select pure constant-current (zero CV hold) staging windows showing BOL -> Mid -> Knee peak attenuation
    no_cv = (np.min(d1_m, axis=1) > 0.03) & (lam_m < 0.08)
    int_pks = np.max(d1_m[:, 6:-6], axis=1)
    soh_targets = [
        (float(np.quantile(y_m, 0.96)), 0.88, "BOL", PALETTE["ours"], "-"),
        (float(np.quantile(y_m, 0.30)), 0.62, "Mid", PALETTE["hinv"], "-"),
        (float(np.quantile(y_m, 0.03)), 0.32, "Low-SOH", PALETTE["lightgbm"], "--"),
    ]
    lfp_v_list, lfp_d1_list = [], []
    for s_tgt, pk_q, s_lbl, s_col, s_ls in soh_targets:
        cand = np.where(no_cv & (np.abs(y_m - s_tgt) < 1.8))[0]
        if len(cand) < 3:
            cand = np.where((np.min(d1_m, axis=1) > -0.05) & (np.abs(y_m - s_tgt) < 2.2))[0]
        tgt_pk = float(np.quantile(int_pks[no_cv], pk_q)) if np.any(no_cv) else 1.0
        iw = int(cand[np.argmin(np.abs(int_pks[cand] - tgt_pk))]) if len(cand) > 0 else int(np.argmin(np.abs(y_m - s_tgt)))
        v_lfp = xt_m_v[iw] * 0.10 + 3.30
        lfp_v_list.append(v_lfp)
        lfp_d1_list.append(d1_m[iw])
        ax_a_v.plot(xt_m_q[iw], v_lfp, color=s_col, lw=1.15, ls=s_ls, alpha=0.90)
        ax_a_d.plot(q_ah, d1_m[iw], color=s_col, lw=1.45, ls=s_ls, label=f"{s_lbl} ({y_m[iw]:.1f}%)")

    v_lfp_all = np.concatenate(lfp_v_list)
    d1_sel_all = np.concatenate(lfp_d1_list)
    v_band_lo, v_band_hi = float(np.min(v_lfp_all)) - 0.015, float(np.max(v_lfp_all)) + 0.015
    ax_a_v.axhspan(v_band_lo, v_band_hi, color=PALETTE["ours_pale"], alpha=0.88, zorder=0)
    ax_a_v.text(
        0.03, 0.56, "Flat LFP Band ($\\partial V/\\partial q \\approx 0$)",
        transform=ax_a_v.transAxes, ha="left", va="center", fontsize=5.6, color=PALETTE["ours"], fontweight="bold",
    )
    ax_a_v.set_ylabel("$V(\\Delta q)$ (V)", fontsize=6.8)
    ax_a_v.set_ylim(float(np.min(v_na)) - 0.08, v_band_hi + 0.14)
    ax_a_v.legend(loc="lower right", fontsize=5.6, handlelength=1.4)
    ax_a_v.tick_params(labelbottom=False)
    ax_a_v.set_title("Plateau Masking vs. SS-PC Unmasking", pad=5.0)
    ax_a_v.grid(axis="y", ls=":", alpha=0.35)

    ax_a_d.axhline(0.0, color=PALETTE["grid"], lw=0.65, ls="-")
    ax_a_d.set_xlim(0.0, float(DQ_WIN_AH))
    ax_a_d.set_ylim(min(-0.15, float(np.min(d1_sel_all)) - 0.15), float(np.max(d1_sel_all)) * 1.24)
    ax_a_d.set_xlabel("Partial Charge Span $\\Delta q$ (Ah)")
    ax_a_d.set_ylabel("SS-PC $D^{(1)}(q)$ (V/Ah)", fontsize=6.8)
    ax_a_d.legend(loc="upper right", fontsize=5.6, handlelength=1.3, labelspacing=0.22, title="LFP SOH", title_fontsize=5.6)
    ax_a_d.grid(axis="y", ls=":", alpha=0.35)

    # --------------------------------------------------------------------------
    # PANEL b: Empirical Phase-Jacobian Singularity ||J_q|| & JA-CP Half-Width
    # --------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_top[1])
    panel_tag(ax_b, "b", x=-0.16, y=1.06)

    q_edges = np.quantile(j_m, np.linspace(0.0, 1.0, 9))
    j_centers, van_mu, van_sd, ours_mu, ours_sd, hw_bins = [], [], [], [], [], []
    for bi in range(len(q_edges) - 1):
        mb = (j_m >= q_edges[bi]) & (j_m <= q_edges[bi + 1] if bi == len(q_edges) - 2 else j_m < q_edges[bi + 1])
        if int(np.sum(mb)) >= 20:
            j_centers.append(float(np.median(j_m[mb])))
            r_van_s = np.sqrt(np.mean((p_van_5s[:, mb] - y_m[None, mb]) ** 2, axis=1))
            r_ours_s = np.sqrt(np.mean((p_ours_5s[:, mb] - y_m[None, mb]) ** 2, axis=1))
            van_mu.append(float(np.mean(r_van_s)))
            van_sd.append(float(np.std(r_van_s)))
            ours_mu.append(float(np.mean(r_ours_s)))
            ours_sd.append(float(np.std(r_ours_s)))
            hw_bins.append(float(np.mean(hw_ours[mb])))

    jc_arr = np.asarray(j_centers)
    vm_arr, vs_arr = np.asarray(van_mu), np.asarray(van_sd)
    om_arr, os_arr = np.asarray(ours_mu), np.asarray(ours_sd)
    hw_arr = np.asarray(hw_bins)

    t1_b1 = float(np.quantile(j_m, 1.0 / 3.0))
    b1_van_rmse = float(np.mean(np.sqrt(np.mean((p_van_5s[:, is_flat_b1_m] - y_m[None, is_flat_b1_m]) ** 2, axis=1))))
    b1_ours_rmse = float(np.mean(np.sqrt(np.mean((p_ours_5s[:, is_flat_b1_m] - y_m[None, is_flat_b1_m]) ** 2, axis=1))))
    b1_rel_gain = (b1_van_rmse - b1_ours_rmse) / b1_van_rmse * 100.0

    ax_b.axvspan(float(jc_arr[0]) * 0.90, t1_b1, color=PALETTE["blind_fill"], alpha=0.65, zorder=0, label="Low-Slope $\\mathcal{B}_1$")
    ax_b.axvline(t1_b1, color=PALETTE["warn"], lw=0.75, ls="--", alpha=0.65)

    ax_b.fill_between(jc_arr, vm_arr - vs_arr, vm_arr + vs_arr, color=PALETTE["vanilla_softs"], alpha=0.15)
    ax_b.plot(jc_arr, vm_arr, "s--", color=PALETTE["vanilla_softs"], lw=1.35, ms=3.8, label="Vanilla SOFTS")

    ax_b.fill_between(jc_arr, om_arr - os_arr, om_arr + os_arr, color=PALETTE["ours"], alpha=0.18)
    ax_b.plot(jc_arr, om_arr, "o-", color=PALETTE["ours"], lw=1.60, ms=4.1, label="Spinodal-SOFTS (Ours)")

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color(PALETTE["hinv"])
    ax_b2.plot(jc_arr, hw_arr, "^:", color=PALETTE["hinv"], lw=1.30, ms=3.8, label="JA-CP $W_{0.95}$")

    ymin_b = float(np.min(om_arr - os_arr)) * 0.86
    ymax_b = float(np.max(vm_arr + vs_arr)) * 1.32
    ax_b.set_ylim(ymin_b, ymax_b)
    ax_b.set_xlim(float(jc_arr[0]) * 0.90, float(jc_arr[-1]) * 1.04)
    ax_b.set_xlabel("Voltage-Slope Proxy $\\|\\mathcal{J}_q\\|$ (V/Ah)")
    ax_b.set_ylabel("5-Seed OOF SOH RMSE (pp)")
    ax_b2.set_ylabel("JA-CP Half-Width $W_{0.95}$ (pp)", color=PALETTE["hinv"], fontsize=6.6)
    ax_b2.tick_params(axis="y", colors=PALETTE["hinv"], labelsize=6.1)
    ax_b2.set_ylim(float(np.min(hw_arr)) * 0.82, float(np.max(hw_arr)) * 1.28)
    ax_b.set_title(f"Observability Proxy vs. Error ($n={len(y_m):,}$)")

    draw_callout_pill(
        ax_b, 0.04, 0.08,
        f"$\\mathcal{{B}}_1$: $-{b1_rel_gain:.1f}\\%$ RMSE",
        fg=PALETTE["ours"], bg=PALETTE["ours_pale"], ec=PALETTE["hinv"],
        fontsize=5.7, ha="left", va="bottom",
    )

    hb1, lb1 = ax_b.get_legend_handles_labels()
    hb2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(hb1 + hb2, lb1 + lb2, loc="upper right", fontsize=5.6, handlelength=1.35, labelspacing=0.24)
    ax_b.grid(axis="y", ls=":", alpha=0.35)

    # --------------------------------------------------------------------------
    # PANEL c (3D HERO): 3D Cahn-Hilliard Spinodal Phase-Space Aging Manifold
    # --------------------------------------------------------------------------
    # Move z-spine to left via juggled=(1,2,0) so right-side colorbar has zero collision
    gs_c3d = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[2], width_ratios=[1.0, 0.048], wspace=0.16)
    ax_c = fig.add_subplot(gs_c3d[0], projection="3d", computed_zorder=False)
    cax_c = fig.add_subplot(gs_c3d[1])
    style_3d_axis(ax_c, elev=22.0, azim=-54.0)
    ax_c.zaxis._axinfo["juggled"] = (1, 2, 0)
    ax_c.set_box_aspect((1.08, 1.05, 0.88))
    panel_tag_3d(ax_c, "c", x=-0.16, y=1.04)

    # Project MATR D^(1)(q) onto Fold-0 inner-train orthonormal modes (psi_1, psi_2, psi_3)
    q_hi_s, q_mid_lo, q_mid_hi, q_lo_s = np.quantile(y_m, [0.90, 0.22, 0.38, 0.06])
    tr0_m = _fold_inner_train_mask(fid_m, par_m, 0, n_cells_m)
    psi3 = psi_matr_f0[:3, :]  # (3, 64)
    z_raw_3d = (d1_m - np.mean(d1_m[tr0_m], axis=0, keepdims=True)) @ psi3.T
    z_sd_tr = np.std(z_raw_3d[tr0_m], axis=0, keepdims=True) + 1e-8
    z_all = z_raw_3d / z_sd_tr  # Standardized modal coordinates (order-unity on all 3 axes)

    # Identify canonical full-span fast-charge aging trajectory across BOL -> Mid -> Knee
    best_span_cell, best_span_dist = None, -1.0
    for cid_cand in np.unique(cid_m):
        mc = cid_m == cid_cand
        yc = y_m[mc]
        if int(np.sum(yc >= q_hi_s)) >= 4 and int(np.sum((yc >= q_mid_lo) & (yc <= q_mid_hi))) >= 3 and int(np.sum(yc <= q_lo_s)) >= 4:
            dist_c = float(np.linalg.norm(np.median(z_all[mc][yc >= q_hi_s], axis=0) - np.median(z_all[mc][yc <= q_lo_s], axis=0)))
            if dist_c > best_span_dist:
                best_span_dist = dist_c
                best_span_cell = cid_cand

    # Trim extreme 1.5% tails for tight 3D framing
    in_box = np.ones(len(y_m), dtype=bool)
    for dim_i in range(3):
        ql, qh = np.quantile(z_all[:, dim_i], [0.015, 0.985])
        in_box &= (z_all[:, dim_i] >= ql) & (z_all[:, dim_i] <= qh)
    z_clean = z_all[in_box]
    y_clean = y_m[in_box]

    # Stratified ~2,200-point subsample across 11 SOH quantiles
    rng = np.random.RandomState(2026)
    n_target = 2200
    soh_edges_sub = np.quantile(y_clean, np.linspace(0.0, 1.0, 12))
    sub_idx_list = []
    per_bin = max(1, n_target // 11)
    for bi in range(11):
        mb = (y_clean >= soh_edges_sub[bi]) & (
            y_clean <= soh_edges_sub[bi + 1] if bi == 10 else y_clean < soh_edges_sub[bi + 1]
        )
        cand_i = np.where(mb)[0]
        if len(cand_i) > 0:
            take = min(len(cand_i), per_bin + (15 if bi in (0, 1, 9, 10) else 0))
            sub_idx_list.append(rng.choice(cand_i, size=take, replace=False))
    sub_idx = np.concatenate(sub_idx_list)[:n_target]
    zs = z_clean[sub_idx]
    ys = y_clean[sub_idx]

    # Smooth binned 3D aging spine from BOL -> Mid -> Knee along canonical full-span fast-charge regime
    mc_sp = (cid_m == best_span_cell) & in_box
    z_sp_src = z_all[mc_sp]
    y_sp_src = y_m[mc_sp]
    sp_quantiles = np.linspace(float(np.max(y_sp_src)), float(np.min(y_sp_src)), 7)
    spine_pts, spine_soh_vals = [], []
    for bi in range(len(sp_quantiles) - 1):
        hi_s, lo_s = sp_quantiles[bi], sp_quantiles[bi + 1]
        ms = (y_sp_src <= hi_s) & (y_sp_src >= lo_s)
        if int(np.sum(ms)) >= 2:
            spine_pts.append(np.median(z_sp_src[ms], axis=0))
            spine_soh_vals.append(float(np.median(y_sp_src[ms])))
    spine_arr = np.asarray(spine_pts, dtype=np.float64)
    spine_arr_sm = np.column_stack([gaussian_filter1d(spine_arr[:, d], sigma=0.75, mode="nearest") for d in range(3)])
    t_param = np.linspace(0.0, 1.0, len(spine_arr_sm))
    t_fine = np.linspace(0.0, 1.0, 120)
    spline_xyz = make_interp_spline(t_param, spine_arr_sm, k=min(3, len(spine_arr_sm) - 1))(t_fine)

    z_min_v, z_max_v = float(np.min(zs[:, 2])), float(np.max(zs[:, 2]))
    z_span_v = z_max_v - z_min_v
    z_floor = z_min_v - 0.16 * z_span_v

    # Subtle floor shadow projection on bottom z-plane
    ax_c.scatter(
        zs[::2, 0], zs[::2, 1], np.full(len(zs[::2]), z_floor),
        c="#CBD5E1", s=2.0, alpha=0.22, edgecolors="none", depthshade=False, rasterized=True,
    )
    ax_c.plot(
        spline_xyz[:, 0], spline_xyz[:, 1], np.full(len(t_fine), z_floor),
        color=PALETTE["charcoal"], lw=1.25, ls="--", alpha=0.65, zorder=2,
    )

    soh_cmap = LinearSegmentedColormap.from_list(
        "soh_seq",
        [PALETTE["lightgbm"], PALETTE["vanilla_softs"], PALETTE["SNL"], PALETTE["hinv"], PALETTE["ours"]],
    )
    vmin_soh = max(72.0, float(np.percentile(ys, 2.0)))
    vmax_soh = min(100.0, float(np.percentile(ys, 98.0)))
    sc_3d = ax_c.scatter(
        zs[:, 0], zs[:, 1], zs[:, 2],
        c=ys, cmap=soh_cmap, vmin=vmin_soh, vmax=vmax_soh,
        s=6.0, alpha=0.44, edgecolors="none", depthshade=True, rasterized=True,
    )

    # Bold 3D aging spine (white halo + Oxford Navy core + directional arrowheads)
    ax_c.plot(spline_xyz[:, 0], spline_xyz[:, 1], spline_xyz[:, 2], color="white", lw=3.8, alpha=0.96, zorder=9)
    ax_c.plot(spline_xyz[:, 0], spline_xyz[:, 1], spline_xyz[:, 2], color=PALETTE["ours"], lw=2.15, zorder=10)

    for arrow_idx in (36, 80):
        p0 = spline_xyz[arrow_idx]
        dp_vec = spline_xyz[min(len(spline_xyz) - 1, arrow_idx + 8)] - p0
        ax_c.quiver(
            p0[0], p0[1], p0[2], dp_vec[0], dp_vec[1], dp_vec[2],
            color=PALETTE["warn"], linewidth=1.6, arrow_length_ratio=0.48, zorder=12,
        )

    anchor_indices_fine = [0, len(t_fine) // 2, len(t_fine) - 1]
    anchor_cols = [PALETTE["ours"], PALETTE["SNL"], PALETTE["warn"]]
    for f_idx, a_fc in zip(anchor_indices_fine, anchor_cols):
        pt = spline_xyz[f_idx]
        ax_c.scatter([pt[0]], [pt[1]], [pt[2]], s=38, facecolor=a_fc, edgecolor="white", linewidths=1.0, zorder=13)

    bol_lbl_pt = np.array([
        spline_xyz[0, 0] + 0.72,
        spline_xyz[0, 1] + 0.45,
        spline_xyz[0, 2] - 0.16 * z_span_v,
    ])
    knee_lbl_pt = np.array([
        spline_xyz[-1, 0] - 0.52,
        spline_xyz[-1, 1] - 0.32,
        spline_xyz[-1, 2] + 0.19 * z_span_v,
    ])
    ax_c.plot(
        [spline_xyz[0, 0], bol_lbl_pt[0]],
        [spline_xyz[0, 1], bol_lbl_pt[1]],
        [spline_xyz[0, 2], bol_lbl_pt[2]],
        color=PALETTE["ours"], lw=0.85, ls="-", zorder=14,
    )
    ax_c.plot(
        [spline_xyz[-1, 0], knee_lbl_pt[0]],
        [spline_xyz[-1, 1], knee_lbl_pt[1]],
        [spline_xyz[-1, 2], knee_lbl_pt[2]],
        color=PALETTE["warn"], lw=0.85, ls="-", zorder=14,
    )
    ax_c.text(
        bol_lbl_pt[0], bol_lbl_pt[1], bol_lbl_pt[2],
        f"BOL ({spine_soh_vals[0]:.0f}%)", fontsize=5.7, fontweight="bold", color=PALETTE["ours"],
        bbox={"boxstyle": "round,pad=0.13", "facecolor": "white", "edgecolor": PALETTE["ours"], "alpha": 0.94, "lw": 0.55},
        ha="left", va="center", zorder=15,
    )
    ax_c.text(
        knee_lbl_pt[0], knee_lbl_pt[1], knee_lbl_pt[2],
        f"Low-SOH ({spine_soh_vals[-1]:.0f}%)", fontsize=5.7, fontweight="bold", color=PALETTE["warn"],
        bbox={"boxstyle": "round,pad=0.13", "facecolor": "white", "edgecolor": PALETTE["warn"], "alpha": 0.94, "lw": 0.55},
        ha="right", va="bottom", zorder=15,
    )

    ax_c.xaxis.set_major_locator(MaxNLocator(4))
    ax_c.yaxis.set_major_locator(MaxNLocator(4))
    ax_c.zaxis.set_major_locator(MaxNLocator(4))
    ax_c.set_zlim(z_floor, z_max_v + 0.14 * z_span_v)
    ax_c.set_xlabel("$\\tilde{z}_1$ ($\\psi_1$)", fontsize=6.3, labelpad=1.5)
    ax_c.set_ylabel("$\\tilde{z}_2$ ($\\psi_2$)", fontsize=6.3, labelpad=1.5)
    ax_c.set_zlabel("")
    ax_c.text2D(
        -0.115, 0.50, "$\\tilde{z}_3$ ($\\psi_3$)",
        transform=ax_c.transAxes, rotation=90, va="center", ha="center",
        fontsize=6.4, color=PALETTE["ink"],
    )
    ax_c.set_title(f"3D Sobolev Modal Trajectory ($n={len(zs):,}$)", pad=8.5)

    cb_c = fig.colorbar(sc_3d, cax=cax_c)
    cb_c.set_label("True SOH (%)", fontsize=6.2, labelpad=2.5)
    cb_c.ax.tick_params(labelsize=5.7, length=2.0)
    # Trim vertical height of dedicated colorbar axis so it frames neatly beside 3D box
    pos_cb = cax_c.get_position()
    cax_c.set_position([pos_cb.x0, pos_cb.y0 + 0.045, pos_cb.width * 0.82, pos_cb.height - 0.09])

    # --------------------------------------------------------------------------
    # PANEL d: Cross-Cohort 2D Spinodal Latent KDE Contour Map
    # --------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[0])
    panel_tag(ax_d, "d", x=-0.15, y=1.06)

    sgn_m = np.where(np.mean(irel_m, axis=1, keepdims=True) >= 0.0, 1.0, -1.0)
    d1_m_pol = sgn_m * d1_m
    mu_ref = np.mean(d1_m_pol[tr0_m], axis=0, keepdims=True)
    rms_ref = float(np.sqrt(np.mean((d1_m_pol[tr0_m] - mu_ref) ** 2))) + 1e-8
    psi2 = psi_matr_f0[:2, :]

    cohort_kde_specs = [
        ("MATR", d1_m_pol, PALETTE["MATR"], "o", "MATR (Fast-Chg)"),
        ("HUST", None, PALETTE["HUST"], "s", "HUST (4-Stg Dis.)"),
        ("SNL", None, PALETTE["SNL"], "^", "SNL (120s LFP)"),
        ("NAION", None, PALETTE["NAION"], "D", "Na-ion (Sloping)"),
    ]

    proj_dict: Dict[str, np.ndarray] = {}
    for cname, pre_arr, _, _, _ in cohort_kde_specs:
        arr_d1 = pre_arr if pre_arr is not None else _polarity_aligned_d1(
            {"HUST": HUST_CACHE_NPZ, "SNL": SNL_CACHE_NPZ, "NAION": NAION_CACHE_NPZ}[cname]
        )
        z2d = ((arr_d1 - mu_ref) / rms_ref) @ psi2.T
        if len(z2d) > 3500:
            idx_k = np.linspace(0, len(z2d) - 1, 3500, dtype=int)
            z2d = z2d[idx_k]
        proj_dict[cname] = z2d

    all_x = np.concatenate([v[:, 0] for v in proj_dict.values()])
    all_y = np.concatenate([v[:, 1] for v in proj_dict.values()])
    x_lo, x_hi = float(np.percentile(all_x, 0.8)) - 1.2, float(np.percentile(all_x, 99.0)) + 1.2
    y_lo, y_hi = float(np.percentile(all_y, 1.0)) - 1.2, float(np.percentile(all_y, 99.0)) + 5.8
    xg, yg = np.meshgrid(np.linspace(x_lo, x_hi, 95), np.linspace(y_lo, y_hi, 95))
    grid_xy = np.vstack([xg.ravel(), yg.ravel()])

    for cname, _, col, mk, lbl in cohort_kde_specs:
        pts = proj_dict[cname]
        kde = gaussian_kde(pts.T, bw_method="scott")
        dens = kde(grid_xy).reshape(xg.shape)
        dmax = float(np.max(dens))
        lvls = [0.22 * dmax, 0.55 * dmax, 0.85 * dmax]
        ax_d.contourf(xg, yg, dens, levels=[lvls[0], dmax * 1.05], colors=[col], alpha=0.16, zorder=2)
        ax_d.contour(xg, yg, dens, levels=lvls[:2], colors=[col], linewidths=[0.95, 1.25], alpha=0.90, zorder=3)
        med_xy = np.median(pts, axis=0)
        ax_d.scatter([med_xy[0]], [med_xy[1]], marker=mk, s=26, facecolor=col, edgecolor="white", linewidths=0.7, zorder=5, label=lbl)

    lfp_x_p95 = float(np.percentile(np.concatenate([proj_dict["MATR"][:, 0], proj_dict["HUST"][:, 0], proj_dict["SNL"][:, 0]]), 96.0))
    na_x_p10 = float(np.percentile(proj_dict["NAION"][:, 0], 12.0))
    sep_x = 0.5 * (lfp_x_p95 + na_x_p10)
    ax_d.axvline(sep_x, color=PALETTE["charcoal"], lw=0.85, ls="--", alpha=0.65)
    ax_d.text(sep_x - 1.1, y_lo + 0.06 * (y_hi - y_lo), "LFP\nRegion", ha="right", va="bottom", fontsize=5.6, fontweight="bold", color=PALETTE["ours"])
    ax_d.text(sep_x + 1.1, y_lo + 0.06 * (y_hi - y_lo), "Sloping\nNa-ion", ha="left", va="bottom", fontsize=5.6, fontweight="bold", color=PALETTE["NAION"])

    ax_d.set_xlim(x_lo, x_hi)
    ax_d.set_ylim(y_lo, y_hi)
    ax_d.set_xlabel("Common MATR Mode 1 $\\tilde{z}_1$ ($\\psi_1$)")
    ax_d.set_ylabel("Common MATR Mode 2 $\\tilde{z}_2$ ($\\psi_2$)")
    ax_d.set_title("Cross-Cohort Projection (MATR Fold-0 Basis)")
    ax_d.legend(loc="upper left", fontsize=5.5, handletextpad=0.3, labelspacing=0.20)
    ax_d.grid(True, ls=":", alpha=0.32)

    # --------------------------------------------------------------------------
    # PANEL e: 5-Fold Out-of-Core Sobolev Bai-Ng Delta IC_p1(K) Rank Selection
    # --------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs_bot[1])
    panel_tag(ax_e, "e", x=-0.16, y=1.06)

    ks = np.arange(2, k_cap + 1)
    rank_specs = [
        ("MATR", PALETTE["MATR"], "o", "MATR"),
        ("HUST", PALETTE["HUST"], "s", "HUST"),
        ("SNL", PALETTE["SNL"], "^", "SNL-LFP"),
        ("NAION", PALETTE["NAION"], "D", "Na-ion"),
    ]
    ymax_ic = 0.0
    for cname, col, mk, clbl in rank_specs:
        c_aud = st2["cohort_5fold_audits_and_mining"][cname]
        n_uc = int(c_aud["n_unique_cells"])
        n_f = len(c_aud["folds"])
        curves = np.array(
            [[float(c_aud["folds"][str(f)]["bic_curve"][str(k)]) for k in ks] for f in range(n_f)],
            dtype=np.float64,
        )
        rel_c = curves - np.min(curves, axis=1, keepdims=True)
        mu_c = np.mean(rel_c, axis=0)
        sd_c = np.std(rel_c, axis=0)
        ymax_ic = max(ymax_ic, float(np.max(mu_c + sd_c)))
        k_opt = int(np.median(c_aud["selected_k_per_fold"]))
        ax_e.plot(ks, mu_c, marker=mk, color=col, lw=1.35, ms=3.5, label=f"{clbl} ({n_uc}c): $K^*={k_opt}$")
        ax_e.fill_between(ks, np.maximum(mu_c - sd_c, 0.0), mu_c + sd_c, color=col, alpha=0.14)
        idx_opt = int(np.where(ks == k_opt)[0][0])
        ax_e.scatter([k_opt], [mu_c[idx_opt]], s=46, facecolors="none", edgecolors=col, linewidths=1.45, zorder=6)

    ax_e.set_xticks(ks)
    ax_e.set_ylim(-0.07, ymax_ic * 1.16)
    ax_e.set_xlabel("Candidate Sobolev Basis Rank $K$")
    ax_e.set_ylabel("Bai–Ng-Inspired $\\Delta\\mathrm{IC}_{p1}(K)$")
    ax_e.set_title("5-Fold Inner-Train Rank Selection")
    ax_e.legend(loc="upper left", fontsize=5.6, handlelength=1.35, labelspacing=0.22)
    ax_e.grid(axis="y", ls=":", alpha=0.35)

    # --------------------------------------------------------------------------
    # PANEL f: Top-4 Orthonormal Sobolev Modes + Localized Bands + Energy Inset
    # --------------------------------------------------------------------------
    ax_f = fig.add_subplot(gs_bot[2])
    panel_tag(ax_f, "f", x=-0.14, y=1.06)

    cum_e_mu, cum_e_sd = _compute_5fold_ch_cumulative_energy(d1_m, fid_m, par_m, n_cells_m, k_cap)
    k_star_m = int(np.median(st2["cohort_5fold_audits_and_mining"]["MATR"]["selected_k_per_fold"]))

    env_early = np.abs(psi_matr_f0[0]) + 0.5 * np.abs(psi_matr_f0[1])
    env_late = np.abs(psi_matr_f0[2]) + np.abs(psi_matr_f0[3])
    q_pk1 = float(q_ah[int(np.argmax(env_early[: n_q // 2]))])
    q_pk2 = float(q_ah[n_q // 2 + int(np.argmax(env_late[n_q // 2 :]))])
    band_hw = 0.036
    b1_lo, b1_hi = max(0.0, q_pk1 - band_hw * 0.6), min(float(DQ_WIN_AH), q_pk1 + band_hw * 1.2)
    b2_lo, b2_hi = max(0.0, q_pk2 - band_hw), min(float(DQ_WIN_AH), q_pk2 + band_hw)

    ax_f.axvspan(b1_lo, b1_hi, color=PALETTE["ours_pale"], alpha=0.85, zorder=0)
    ax_f.axvspan(b2_lo, b2_hi, color=PALETTE["challenger_pale"], alpha=0.90, zorder=0)
    ax_f.text(0.5 * (b1_lo + b1_hi), 1.95, "Early-Peak\nBand", ha="center", va="top", fontsize=5.3, fontweight="bold", color=PALETTE["ours"])
    ax_f.text(0.5 * (b2_lo + b2_hi), 1.95, "Late-Peak\nBand", ha="center", va="top", fontsize=5.3, fontweight="bold", color=PALETTE["lightgbm"])

    mode_colors = [PALETTE["ours"], PALETTE["hinv"], PALETTE["SNL"], PALETTE["vanilla_softs"]]
    step_off = 0.44
    for mi in range(4):
        off = (3 - mi) * step_off
        ax_f.hlines(off, 0.0, float(DQ_WIN_AH), colors=PALETTE["grid"], lw=0.6, ls="-", zorder=1)
        e_indiv = cum_e_mu[mi] - (cum_e_mu[mi - 1] if mi > 0 else 0.0)
        ax_f.plot(q_ah, psi_matr_f0[mi] + off, color=mode_colors[mi], lw=1.45, zorder=3, label=f"$\\psi_{mi+1}$ ({e_indiv:.1f}%)")

    # Reserve dedicated right column (q > DQ_WIN_AH) exclusively for inset + legend -> zero curve overlap!
    ax_f.set_xlim(0.0, float(DQ_WIN_AH) * 1.58)
    ax_f.set_xticks(np.round(np.linspace(0.0, float(DQ_WIN_AH), 5), 2))
    ax_f.set_ylim(-0.34, 2.02)
    ax_f.set_yticks([step_off * i for i in range(4)])
    ax_f.set_yticklabels(["$\\psi_4$", "$\\psi_3$", "$\\psi_2$", "$\\psi_1$"])
    ax_f.set_xlabel("Partial Charge $\\Delta q$ (Ah)")
    ax_f.set_ylabel("Orthonormal Modes $\\mathbf{\\Psi}_{\\mathrm{CH}}$")
    ax_f.set_title(f"MATR Sobolev Modes ($K^*={k_star_m}$: {cum_e_mu[k_star_m-1]:.1f}%)")
    ax_f.legend(loc="lower right", bbox_to_anchor=(1.01, 0.00), fontsize=5.5, handlelength=1.15, labelspacing=0.18)

    ax_ins = ax_f.inset_axes([0.74, 0.49, 0.25, 0.43])
    ks_all = np.arange(1, k_cap + 1)
    ax_ins.fill_between(ks_all, cum_e_mu - cum_e_sd, cum_e_mu + cum_e_sd, color=PALETTE["ours"], alpha=0.18)
    ax_ins.plot(ks_all, cum_e_mu, "o-", color=PALETTE["ours"], lw=1.1, ms=2.1)
    ax_ins.axvline(k_star_m, color=PALETTE["warn"], lw=0.75, ls="--")
    ax_ins.scatter([k_star_m], [cum_e_mu[k_star_m - 1]], s=18, color=PALETTE["warn"], zorder=5)
    ax_ins.set_xlim(1, k_cap)
    ax_ins.set_ylim(25.0, 102.0)
    ax_ins.set_xticks([1, 4, k_star_m])
    ax_ins.set_yticks([40, 70, 95])
    ax_ins.tick_params(labelsize=5.5, length=1.8, pad=1.0)
    ax_ins.set_xlabel("Rank $k$", fontsize=5.6, labelpad=1.0)
    ax_ins.set_ylabel("Var. (%)", fontsize=5.5, labelpad=1.0)
    ax_ins.set_title("Cum. Energy", fontsize=5.6, pad=2.0, color=PALETTE["ours"])

    del d1_m, irel_m, p_ours_5s, p_van_5s
    gc.collect()

    return save_pub_figure(fig, "fig2_singularity_and_spinodal_manifold", manifest)


if __name__ == "__main__":
    make_fig2_singularity_and_spinodal_manifold()
