"""Figure 6: 3D Cell-Balanced JA-CP Risk Manifold, Stratum Adaptation, and 298-Cell Calibration Audit."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from config import (
    CKPT_DIR,
    HUST_CACHE_NPZ,
    MATR_CACHE_NPZ,
    N_FOLDS,
    RESULTS_DIR,
    SEEDS_MAIN,
    SPLIT_MANIFEST_JSON,
)
from models.spinodal_softs import JacobianAdaptiveConformalCalibrator
from step1_ingest_readonly import get_fold_role_masks

from .style_and_data import (
    COHORT_CACHE_MAP,
    PALETTE,
    apply_nature_rcparams,
    compute_per_cell_oof_metrics,
    draw_callout_pill,
    draw_raincloud,
    format_clean_cell_id,
    load_csv_rows,
    load_json_file,
    panel_tag,
    panel_tag_3d,
    save_pub_figure,
    style_3d_axis,
)


def _restore_calibrator_from_ckpt(cal_params: Dict[str, Any]) -> JacobianAdaptiveConformalCalibrator:
    cal = JacobianAdaptiveConformalCalibrator(
        alpha=0.05,
        eps_j=float(cal_params["eps_j"]),
        nu=float(cal_params["nu"]),
    )
    cal.sigma_floor = float(cal_params["sigma_floor"])
    cal.alpha_j = float(cal_params["alpha_j"])
    cal.t1 = float(cal_params["t1"])
    cal.t2 = float(cal_params["t2"])
    cal.q_strata = np.asarray(cal_params["q_strata"], dtype=np.float64).copy()
    cal.q_homo = float(cal_params["q_homo"])
    return cal


def _compute_wo_jacp_per_cell_cov() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute exact 5-seed OOF per-cell 95% coverage and max cycle life for w/o-JACP across all 298 cells."""
    cov_by_cohort: Dict[str, np.ndarray] = {}
    life_by_cohort: Dict[str, np.ndarray] = {}
    for cohort, c_path in COHORT_CACHE_MAP.items():
        with np.load(c_path, allow_pickle=False) as dc:
            y_true = dc["y_soh"].astype(np.float64)
            cids = dc["cell_id"]
            cycs = dc["cyc_num"].astype(np.int32)
        wj_path = os.path.join(CKPT_DIR, f"stage4_ablation_{cohort}_wo_jacp.npz")
        with np.load(wj_path, allow_pickle=False) as dwj:
            lo_5s = dwj["oof_lo"].astype(np.float64)
            hi_5s = dwj["oof_hi"].astype(np.float64)
        cov_5s = ((y_true[None, :] >= lo_5s) & (y_true[None, :] <= hi_5s)).astype(np.float64) * 100.0
        uniq_cids = np.unique(cids)
        c_cov_list: List[float] = []
        c_life_list: List[float] = []
        for cid in uniq_cids:
            m = cids == cid
            c_cov_list.append(float(np.mean(np.mean(cov_5s[:, m], axis=1))))
            c_life_list.append(float(np.max(cycs[m])))
        cov_by_cohort[cohort] = np.asarray(c_cov_list, dtype=np.float64)
        life_by_cohort[cohort] = np.asarray(c_life_list, dtype=np.float64)
    return cov_by_cohort, life_by_cohort


def _roles_from_manifest_or_cache(
    cohort_manifest: Dict[str, Any],
    cids: np.ndarray,
    fids: np.ndarray,
    pars: np.ndarray,
) -> List[Dict[str, np.ndarray]]:
    """Verify split_manifest_005.json fold/parity maps against cached arrays and build 4-way fold masks."""
    fold_map = cohort_manifest["folds"]
    par_map = cohort_manifest["sub_parity"]
    fids_m = np.array([int(fold_map[str(c)]) for c in cids], dtype=np.int32)
    pars_m = np.array([int(par_map[str(c)]) for c in cids], dtype=np.int32)
    if not (np.array_equal(fids_m, fids) and np.array_equal(pars_m, pars)):
        fids = fids_m
        pars = pars_m
    n_uniq = len(np.unique(cids))
    return [get_fold_role_masks(fids, pars, f, n_uniq) for f in range(N_FOLDS)]


def make_fig6_conformal_3d_surface_and_calibration(
    manifest: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Render Figure 6 (6 panels a-f): 3D JA-CP Risk Manifold & Multi-Cohort Conformal Calibration Audit."""
    apply_nature_rcparams()

    t3_rows = load_csv_rows("table3_ablations.csv")
    t3_map = {(r["cohort"], r["ablation_key"]): r for r in t3_rows}
    split_man = load_json_file(SPLIT_MANIFEST_JSON)

    # Load MATR & HUST cached metadata + 5-seed OOF predictions
    with np.load(MATR_CACHE_NPZ, allow_pickle=False) as dm:
        y_m = dm["y_soh"].astype(np.float64)
        j_m = dm["j_norm"].astype(np.float64)
        cyc_m = dm["cyc_num"].astype(np.int32)
        cid_m = dm["cell_id"]
        fid_m = dm["fold_id"].astype(np.int32)
        par_m = dm["sub_parity"].astype(np.int32)

    with np.load(HUST_CACHE_NPZ, allow_pickle=False) as dh:
        y_h = dh["y_soh"].astype(np.float64)
        j_h = dh["j_norm"].astype(np.float64)
        cyc_h = dh["cyc_num"].astype(np.int32)
        cid_h = dh["cell_id"]
        fid_h = dh["fold_id"].astype(np.int32)
        par_h = dh["sub_parity"].astype(np.int32)

    oof_path = os.path.join(RESULTS_DIR, "stage3_oof_predictions.npz")
    with np.load(oof_path, allow_pickle=False) as doof:
        pred_m_5s = doof["MATR_spinodal_full_pred"].astype(np.float64)
        lo_m_5s = doof["MATR_spinodal_full_lo"].astype(np.float64)
        hi_m_5s = doof["MATR_spinodal_full_hi"].astype(np.float64)
        pred_h_5s = doof["HUST_spinodal_full_pred"].astype(np.float64)
        lo_h_5s = doof["HUST_spinodal_full_lo"].astype(np.float64)
        hi_h_5s = doof["HUST_spinodal_full_hi"].astype(np.float64)

    # Load all 25 (5 folds x 5 seeds) MATR fitted JA-CP calibrators on CPU for exact 5-seed Theorem 2 surface
    cals_matr_25: List[JacobianAdaptiveConformalCalibrator] = []
    for s_val in SEEDS_MAIN:
        for f_idx in range(N_FOLDS):
            st_cal_i = torch.load(
                os.path.join(CKPT_DIR, f"weights_MATR_spinodal_full_f{f_idx}_s{s_val}.pt"),
                map_location="cpu",
                weights_only=False,
            )
            cals_matr_25.append(_restore_calibrator_from_ckpt(st_cal_i["cal_params"]))
            del st_cal_i
    t1_matr_mean = float(np.mean([c.t1 for c in cals_matr_25]))

    fig = plt.figure(figsize=(10.2, 7.35))
    gs_top = GridSpec(
        1, 3,
        figure=fig,
        left=0.055, right=0.985, top=0.935, bottom=0.545,
        width_ratios=[1.22, 0.94, 0.95],
        wspace=0.40,
    )
    gs_bot = GridSpec(
        1, 3,
        figure=fig,
        left=0.065, right=0.985, top=0.435, bottom=0.065,
        width_ratios=[0.98, 1.00, 0.96],
        wspace=0.50,
    )

    # ==========================================================================
    # Panel a: 3D Cell-Balanced JA-CP Risk Manifold & Floor Contour Projection
    # ==========================================================================
    ax_a = fig.add_subplot(gs_top[0, 0], projection="3d")
    style_3d_axis(ax_a, elev=22.0, azim=-54.0)
    ax_a.set_box_aspect((1.08, 1.05, 0.88))
    # Place z-axis on left vertical spine so it never collides with the right colorbar
    ax_a.zaxis._axinfo["juggled"] = (1, 2, 0)
    panel_tag_3d(ax_a, "a", x=-0.05, y=1.03)

    # Per-cell normalized aging progress (%) across MATR 169 cells
    life_pct_m = np.empty_like(y_m)
    for uc in np.unique(cid_m):
        mc = cid_m == uc
        c_vals = cyc_m[mc].astype(np.float64)
        c_span = max(float(np.max(c_vals) - np.min(c_vals)), 1.0)
        life_pct_m[mc] = 100.0 * (c_vals - float(np.min(c_vals))) / c_span

    pred_m_mean = np.mean(pred_m_5s, axis=0)
    j_lo, j_hi = [float(x) for x in np.quantile(j_m, [0.005, 0.985])]
    j_grid = np.linspace(j_lo, j_hi, 38)
    p_grid = np.linspace(0.0, 100.0, 36)
    J_mesh, P_mesh = np.meshgrid(j_grid, p_grid)

    # Smooth 2D Nadaraya-Watson empirical mean SOH manifold over (||J_q||, Life %)
    bw_j = 0.16 * (j_hi - j_lo)
    bw_p = 13.5
    Z_mu = np.empty_like(J_mesh)
    for ri in range(J_mesh.shape[0]):
        dy2 = ((life_pct_m - P_mesh[ri, 0]) / bw_p) ** 2
        wy = np.exp(-0.5 * np.minimum(dy2, 50.0))
        for ci in range(J_mesh.shape[1]):
            dx2 = ((j_m - J_mesh[ri, ci]) / bw_j) ** 2
            w_tot = wy * np.exp(-0.5 * np.minimum(dx2, 50.0))
            Z_mu[ri, ci] = float(np.sum(w_tot * pred_m_mean) / (np.sum(w_tot) + 1e-12))

    # Exact 25-calibrator ensemble half-width W_0.95(||J_q||) with gentle knot smoothing for clean 3D mesh
    W_raw_1d = np.mean([c.half_width(j_grid, homoscedastic=False) for c in cals_matr_25], axis=0)
    W_1d = gaussian_filter(W_raw_1d, sigma=0.85, mode="nearest")
    W_mesh = np.broadcast_to(W_1d[None, :], J_mesh.shape).copy()

    Z_lo = Z_mu - W_mesh
    Z_hi = Z_mu + W_mesh

    surf_cmap = LinearSegmentedColormap.from_list(
        "navy_cobalt_soh",
        [PALETTE["ours"], PALETTE["hinv"], PALETTE["ours_soft"]],
    )
    floor_cmap = LinearSegmentedColormap.from_list(
        "jacp_width_floor",
        ["#EBF4FF", "#90CDF4", PALETTE["hinv"], PALETTE["vanilla_softs"], PALETTE["warn"]],
    )

    z_min_data = float(np.min(Z_lo))
    z_max_data = float(np.max(Z_hi))
    z_floor = z_min_data - 0.24 * (z_max_data - z_min_data)

    # Floor contour projection of JA-CP Half-Width W_0.95(||J_q||)
    cf_floor = ax_a.contourf(
        J_mesh, P_mesh, W_mesh,
        zdir="z", offset=z_floor, levels=14, cmap=floor_cmap, alpha=0.88,
    )
    ax_a.plot(
        [t1_matr_mean, t1_matr_mean], [0.0, 100.0], [z_floor + 0.05, z_floor + 0.05],
        ls="--", lw=1.1, color=PALETTE["warn"], zorder=6,
    )

    # Lower & Upper 95% JA-CP Risk Envelopes + Central Predicted SOH Manifold
    ax_a.plot_surface(
        J_mesh, P_mesh, Z_lo,
        color=PALETTE["hinv"], alpha=0.17, linewidth=0.0, antialiased=True, shade=False,
    )
    ax_a.plot_surface(
        J_mesh, P_mesh, Z_mu,
        cmap=surf_cmap, alpha=0.84, linewidth=0.18, edgecolor="#FFFFFF55", antialiased=True,
    )
    ax_a.plot_surface(
        J_mesh, P_mesh, Z_hi,
        color=PALETTE["ours_soft"], alpha=0.22, linewidth=0.0, antialiased=True, shade=False,
    )
    ax_a.plot(j_grid, np.full_like(j_grid, 100.0), Z_hi[-1, :], color=PALETTE["hinv"], lw=1.0, ls="-")
    ax_a.plot(j_grid, np.full_like(j_grid, 100.0), Z_lo[-1, :], color=PALETTE["hinv"], lw=1.0, ls="-")
    ax_a.plot(np.full_like(p_grid, j_lo), p_grid, Z_hi[:, 0], color=PALETTE["warn"], lw=1.15, ls="-")
    ax_a.plot(np.full_like(p_grid, j_lo), p_grid, Z_lo[:, 0], color=PALETTE["warn"], lw=1.15, ls="-")

    rng_a = np.random.RandomState(2026)
    mask_in_box = (j_m >= j_lo) & (j_m <= j_hi) & (y_m >= z_floor + 2.0)
    idx_cand = np.where(mask_in_box)[0]
    sub_idx = rng_a.choice(idx_cand, size=min(360, len(idx_cand)), replace=False)
    ax_a.scatter(
        j_m[sub_idx], life_pct_m[sub_idx], y_m[sub_idx],
        s=2.8, c=PALETTE["ink"], alpha=0.26, depthshade=False, rasterized=True,
    )

    ax_a.set_xlim(j_lo, j_hi)
    ax_a.set_ylim(0.0, 100.0)
    ax_a.set_zlim(z_floor, z_max_data + 1.5)
    ax_a.set_xlabel("$\\|\\mathcal{J}_q\\|$ (V/Ah)", fontsize=6.4, labelpad=2.0)
    ax_a.set_ylabel("Retrospective Life (%)", fontsize=6.2, labelpad=2.0)
    ax_a.text2D(
        -0.11, 0.50, "SOH & 95% JA-CP (%)",
        transform=ax_a.transAxes, rotation=90, va="center", ha="center",
        fontsize=6.3, color=PALETTE["ink"], clip_on=False,
    )
    ax_a.set_title("3D JA-CP Surface & Floor $W_{0.95}$", fontsize=7.6, pad=5.0)

    cb_a = fig.colorbar(cf_floor, ax=ax_a, shrink=0.56, aspect=15, pad=0.05)
    cb_a.set_label("Floor $W_{0.95}$ (%)", fontsize=5.8, labelpad=2.5)
    cb_a.ax.tick_params(labelsize=5.5, length=2.0)
    cb_a.ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))

    ax_a.text2D(
        0.04, 0.88,
        f"Flat $\\mathcal{{B}}_1$ ($\\leq {t1_matr_mean:.2f}$): $W_{{0.95}}$ flares",
        transform=ax_a.transAxes, fontsize=5.6, fontweight="bold", color=PALETTE["warn"],
        bbox={"boxstyle": "round,pad=0.16", "facecolor": PALETTE["warn_bg"], "edgecolor": PALETTE["warn"], "lw": 0.5, "alpha": 0.92},
    )

    # ==========================================================================
    # Panel b: 4-Cohort Flat-B1 Coverage & In-Bar Width Audit (Homo CP vs JA-CP)
    # ==========================================================================
    ax_b = fig.add_subplot(gs_top[0, 1])
    panel_tag(ax_b, "b", x=-0.15, y=1.05)

    cohorts_b = ["MATR", "HUST", "SNL", "NAION"]
    coh_labels_b = [
        f"MATR\n({t3_map[('MATR', 'full_ours')]['n_cells']}c)",
        f"HUST\n({t3_map[('HUST', 'full_ours')]['n_cells']}c)",
        f"SNL\n({t3_map[('SNL', 'full_ours')]['n_cells']}c)",
        f"Na-ion\n({t3_map[('NAION', 'full_ours')]['n_cells']}c)",
    ]
    picp_homo = [float(t3_map[(c, "wo_jacp")]["picp95_flat_B1_pct"]) for c in cohorts_b]
    picp_jacp = [float(t3_map[(c, "full_ours")]["picp95_flat_B1_pct"]) for c in cohorts_b]
    mpiw_homo = [float(t3_map[(c, "wo_jacp")]["mpiw95_flat_B1_pct"]) for c in cohorts_b]
    mpiw_jacp = [float(t3_map[(c, "full_ours")]["mpiw95_flat_B1_pct"]) for c in cohorts_b]

    xb = np.arange(len(cohorts_b))
    wb = 0.37
    bars_h = ax_b.bar(
        xb - 0.20, picp_homo, width=wb * 0.88,
        color=PALETTE["vanilla_softs"], alpha=0.88, edgecolor=PALETTE["charcoal"], linewidth=0.45,
        label="Homoscedastic CP",
    )
    bars_j = ax_b.bar(
        xb + 0.20, picp_jacp, width=wb * 0.88,
        color=PALETTE["ours"], alpha=0.94, edgecolor=PALETTE["ink"], linewidth=0.55,
        label="JA-CP (Ours)",
    )
    ax_b.axhline(95.0, color=PALETTE["warn"], ls="--", lw=1.25, zorder=5, label="95% Target")

    y_base_b = 82.0
    for gi in range(len(cohorts_b)):
        ph, pj = picp_homo[gi], picp_jacp[gi]
        wh, wj = mpiw_homo[gi], mpiw_jacp[gi]
        # Stagger top text slightly if adjacent bars have nearly identical height
        dy_j = 0.72 if abs(pj - ph) < 0.35 else 0.28
        for bx, p_val, w_val, is_ours, dy_top in [
            (bars_h[gi], ph, wh, False, 0.26),
            (bars_j[gi], pj, wj, True, dy_j),
        ]:
            cx_b = bx.get_x() + bx.get_width() / 2.0
            ax_b.text(
                cx_b, p_val + dy_top, f"{p_val:.1f}%",
                ha="center", va="bottom", fontsize=5.5,
                fontweight="bold" if is_ours else "normal",
                color=PALETTE["ours"] if is_ours else PALETTE["charcoal"],
            )
            mid_y = 0.5 * (y_base_b + min(p_val, 94.6))
            ax_b.text(
                cx_b, mid_y, f"MPIW={w_val:.1f}",
                ha="center", va="center", rotation=90,
                fontsize=5.2, fontweight="bold", color="white",
            )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(coh_labels_b, fontsize=6.1)
    ax_b.set_ylim(y_base_b, 102.8)
    ax_b.set_yticks([85, 90, 95, 100])
    ax_b.set_ylabel("Flat-$\\mathcal{B}_1$ Coverage $\\mathrm{PICP}_{95}$ (%)")
    ax_b.set_title("Flat-$\\mathcal{B}_1$ Coverage & In-Bar Width", fontsize=7.6)
    ax_b.legend(loc="upper right", fontsize=5.6, ncol=1, handlelength=1.25, labelspacing=0.22)
    ax_b.grid(axis="y", ls=":", alpha=0.38)

    # ==========================================================================
    # Panel c: Observability Tertile Adaptation Gradient (B1 -> B2 -> B3)
    # ==========================================================================
    ax_c = fig.add_subplot(gs_top[0, 2])
    panel_tag(ax_c, "c", x=-0.15, y=1.05)

    roles_m = _roles_from_manifest_or_cache(split_man["cohorts"]["MATR"], cid_m, fid_m, par_m)
    roles_h = _roles_from_manifest_or_cache(split_man["cohorts"]["HUST"], cid_h, fid_h, par_h)

    tertile_stats: Dict[str, Dict[str, Any]] = {}
    for cname, y_arr, j_arr, roles_c, f_lo, f_hi in [
        ("MATR", y_m, j_m, roles_m, lo_m_5s, hi_m_5s),
        ("HUST", y_h, j_h, roles_h, lo_h_5s, hi_h_5s),
    ]:
        with np.load(os.path.join(CKPT_DIR, f"stage4_ablation_{cname}_wo_jacp.npz"), allow_pickle=False) as dwj:
            w_lo = dwj["oof_lo"].astype(np.float64)
            w_hi = dwj["oof_hi"].astype(np.float64)
        masks_t = [np.zeros(len(y_arr), dtype=bool) for _ in range(3)]
        for f in range(N_FOLDS):
            vc_f, te_f = roles_c[f]["val_calib"], roles_c[f]["outer_test"]
            t1_f, t2_f = [float(x) for x in np.quantile(j_arr[vc_f], [1.0 / 3.0, 2.0 / 3.0])]
            masks_t[0][te_f] = j_arr[te_f] <= t1_f
            masks_t[1][te_f] = (j_arr[te_f] > t1_f) & (j_arr[te_f] <= t2_f)
            masks_t[2][te_f] = j_arr[te_f] > t2_f

        w_jacp_m, w_jacp_sd, w_homo_m, cov_jacp_m = [], [], [], []
        for mt in masks_t:
            wj_s = np.mean(f_hi[:, mt] - f_lo[:, mt], axis=1)
            wh_s = np.mean(w_hi[:, mt] - w_lo[:, mt], axis=1)
            cj_s = np.mean((y_arr[None, mt] >= f_lo[:, mt]) & (y_arr[None, mt] <= f_hi[:, mt]), axis=1) * 100.0
            w_jacp_m.append(float(np.mean(wj_s)))
            w_jacp_sd.append(float(np.std(wj_s)))
            w_homo_m.append(float(np.mean(wh_s)))
            cov_jacp_m.append(float(np.mean(cj_s)))
        tertile_stats[cname] = {
            "w_jacp": np.array(w_jacp_m),
            "w_jacp_sd": np.array(w_jacp_sd),
            "w_homo": np.array(w_homo_m),
            "cov_jacp": np.array(cov_jacp_m),
        }

    xc = np.array([0.0, 1.0, 2.0])
    for cname, col_j, col_h, mk in [
        ("HUST", PALETTE["hinv"], PALETTE["vanilla_softs"], "s"),
        ("MATR", PALETTE["ours"], PALETTE["lightgbm"], "o"),
    ]:
        st_c = tertile_stats[cname]
        ax_c.plot(xc, st_c["w_homo"], ls="--", marker=mk, ms=3.8, lw=1.15, color=col_h, alpha=0.85, label=f"{cname} Homo CP")
        ax_c.plot(xc, st_c["w_jacp"], ls="-", marker=mk, ms=4.6, lw=1.75, color=col_j, label=f"{cname} JA-CP")
        ax_c.fill_between(
            xc,
            st_c["w_jacp"] - st_c["w_jacp_sd"],
            st_c["w_jacp"] + st_c["w_jacp_sd"],
            color=col_j, alpha=0.14,
        )

    # Annotate B1 expansion & B3 sharpening deltas dynamically
    dw_m_b1 = float(tertile_stats["MATR"]["w_jacp"][0] - tertile_stats["MATR"]["w_homo"][0])
    dw_h_b1 = float(tertile_stats["HUST"]["w_jacp"][0] - tertile_stats["HUST"]["w_homo"][0])
    dw_h_b3 = float(tertile_stats["HUST"]["w_jacp"][2] - tertile_stats["HUST"]["w_homo"][2])

    ax_c.annotate(
        f"$+{dw_h_b1:.2f}\\%$ ($\\mathcal{{B}}_1$)\n{tertile_stats['HUST']['cov_jacp'][0]:.1f}% cov",
        xy=(0.0, tertile_stats["HUST"]["w_jacp"][0]),
        xytext=(0.18, tertile_stats["HUST"]["w_jacp"][0] + 0.85),
        fontsize=5.5, fontweight="bold", color=PALETTE["hinv"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["hinv"], "lw": 0.65},
    )
    ax_c.annotate(
        f"${dw_h_b3:+.2f}\\%$ ($\\mathcal{{B}}_3$ sharp)",
        xy=(2.0, tertile_stats["HUST"]["w_jacp"][2]),
        xytext=(1.15, tertile_stats["HUST"]["w_jacp"][2] - 1.35),
        fontsize=5.5, fontweight="bold", color=PALETTE["gain"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["gain"], "lw": 0.65},
    )
    ax_c.annotate(
        f"$+{dw_m_b1:.2f}\\%$ ({tertile_stats['MATR']['cov_jacp'][0]:.1f}%)",
        xy=(0.0, tertile_stats["MATR"]["w_jacp"][0]),
        xytext=(0.20, tertile_stats["MATR"]["w_jacp"][0] + 0.55),
        fontsize=5.5, fontweight="bold", color=PALETTE["ours"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["ours"], "lw": 0.65},
    )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["Flat $\\mathcal{B}_1$\n(Low $\\|\\mathcal{J}_q\\|$)", "Mid $\\mathcal{B}_2$\n(Trans.)", "Steep $\\mathcal{B}_3$\n(High $\\|\\mathcal{J}_q\\|$)"], fontsize=6.0)
    ax_c.set_ylim(7.6, 16.4)
    ax_c.set_ylabel("5-Seed 95% Interval $\\mathrm{MPIW}_{95}$ (pp)")
    ax_c.set_title("Pooled Tertile Width ($\\mathcal{B}_1 \\to \\mathcal{B}_3$)", fontsize=7.6)
    ax_c.legend(loc="upper right", fontsize=5.5, ncol=1, handlelength=1.35, labelspacing=0.20)
    ax_c.grid(axis="y", ls=":", alpha=0.38)

    # ==========================================================================
    # Panel d: Multi-Level Empirical Calibration Reliability Diagram (50%..98%)
    # ==========================================================================
    ax_d = fig.add_subplot(gs_bot[0, 0])
    panel_tag(ax_d, "d", x=-0.14, y=1.05)

    nom_levels = np.array([0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98], dtype=np.float64)
    nom_pct = nom_levels * 100.0

    # Shaded valid safety super-coverage region vs under-coverage risk zone
    diag_grid = np.linspace(48.0, 100.0, 100)
    ax_d.fill_between(diag_grid, diag_grid, 100.5, color=PALETTE["gain_bg"], alpha=0.45, lw=0.0)
    ax_d.fill_between(diag_grid, 48.0, diag_grid, color=PALETTE["warn_bg"], alpha=0.35, lw=0.0)
    ax_d.plot(diag_grid, diag_grid, ls="--", lw=1.0, color=PALETTE["charcoal"], label="Ideal $1:1$ Diagonal")
    ax_d.axvline(95.0, ls=":", lw=0.8, color=PALETTE["muted"])

    for cname, y_arr, j_arr, cids_arr, roles_c, pred_5s, col_j, col_h, mk in [
        ("MATR", y_m, j_m, cid_m, roles_m, pred_m_5s, PALETTE["ours"], PALETTE["lightgbm"], "o"),
        ("HUST", y_h, j_h, cid_h, roles_h, pred_h_5s, PALETTE["hinv"], PALETTE["vanilla_softs"], "s"),
    ]:
        b1_mask = np.zeros(len(y_arr), dtype=bool)
        for f in range(N_FOLDS):
            vc_f, te_f = roles_c[f]["val_calib"], roles_c[f]["outer_test"]
            t1_f = float(np.quantile(j_arr[vc_f], 1.0 / 3.0))
            b1_mask[te_f] = j_arr[te_f] <= t1_f

        obs_jacp_lv, obs_homo_lv = [], []
        for lv in nom_levels:
            alpha_lv = float(1.0 - lv)
            cj_seeds, ch_seeds = [], []
            for si in range(pred_5s.shape[0]):
                lo_j, hi_j = np.empty(len(y_arr)), np.empty(len(y_arr))
                lo_h, hi_h = np.empty(len(y_arr)), np.empty(len(y_arr))
                for f in range(N_FOLDS):
                    vc_f, te_f = roles_c[f]["val_calib"], roles_c[f]["outer_test"]
                    cal_lv = JacobianAdaptiveConformalCalibrator(alpha=alpha_lv).fit(
                        pred_5s[si, vc_f], y_arr[vc_f], j_arr[vc_f], cids_arr[vc_f]
                    )
                    lo_j[te_f], hi_j[te_f] = cal_lv.predict_interval(pred_5s[si, te_f], j_arr[te_f], homoscedastic=False)
                    q_naive = float(np.quantile(np.abs(y_arr[vc_f] - pred_5s[si, vc_f]), lv))
                    lo_h[te_f] = pred_5s[si, te_f] - q_naive
                    hi_h[te_f] = pred_5s[si, te_f] + q_naive
                cj_seeds.append(float(np.mean((y_arr[b1_mask] >= lo_j[b1_mask]) & (y_arr[b1_mask] <= hi_j[b1_mask])) * 100.0))
                ch_seeds.append(float(np.mean((y_arr[b1_mask] >= lo_h[b1_mask]) & (y_arr[b1_mask] <= hi_h[b1_mask])) * 100.0))
            obs_jacp_lv.append(float(np.mean(cj_seeds)))
            obs_homo_lv.append(float(np.mean(ch_seeds)))

        ax_d.plot(nom_pct, obs_homo_lv, ls="--", marker=mk, ms=3.5, lw=1.1, color=col_h, alpha=0.85, label=f"{cname} Unweighted Homo")
        ax_d.plot(nom_pct, obs_jacp_lv, ls="-", marker=mk, ms=4.2, lw=1.65, color=col_j, label=f"{cname} JA-CP ($\\mathcal{{B}}_1$)")

    draw_callout_pill(
        ax_d, 0.67, 0.16,
        "Valid Safety Zone ($\\geq 1-\\alpha$)",
        fg=PALETTE["gain"], bg=PALETTE["gain_bg"], ec=PALETTE["gain"], fontsize=5.6,
    )
    ax_d.set_xlim(48.5, 100.0)
    ax_d.set_ylim(48.5, 101.2)
    ax_d.set_xlabel("Nominal Target Confidence $1 - \\alpha$ (%)")
    ax_d.set_ylabel("Observed Flat-$\\mathcal{B}_1$ Coverage (%)")
    ax_d.set_title("Multi-Level $\\mathcal{B}_1$ Reliability (MATR & HUST)", fontsize=7.5)
    ax_d.legend(loc="upper left", fontsize=5.5, handlelength=1.35, labelspacing=0.20)
    ax_d.grid(True, ls=":", alpha=0.35)

    # ==========================================================================
    # Panel e: Dynamic 4-Stage Discharge Intra-Trajectory Singularity Zoom (HUST)
    # ==========================================================================
    ax_e = fig.add_subplot(gs_bot[0, 1])
    panel_tag(ax_e, "e", x=-0.15, y=1.05)

    po_h = np.mean(pred_h_5s, axis=0)
    lo_h = np.mean(lo_h_5s, axis=0)
    hi_h = np.mean(hi_h_5s, axis=0)
    t1_h = float(np.quantile(j_h, 1.0 / 3.0))

    best_hc, best_s0, best_jvar = None, 0, -1.0
    for cid in np.unique(cid_h):
        mh = cid_h == cid
        ord_c = np.argsort(cyc_h[mh])
        ys_c = y_h[mh][ord_c]
        js_c = j_h[mh][ord_c]
        ws_c = (hi_h[mh] - lo_h[mh])[ord_c]
        for s0 in range(0, max(1, len(ys_c) - 39), 5):
            sl = slice(s0, s0 + 40)
            if len(ys_c[sl]) == 40 and float(np.max(ys_c[sl])) <= 101.5:
                if int(np.sum(js_c[sl] <= t1_h)) >= 8 and int(np.sum(js_c[sl] > t1_h)) >= 8:
                    jv = float(np.std(ws_c[sl]))
                    if jv > best_jvar:
                        best_jvar, best_hc, best_s0 = jv, cid, s0

    mh = cid_h == best_hc
    ord_h = np.argsort(cyc_h[mh])
    sl_win = slice(best_s0, best_s0 + 40)
    cxh = cyc_h[mh][ord_h][sl_win]
    yth = y_h[mh][ord_h][sl_win]
    yoh = po_h[mh][ord_h][sl_win]
    ylh = lo_h[mh][ord_h][sl_win]
    yhh = hi_h[mh][ord_h][sl_win]
    jch = j_h[mh][ord_h][sl_win]
    hw_h = 0.5 * (yhh - ylh)

    ax_e.fill_between(cxh, ylh, yhh, color=PALETTE["ours_soft"], alpha=0.32, label="95% JA-CP Band")
    ax_e.plot(cxh, yoh, "-", color=PALETTE["ours"], lw=1.45, label="Ours $\\hat{y}$")
    b1_pts = jch <= t1_h
    ax_e.scatter(cxh[b1_pts], yth[b1_pts], c=PALETTE["warn"], s=17, zorder=5, label="Flat $\\mathcal{B}_1$ True SOH")
    ax_e.scatter(cxh[~b1_pts], yth[~b1_pts], c=PALETTE["gain"], marker="^", s=16, zorder=5, label="High-$\\|\\mathcal{J}_q\\|$ True SOH")

    ax_e2 = ax_e.twinx()
    ax_e2.spines["top"].set_visible(False)
    ax_e2.spines["right"].set_color(PALETTE["lightgbm"])
    ax_e2.plot(cxh, hw_h, "-.", color=PALETTE["lightgbm"], lw=1.25, label="Half-Width $W_{0.95}$")
    ax_e2.set_ylabel("Half-Width $W_{0.95}$ (%)", color=PALETTE["lightgbm"], fontsize=6.2, labelpad=2.2)
    ax_e2.tick_params(axis="y", colors=PALETTE["lightgbm"], labelsize=5.8, pad=1.5)

    # Separate SOH track (middle) and W_0.95 spike track (bottom) cleanly with generous legend headroom at top!
    soh_lo_vis = float(np.min(ylh))
    soh_hi_vis = float(np.max(yhh))
    soh_span = soh_hi_vis - soh_lo_vis
    hw_min, hw_max = float(np.min(hw_h)), float(np.max(hw_h))
    ax_e.set_ylim(soh_lo_vis - 0.52 * soh_span, soh_hi_vis + 0.56 * soh_span)
    ax_e.set_yticks([80, 90, 100, 110])
    ax_e2.set_ylim(hw_min - 0.4, hw_max + 3.10 * (hw_max - hw_min + 1.0))
    hw_ticks = np.round(np.linspace(hw_min, hw_max, 3), 1)
    ax_e2.set_yticks(hw_ticks)

    clean_hc = format_clean_cell_id(str(best_hc))
    ax_e.set_xlabel("4-Stage Discharge Cycle Index (40-Win Zoom)")
    ax_e.set_ylabel("State of Health (%)")
    ax_e.set_title(f"Adaptive Width ({clean_hc}; biased case)", fontsize=7.3)
    h1e, l1e = ax_e.get_legend_handles_labels()
    h2e, l2e = ax_e2.get_legend_handles_labels()
    ax_e.legend(h1e + h2e, l1e + l2e, loc="upper left", ncol=2, fontsize=5.5, columnspacing=0.55, handlelength=1.2)
    ax_e.grid(axis="y", ls=":", alpha=0.35)

    # ==========================================================================
    # Panel f: 298-Cell Per-Cell Conditional Coverage Raincloud Audit
    # ==========================================================================
    ax_f = fig.add_subplot(gs_bot[0, 2])
    panel_tag(ax_f, "f", x=-0.16, y=1.05)

    oof_cell_metrics = compute_per_cell_oof_metrics(["spinodal_full"])["spinodal_full"]
    cell_cov_ours = oof_cell_metrics["cell_cov95"]
    cell_cohorts = oof_cell_metrics["cohort"]
    wj_cov_by_coh, life_by_coh = _compute_wo_jacp_per_cell_cov()

    coh_order_f = ["NAION", "SNL", "HUST", "MATR"]
    datasets_f = [cell_cov_ours[cell_cohorts == c] for c in coh_order_f]
    colors_f = [PALETTE[c] for c in coh_order_f]
    pos_f = [0.0, 1.0, 2.0, 3.0]

    clip_q_f = (0.05, 1.0)
    draw_raincloud(
        ax_f,
        datasets=datasets_f,
        positions=pos_f,
        colors=colors_f,
        horizontal=True,
        violin_width=0.36,
        jitter_width=0.08,
        point_size=6.5,
        point_alpha=0.45,
        clip_quantiles=clip_q_f,
    )

    homo_means_f = [float(np.mean(wj_cov_by_coh[c])) for c in coh_order_f]
    ax_f.scatter(
        homo_means_f, [p - 0.14 for p in pos_f],
        marker="D", s=19, facecolor=PALETTE["vanilla_softs"], edgecolor=PALETTE["ink"],
        linewidths=0.65, zorder=7, label="Homo CP Mean",
    )
    ax_f.axvline(95.0, color=PALETTE["warn"], ls="--", lw=1.15, zorder=6, label="95% Target")

    all_lives = np.concatenate([life_by_coh[c] for c in ["MATR", "HUST", "SNL", "NAION"]])
    med_life = float(np.median(all_lives))
    short_mean = float(np.mean(cell_cov_ours[all_lives <= med_life]))
    long_mean = float(np.mean(cell_cov_ours[all_lives > med_life]))
    pooled_mean = float(np.mean(cell_cov_ours))

    draw_callout_pill(
        ax_f, 0.03, 0.96,
        f"{len(cell_cov_ours)}c Mean: {pooled_mean:.1f}%\nShort/Long: {short_mean:.1f}%/{long_mean:.1f}%",
        fg=PALETTE["ours"], bg=PALETTE["ours_pale"], ec=PALETTE["hinv"],
        fontsize=5.5, ha="left", va="top",
    )

    ylbls_f = [
        f"Na-ion\n({len(datasets_f[0])}c)",
        f"SNL\n({len(datasets_f[1])}c)",
        f"HUST\n({len(datasets_f[2])}c)",
        f"MATR\n({len(datasets_f[3])}c)",
    ]
    min_kde_tail = min(float(np.quantile(ds, clip_q_f[0])) for ds in datasets_f)
    x_left_f = min(45.0, min_kde_tail - 4.5)
    ax_f.set_yticks(pos_f)
    ax_f.set_yticklabels(ylbls_f, fontsize=5.9)
    ax_f.set_xlim(x_left_f, 102.8)
    ax_f.set_ylim(-0.48, 3.62)
    ax_f.set_xlabel("Per-Cell 5-Seed Coverage $\\mathrm{PICP}_{95}$ (%)")
    ax_f.set_title(f"Equal-Cell-Mass Audit ($N={len(cell_cov_ours)}$ Cells)", fontsize=7.6)
    ax_f.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), fontsize=5.5, handlelength=1.2, labelspacing=0.22)
    ax_f.grid(axis="x", ls=":", alpha=0.38)

    return save_pub_figure(fig, "fig6_conformal_3d_surface_and_calibration", manifest)


if __name__ == "__main__":
    make_fig6_conformal_3d_surface_and_calibration()
