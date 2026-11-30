"""Figure 8: Pointwise Saliency, 3D Coupled Electrochemical SHAP Surface, Waterfall Contrast & Regime Map."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import spearmanr
import torch

from config import (
    CKPT_DIR,
    D_CORE,
    D_MODEL,
    DQ_WIN_AH,
    K_BASIS_CAP,
    MATR_CACHE_NPZ,
    N_LAYERS,
    N_Q,
    N_SPLINE_GRIDS,
    RESULTS_DIR,
)
from models.spinodal_softs import SpinodalSOFTSNet

from .style_and_data import (
    PALETTE,
    apply_nature_rcparams,
    draw_callout_pill,
    format_channel_latex,
    format_clean_cell_id,
    load_csv_rows,
    panel_tag,
    panel_tag_3d,
    save_pub_figure,
    style_3d_axis,
)


def _compute_cpu_waveform_saliency() -> Dict[str, Any]:
    """Compute exact CPU input-gradient saliency s_k = sum_c |dy_hat / dX_{c,k}| on unseen Fold-0 MATR windows."""
    ckpt_path = os.path.join(CKPT_DIR, "weights_MATR_spinodal_full_f0_s2026.pt")
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mu = st["mu"]
    sd = st["sd"]
    y_mean_tr = float(st["y_mean_tr"])

    net = SpinodalSOFTSNet(
        c_in=13,
        seq_len=N_Q,
        k_basis=K_BASIS_CAP,
        d_model=D_MODEL,
        d_core=D_CORE,
        n_layers=N_LAYERS,
        n_grids=N_SPLINE_GRIDS,
    ).to("cpu").eval()
    net.load_state_dict(st["state_dict"])
    net.set_input_scaler(mu, sd)
    del st

    with np.load(MATR_CACHE_NPZ, allow_pickle=False) as dm:
        Xs = dm["X_sspc"].astype(np.float32)
        y_m = dm["y_soh"].astype(np.float64)
        j_m = dm["j_norm"].astype(np.float64)
        rctx = dm["raw_phys_ctx"].astype(np.float32)
        lam_s = dm["lam_step"].astype(np.float64)
        fids = dm["fold_id"].astype(np.int32)
        cids = dm["cell_id"]
        cycs = dm["cyc_num"].astype(np.int32)

    # Select unseen outer-test (fold 0) knee window with active two-phase staging & current step jump
    j_med = float(np.median(j_m[fids == 0]))
    cand_knee = np.where((fids == 0) & (y_m >= 76.0) & (y_m <= 81.5) & (lam_s > 0.25) & (j_m >= j_med))[0]
    if len(cand_knee) == 0:
        cand_knee = np.where((fids == 0) & (y_m <= 82.0))[0]
    idx_knee = int(cand_knee[len(cand_knee) // 2])

    # Also select unseen outer-test (fold 0) fresh BOL reference window for morphological staging contrast
    cand_bol = np.where((fids == 0) & (y_m >= 98.0) & (j_m >= j_med))[0]
    idx_bol = int(cand_bol[len(cand_bol) // 2]) if len(cand_bol) > 0 else int(np.argmax(y_m * (fids == 0)))

    x_std_np = (Xs[idx_knee : idx_knee + 1] - mu) / sd
    x_t = torch.tensor(x_std_np, dtype=torch.float32, device="cpu", requires_grad=True)
    rc_t = torch.tensor(rctx[idx_knee : idx_knee + 1], dtype=torch.float32, device="cpu")
    j_t = torch.tensor(j_m[idx_knee : idx_knee + 1], dtype=torch.float32, device="cpu")

    y_pred_c = net(x_t, raw_phys_ctx=rc_t, J_norm=j_t)
    y_pred_c.sum().backward()
    grad_ck = x_t.grad[0].detach().cpu().numpy().astype(np.float64)  # (13, 64)
    sal_total = np.sum(np.abs(grad_ck), axis=0)

    q_grid = np.linspace(0.0, float(DQ_WIN_AH), N_Q, dtype=np.float64)
    d1_knee = Xs[idx_knee, 1, :].astype(np.float64)
    d1_bol = Xs[idx_bol, 1, :].astype(np.float64)
    # Channel 0 stores U_tilde * 20.0 -> convert to mV via * 50.0
    u_tilde_mv = Xs[idx_knee, 0, :].astype(np.float64) * 50.0
    di_dq = np.abs(Xs[idx_knee, 8, :].astype(np.float64))

    del net
    return {
        "q_grid": q_grid,
        "d1_knee": d1_knee,
        "d1_bol": d1_bol,
        "u_tilde_mv": u_tilde_mv,
        "di_dq": di_dq,
        "sal_total": sal_total,
        "soh_knee": float(y_m[idx_knee]),
        "pred_knee": float(y_pred_c.item() + y_mean_tr),
        "soh_bol": float(y_m[idx_bol]),
        "cell_knee": format_clean_cell_id(str(cids[idx_knee])),
        "cyc_knee": int(cycs[idx_knee]),
    }


def _order_regime_rows_dynamically(reg_labels: List[str]) -> List[int]:
    """Order 5 BMS operating regimes monotonically: Clean -> Mild -> Moderate -> Severe -> Coarse Decimation."""
    target_tokens = ["clean", "mild", "moderate", "severe", "coarse"]
    ordered: List[int] = []
    for tok in target_tokens:
        for idx, raw_lbl in enumerate(reg_labels):
            if tok in raw_lbl.lower() and idx not in ordered:
                ordered.append(idx)
                break
    for idx in range(len(reg_labels)):
        if idx not in ordered:
            ordered.append(idx)
    return ordered


def make_fig8_electrochemical_attribution_and_regime_map(
    manifest: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Render Figure 8 (6 panels a-f): Pointwise Saliency, 3D SHAP Surface, Beeswarm, Knee Trend, Waterfall & Phase Map."""
    apply_nature_rcparams()

    sal_data = _compute_cpu_waveform_saliency()
    t2_rows = load_csv_rows("table2_main_benchmarks.csv")
    snl_lgbm = next(float(r["rmse_pct"]) for r in t2_rows if r["cohort"] == "SNL" and r["model_key"] == "lightgbm")
    snl_ours = next(float(r["rmse_pct"]) for r in t2_rows if r["cohort"] == "SNL" and r["model_key"] == "spinodal_full")

    shap_npz_path = os.path.join(RESULTS_DIR, "stage4_physics_and_shap.npz")
    with np.load(shap_npz_path, allow_pickle=False) as dp:
        sv = dp["shap_values_500x13"].astype(np.float64)
        fv = dp["shap_feat_intensity_500x13"].astype(np.float64)
        bv = dp["shap_base_values_500"].astype(np.float64)
        pv = dp["shap_pred_values_500"].astype(np.float64)
        yt = dp["shap_true_soh_500"].astype(np.float64)
        sp_en = dp["shap_spinodal_energy_500"].astype(np.float64)
        r_eff = dp["shap_r_eff_mohm_500"].astype(np.float64)
        ch_names = [str(x) for x in dp["shap_channel_names"]]
        k_idx = int(dp["waterfall_knee_idx"][0])
        h_idx = int(dp["waterfall_healthy_idx"][0])
        k_meta = str(dp["waterfall_knee_cell_cyc"][0])
        j_lbls = [str(x) for x in dp["phase_j_bin_labels"]]
        reg_lbls_raw = [str(x) for x in dp["phase_regime_labels"]]
        delta_mat_raw = dp["phase_delta_lgbm_minus_ours_5x6"].astype(np.float64)

    fig = plt.figure(figsize=(10.2, 7.4))
    gs_top = GridSpec(
        1, 3,
        figure=fig,
        left=0.058, right=0.985, top=0.935, bottom=0.545,
        width_ratios=[1.04, 1.14, 1.16],
        wspace=0.40,
    )
    gs_bot = GridSpec(
        1, 3,
        figure=fig,
        left=0.062, right=0.985, top=0.432, bottom=0.068,
        width_ratios=[0.96, 1.02, 1.16],
        wspace=0.47,
    )

    # Custom unified colormaps built strictly from PALETTE
    saliency_cmap = LinearSegmentedColormap.from_list(
        "saliency_hotspot",
        [PALETTE["ours"], PALETTE["hinv"], PALETTE["vanilla_softs"], PALETTE["warn"]],
    )
    div_ours_lgbm_cmap = LinearSegmentedColormap.from_list(
        "copper_white_navy",
        [PALETTE["lightgbm"], "#ED8936", "#FFFFFF", "#63B3ED", PALETTE["ours"]],
    )
    feat_val_cmap = LinearSegmentedColormap.from_list(
        "navy_ice_copper",
        [PALETTE["hinv"], "#CBD5E1", PALETTE["lightgbm"]],
    )
    soh_seq_cmap = LinearSegmentedColormap.from_list(
        "knee_to_bol_soh",
        [PALETTE["lightgbm"], PALETTE["vanilla_softs"], PALETTE["SNL"], PALETTE["hinv"], PALETTE["ours"]],
    )

    # ==========================================================================
    # Panel a: Pointwise Electrochemical Saliency & Curvature Hotspot Overlay
    # ==========================================================================
    ax_a = fig.add_subplot(gs_top[0, 0])
    panel_tag(ax_a, "a", x=-0.15, y=1.05)

    q_g = sal_data["q_grid"]
    d1_k = sal_data["d1_knee"]
    d1_b = sal_data["d1_bol"]
    u_mv = sal_data["u_tilde_mv"]
    sal = sal_data["sal_total"]
    # Robust interior percentile scaling so endpoint span knot does not compress interior Stage II->I contrast
    s_lo_p, s_hi_p = np.percentile(sal[2:-2], [5.0, 96.0])
    sal_norm = np.clip((sal - s_lo_p) / max(s_hi_p - s_lo_p, 1e-12), 0.0, 1.0)

    # BOL reference D^(1)(q) dashed curve
    ax_a.plot(
        q_g, d1_b, ls="--", lw=1.05, color=PALETTE["SNL"], alpha=0.72,
        label=f"BOL Ref $D^{{(1)}}$ ({sal_data['soh_bol']:.1f}%)",
    )

    # Continuous color-mapped LineCollection along Knee D^(1)(q)
    pts_d1 = np.array([q_g, d1_k]).T.reshape(-1, 1, 2)
    segs_d1 = np.concatenate([pts_d1[:-1], pts_d1[1:]], axis=1)
    sal_seg = 0.5 * (sal_norm[:-1] + sal_norm[1:])
    lc_d1 = LineCollection(segs_d1, cmap=saliency_cmap, norm=mpl.colors.Normalize(0.0, 1.0), linewidths=2.5, zorder=5)
    lc_d1.set_array(sal_seg)
    ax_a.add_collection(lc_d1)
    ax_a.plot([], [], color=PALETTE["warn"], lw=2.3, label=f"Low-SOH $D^{{(1)}}$ ({sal_data['soh_knee']:.1f}%)")

    # Twin right axis for demeaned pseudo-potential U_tilde(q) in lower band
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_color(PALETTE["muted"])
    ax_a2.plot(q_g, u_mv, ls="-.", lw=1.0, color=PALETTE["muted"], alpha=0.80, label="$\\tilde{U}(q)$ (mV)")

    # Saliency hotspot callouts placed in unobstructed open whitespace with clean bbox
    interior_score = sal_norm[4:56] * (np.abs(d1_k[4:56]) + 0.25)
    idx_cusp = 4 + int(np.argmax(interior_score))
    idx_jump = int(np.argmax(sal_data["di_dq"]))
    ax_a.scatter([q_g[idx_cusp]], [d1_k[idx_cusp]], s=30, facecolor="none", edgecolor=PALETTE["warn"], linewidths=1.35, zorder=6)
    ax_a.annotate(
        "Peak-Slope\nHotspot",
        xy=(q_g[idx_cusp], d1_k[idx_cusp]),
        xytext=(0.155, -0.95),
        fontsize=5.5, fontweight="bold", color=PALETTE["warn"],
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": PALETTE["warn"], "lw": 0.55, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": PALETTE["warn"], "lw": 0.75},
        zorder=7,
    )
    if abs(idx_jump - idx_cusp) >= 4:
        ax_a.axvline(q_g[idx_jump], ls=":", lw=0.85, color=PALETTE["lightgbm"], alpha=0.85)
        ax_a.text(
            q_g[idx_jump] + 0.008, float(np.min(d1_k)) - 0.36,
            "Step-IR Jump", fontsize=5.5, color=PALETTE["lightgbm"], fontweight="bold", va="bottom",
        )

    d1_min = float(min(np.min(d1_k), np.min(d1_b)))
    d1_max = float(max(np.max(d1_k), np.max(d1_b)))
    ax_a.set_xlim(0.0, float(DQ_WIN_AH))
    ax_a.set_ylim(d1_min - 0.55, d1_max + 1.15)
    u_span = max(float(np.max(u_mv) - np.min(u_mv)), 5.0)
    ax_a2.set_ylim(float(np.min(u_mv)) - 0.25 * u_span, float(np.max(u_mv)) + 1.85 * u_span)
    ax_a2.set_ylabel("$\\tilde{U}(q)$ (mV)", color=PALETTE["muted"], fontsize=6.1, labelpad=1.8)
    ax_a2.tick_params(axis="y", colors=PALETTE["muted"], labelsize=5.7, pad=1.2)

    # Compact horizontal inset colorbar for normalized gradient saliency s_k
    cax_a = ax_a.inset_axes([0.52, 0.89, 0.44, 0.048])
    cb_a = fig.colorbar(lc_d1, cax=cax_a, orientation="horizontal")
    cb_a.set_ticks([0.0, 0.5, 1.0])
    cb_a.set_ticklabels(["0", "0.5", "1.0"])
    cb_a.ax.tick_params(labelsize=5.5, length=1.8, pad=1.0)
    cb_a.set_label("Norm. Saliency $s_k$", fontsize=5.5, labelpad=1.0)

    ax_a.set_xlabel("Relative Partial Charge $\\Delta q$ (Ah)")
    ax_a.set_ylabel("SS-PC Slope $D^{(1)}(q)$ (V/Ah)")
    ax_a.set_title(f"Waveform Saliency ({sal_data['cell_knee']}, Cyc {sal_data['cyc_knee']})", fontsize=7.4)
    ax_a.legend(loc="upper left", fontsize=5.5, handlelength=1.25, labelspacing=0.20)
    ax_a.grid(axis="y", ls=":", alpha=0.35)

    # ==========================================================================
    # Panel b: 3D Coupled Electrochemical Sensitivity Surface (n=500 OOF SHAP)
    # ==========================================================================
    ax_b = fig.add_subplot(gs_top[0, 1], projection="3d")
    style_3d_axis(ax_b, elev=22.0, azim=-54.0)
    ax_b.set_box_aspect((1.08, 1.05, 0.88))
    ax_b.zaxis._axinfo["juggled"] = (1, 2, 0)
    panel_tag_3d(ax_b, "b", x=-0.05, y=1.03)

    # Phase + Step-Impedance coupled attribution (% SOH): U_tilde + D1 + D2 + R_step + lambda_step
    phi_coupled = np.sum(sv[:, :5], axis=1)
    x_lo, x_hi = [float(v) for v in np.quantile(sp_en, [0.02, 0.98])]
    y_lo, y_hi = [float(v) for v in np.quantile(r_eff, [0.02, 0.98])]
    xg_b = np.linspace(x_lo, x_hi, 34)
    yg_b = np.linspace(y_lo, y_hi, 34)
    X_b, Y_b = np.meshgrid(xg_b, yg_b)

    bw_x = 0.18 * (x_hi - x_lo)
    bw_y = 0.18 * (y_hi - y_lo)
    Z_b = np.empty_like(X_b)
    for ri in range(X_b.shape[0]):
        dy2 = ((r_eff - Y_b[ri, 0]) / bw_y) ** 2
        wy = np.exp(-0.5 * np.minimum(dy2, 50.0))
        for ci in range(X_b.shape[1]):
            dx2 = ((sp_en - X_b[ri, ci]) / bw_x) ** 2
            wt = wy * np.exp(-0.5 * np.minimum(dx2, 50.0))
            Z_b[ri, ci] = float(np.sum(wt * phi_coupled) / (np.sum(wt) + 1e-12))

    z_b_min = float(min(np.min(Z_b), np.percentile(phi_coupled, 2.0)))
    z_b_max = float(max(np.max(Z_b), np.percentile(phi_coupled, 98.0)))
    z_b_floor = z_b_min - 0.24 * (z_b_max - z_b_min)

    norm_b = TwoSlopeNorm(vmin=min(-8.5, float(np.min(Z_b))), vcenter=0.0, vmax=max(5.5, float(np.max(Z_b))))
    cf_b = ax_b.contourf(
        X_b, Y_b, Z_b,
        zdir="z", offset=z_b_floor, levels=14, cmap=div_ours_lgbm_cmap, norm=norm_b, alpha=0.85,
    )
    ax_b.contour(
        X_b, Y_b, Z_b,
        zdir="z", offset=z_b_floor + 0.05, levels=[0.0], colors=[PALETTE["ink"]], linestyles="--", linewidths=0.95,
    )
    ax_b.plot_surface(
        X_b, Y_b, Z_b,
        cmap=div_ours_lgbm_cmap, norm=norm_b, alpha=0.78, linewidth=0.18, edgecolor="#FFFFFF66", antialiased=True,
    )

    m_vis_b = (sp_en >= x_lo) & (sp_en <= x_hi) & (r_eff >= y_lo) & (r_eff <= y_hi) & (phi_coupled >= z_b_floor + 1.0)
    ax_b.scatter(
        sp_en[m_vis_b], r_eff[m_vis_b], phi_coupled[m_vis_b],
        c=phi_coupled[m_vis_b], cmap=div_ours_lgbm_cmap, norm=norm_b,
        s=5.5, alpha=0.55, edgecolors=PALETTE["ink"], linewidths=0.15, depthshade=False, rasterized=True,
    )

    z_top_b = float(max(z_b_max, np.max(phi_coupled[m_vis_b]) if np.any(m_vis_b) else z_b_max)) + 1.8
    ax_b.set_xlim(x_lo, x_hi)
    ax_b.set_ylim(y_lo, y_hi)
    ax_b.set_zlim(z_b_floor, z_top_b)
    ax_b.set_xlabel("$\\|P_{\\mathrm{CH}}(D^{(1)})\\|_2$", fontsize=6.1, labelpad=2.0)
    ax_b.set_ylabel("$\\hat{R}_{\\mathrm{eff}}$ (m$\\Omega$)", fontsize=6.1, labelpad=2.0)
    ax_b.text2D(
        -0.125, 0.50, "Coupled $\\phi$ (% SOH)",
        transform=ax_b.transAxes, rotation=90, va="center", ha="center",
        fontsize=6.1, color=PALETTE["ink"], clip_on=False,
    )
    ax_b.set_title("3D Phase–Resistance SHAP Surface", fontsize=7.5, pad=5.0)

    cb_b = fig.colorbar(cf_b, ax=ax_b, shrink=0.56, aspect=15, pad=0.05)
    cb_b.set_label("$\\phi_{\\mathrm{phase+IR}}$ (%)", fontsize=5.7, labelpad=2.0)
    cb_b.ax.tick_params(labelsize=5.5, length=2.0)

    # ==========================================================================
    # Panel c: Global 13-Channel Exact OOF SHAP Beeswarm + Mean |phi_c| Bars
    # ==========================================================================
    gs_c = gs_top[0, 2].subgridspec(1, 2, width_ratios=[2.25, 0.95], wspace=0.08)
    ax_c_bee = fig.add_subplot(gs_c[0, 0])
    ax_c_bar = fig.add_subplot(gs_c[0, 1], sharey=ax_c_bee)
    panel_tag(ax_c_bee, "c", x=-0.24, y=1.05)

    mean_abs = np.mean(np.abs(sv), axis=0)
    order_c = np.argsort(mean_abs)
    rng_c = np.random.RandomState(2026)
    ax_c_bee.axvline(0.0, color=PALETTE["charcoal"], lw=0.8, ls="--")

    sc_bee = None
    for yi, ci in enumerate(order_c):
        vals_c = sv[:, ci]
        f_c = fv[:, ci]
        lo_p, hi_p = np.percentile(f_c, [5.0, 95.0])
        f_norm = np.clip((f_c - lo_p) / max(hi_p - lo_p, 1e-6), 0.0, 1.0)
        jit = rng_c.normal(0.0, 0.13, size=len(vals_c))
        sc_bee = ax_c_bee.scatter(
            vals_c, np.full_like(vals_c, yi) + jit,
            c=f_norm, cmap=feat_val_cmap, s=5.8, alpha=0.72, edgecolors="none",
            vmin=0.0, vmax=1.0, rasterized=True,
        )

    bar_cols_c = [PALETTE["ours"] if ci < 9 else PALETTE["lightgbm"] for ci in order_c]
    y_pos_c = np.arange(len(order_c))
    vals_bar_c = mean_abs[order_c]
    ax_c_bar.barh(y_pos_c, vals_bar_c, height=0.66, color=bar_cols_c, alpha=0.88)
    for yi, mv in enumerate(vals_bar_c):
        ax_c_bar.text(mv + 0.05, yi, f"{mv:.2f}", va="center", ha="left", fontsize=5.5, color=PALETTE["ink"])

    ax_c_bee.set_yticks(y_pos_c)
    ax_c_bee.set_yticklabels([format_channel_latex(ch_names[i]) for i in order_c], fontsize=6.0)
    ax_c_bee.set_xlabel("$\\phi_c$ (% SOH)", fontsize=6.6)
    ax_c_bar.set_xlabel("$\\mathbb{E}[|\\phi_c|]$ (%)", fontsize=6.4)
    ax_c_bar.set_xlim(0.0, float(np.max(vals_bar_c)) * 1.54)
    ax_c_bar.tick_params(axis="y", left=False, labelleft=False)
    ax_c_bee.grid(axis="x", ls=":", alpha=0.35)
    ax_c_bar.grid(axis="x", ls=":", alpha=0.35)
    ax_c_bee.set_title(f"13-Ch. OOF SHAP ($n={sv.shape[0]}$)", fontsize=7.5, loc="left")
    ax_c_bar.legend(
        handles=[
            Patch(facecolor=PALETTE["ours"], label="$\\mathcal{H}_{\\mathrm{inv}}$"),
            Patch(facecolor=PALETTE["lightgbm"], label="$\\mathcal{H}_{\\mathrm{Gibbs}}$"),
        ],
        loc="lower right", fontsize=5.5, handlelength=0.9, handletextpad=0.3, labelspacing=0.2,
    )

    cax_c = ax_c_bee.inset_axes([0.03, 0.055, 0.30, 0.035])
    cb_c = fig.colorbar(sc_bee, cax=cax_c, orientation="horizontal")
    cb_c.set_ticks([0.0, 1.0])
    cb_c.set_ticklabels(["Low", "High"])
    cb_c.ax.tick_params(labelsize=5.5, length=1.5, pad=1.2)
    cax_c.set_title("Feat. Level", fontsize=5.5, pad=1.8, color=PALETTE["charcoal"])

    # ==========================================================================
    # Panel d: Spinodal Basis Energy Attenuation Driving the Aging Knee
    # ==========================================================================
    ax_d = fig.add_subplot(gs_bot[0, 0])
    panel_tag(ax_d, "d", x=-0.15, y=1.05)

    phi_phase = sv[:, 0] + sv[:, 1] + sv[:, 2]
    sc_d = ax_d.scatter(
        sp_en, phi_phase,
        c=yt, cmap=soh_seq_cmap, s=13, alpha=0.80,
        edgecolors=PALETTE["ink"], linewidths=0.18, rasterized=True,
    )
    cb_d = fig.colorbar(sc_d, ax=ax_d, pad=0.02, fraction=0.046)
    cb_d.set_label("True SOH (%)", fontsize=6.1)
    cb_d.ax.tick_params(labelsize=5.6)

    q_bins = np.quantile(sp_en, np.linspace(0.02, 0.98, 9))
    bx_med, by_med, by_q25, by_q75 = [], [], [], []
    for bi in range(len(q_bins) - 1):
        mb = (sp_en >= q_bins[bi]) & (sp_en <= q_bins[bi + 1])
        if int(np.sum(mb)) >= 8:
            bx_med.append(float(np.median(sp_en[mb])))
            q25_i, med_i, q75_i = np.percentile(phi_phase[mb], [25.0, 50.0, 75.0])
            by_q25.append(float(q25_i))
            by_med.append(float(med_i))
            by_q75.append(float(q75_i))

    ax_d.fill_between(bx_med, by_q25, by_q75, color=PALETTE["ours"], alpha=0.18, label="Interquartile Ribbon")
    ax_d.plot(bx_med, by_med, "-", color=PALETTE["ink"], lw=1.75, label="Quantile Median")
    ax_d.axhline(0.0, color=PALETTE["muted"], lw=0.8, ls=":")

    rho_sp, _ = spearmanr(sp_en, phi_phase)
    draw_callout_pill(
        ax_d, 0.96, 0.95,
        f"Spearman $\\rho = {float(rho_sp):+.3f}$\n(modest correlation)",
        fg=PALETTE["ours"], bg=PALETTE["ours_pale"], ec=PALETTE["hinv"],
        fontsize=5.5, ha="right", va="top",
    )

    ax_d.set_ylim(float(np.min(phi_phase)) - 1.2, float(np.max(phi_phase)) + 2.2)
    ax_d.set_xlabel("Sobolev Basis Energy $\\|P_{\\mathrm{CH}}(D^{(1)})\\|_2$ (V/Ah)")
    ax_d.set_ylabel("Phase SHAP $\\phi_{\\tilde{U}+D^{(1)}+D^{(2)}}$ (pp SOH)")
    ax_d.set_title("Phase SHAP vs. Sobolev Basis Energy", fontsize=7.4)
    ax_d.legend(loc="lower right", fontsize=5.5, handlelength=1.3)
    ax_d.grid(axis="y", ls=":", alpha=0.35)

    # ==========================================================================
    # Panel e: Paired Local Additive SHAP Waterfall Contrast (BOL vs Deep Knee)
    # ==========================================================================
    gs_e = gs_bot[0, 1].subgridspec(2, 1, hspace=0.44)
    ax_e_bol = fig.add_subplot(gs_e[0, 0])
    ax_e_knee = fig.add_subplot(gs_e[1, 0])
    panel_tag(ax_e_bol, "e", x=-0.16, y=1.12)

    cell_raw_k, cyc_raw_k = k_meta.replace(".pkl", "").split("|")
    knee_tag = f"{format_clean_cell_id(cell_raw_k)}, {cyc_raw_k.replace('cyc=', 'Cyc ')}"

    waterfall_cases = [
        (ax_e_bol, h_idx, f"Healthy BOL (True {yt[h_idx]:.1f}% $\\to \\hat{{y}}={pv[h_idx]:.1f}\\%$)", True),
        (ax_e_knee, k_idx, f"Low-SOH ({knee_tag}: True {yt[k_idx]:.1f}% $\\to \\hat{{y}}={pv[k_idx]:.1f}\\%$)", False),
    ]
    for ax_w, w_idx, w_title, is_bol in waterfall_cases:
        sv_w = sv[w_idx]
        b0 = float(bv[w_idx])
        p_end = float(pv[w_idx])
        idx_top5 = np.argsort(-np.abs(sv_w))[:5]
        mask_rest = np.ones(len(sv_w), dtype=bool)
        mask_rest[idx_top5] = False
        steps_lbl = [format_channel_latex(ch_names[i]) for i in idx_top5] + [f"Other {int(np.sum(mask_rest))}"]
        steps_val = [float(sv_w[i]) for i in idx_top5] + [float(np.sum(sv_w[mask_rest]))]

        yw = np.arange(len(steps_val))[::-1]
        running = b0
        ax_w.axvline(b0, color=PALETTE["muted"], lw=0.8, ls=":")
        ax_w.axvline(p_end, color=PALETTE["ours"] if is_bol else PALETTE["warn"], lw=0.95, ls="--")

        x_min_track, x_max_track = min(b0, p_end), max(b0, p_end)
        for yi, dv in zip(yw, steps_val):
            lx = min(running, running + dv)
            rx = max(running, running + dv)
            x_min_track = min(x_min_track, lx)
            x_max_track = max(x_max_track, rx)
            c_bar = PALETTE["hinv"] if dv >= 0.0 else PALETTE["lightgbm"]
            ax_w.barh(yi, abs(dv), left=lx, height=0.62, color=c_bar, alpha=0.90, zorder=4)
            lbl_bbox = {"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.88}
            if dv >= 0.0:
                ax_w.text(rx + 0.18, yi, f"{dv:+.2f}%", va="center", ha="left", fontsize=5.5, fontweight="bold", color=c_bar, bbox=lbl_bbox, zorder=6)
            else:
                ax_w.text(lx - 0.18, yi, f"{dv:+.2f}%", va="center", ha="right", fontsize=5.5, fontweight="bold", color=c_bar, bbox=lbl_bbox, zorder=6)
            running += dv

        span_w = max(x_max_track - x_min_track, 4.0)
        ax_w.set_xlim(x_min_track - 0.54 * span_w, x_max_track + 0.42 * span_w)
        ax_w.set_yticks(yw)
        ax_w.set_yticklabels(steps_lbl, fontsize=5.8)
        ax_w.set_title(w_title, fontsize=6.6, pad=2.5)
        ax_w.grid(axis="x", ls=":", alpha=0.35)
        ax_w.tick_params(axis="x", labelsize=5.8)

    ax_e_knee.set_xlabel(f"Additive SOH (%): Baseline $E[f]={bv[k_idx]:.1f}\\%$", fontsize=6.5)

    # ==========================================================================
    # Panel f: Empirical 5x6 Phase-Jacobian x BMS Regime Winning Phase Diagram
    # ==========================================================================
    ax_f = fig.add_subplot(gs_bot[0, 2])
    panel_tag(ax_f, "f", x=-0.15, y=1.05)

    row_perm = _order_regime_rows_dynamically(reg_lbls_raw)
    delta_mat = delta_mat_raw[row_perm, :]
    reg_lbls = [reg_lbls_raw[i] for i in row_perm]

    disp_lim = 1.8
    disp_mat = np.clip(delta_mat, -disp_lim, disp_lim)
    im_f = ax_f.imshow(disp_mat, cmap=div_ours_lgbm_cmap, aspect="auto", vmin=-disp_lim, vmax=disp_lim)

    # Dashed boundary separating drift regimes from zero-retrain frame decimation
    decim_rows = [ri for ri, s in enumerate(reg_lbls) if "coarse" in s.lower()]
    if decim_rows and decim_rows[0] > 0:
        ax_f.axhline(decim_rows[0] - 0.5, color="white", lw=1.5, ls="--")

    cb_f = fig.colorbar(im_f, ax=ax_f, pad=0.02, fraction=0.045)
    cb_f.set_label("$\\Delta\\mathrm{RMSE} = \\mathrm{LGBM} - \\mathrm{Ours}$ (pp)\n[$>0$ Ours Lower | $<0$ LGBM Lower]", fontsize=5.5)
    cb_f.ax.tick_params(labelsize=5.5)

    short_regs = [
        r.replace("Clean Native (0 mV, 5s)", "Clean\n(0 mV, 5s)")
        .replace("Mild BMS Drift (±5 mV)", "Mild Offset\n($\\pm 5$ mV)")
        .replace("Moderate Drift (±10 mV)", "Mod. Offset\n($\\pm 10$ mV)")
        .replace("Severe Drift (±20 mV)", "Severe Offset\n($\\pm 20$ mV)")
        .replace("Coarse Telemetry (30–60s)", "0-Retrain\n(30–60s)")
        for r in reg_lbls
    ]
    ax_f.set_xticks(np.arange(len(j_lbls)))
    ax_f.set_xticklabels(j_lbls, fontsize=5.6)
    ax_f.set_yticks(np.arange(len(short_regs)))
    ax_f.set_yticklabels(short_regs, fontsize=5.6)
    ax_f.set_xlabel("Voltage-Slope Proxy $\\|\\mathcal{J}_q\\|$ Quantile (MATR+HUST)", fontsize=6.2)
    ax_f.set_title(f"Operating-Regime Map (SNL 120s: $+{snl_lgbm - snl_ours:.2f}$ pp)", fontsize=7.0)

    for ri in range(delta_mat.shape[0]):
        for ci in range(delta_mat.shape[1]):
            dv = float(delta_mat[ri, ci])
            txt_c = "white" if abs(disp_mat[ri, ci]) > 1.18 else PALETTE["ink"]
            ax_f.text(
                ci, ri, f"{dv:+.2f}",
                ha="center", va="center", fontsize=5.5,
                fontweight="bold" if dv > 0.08 else "normal", color=txt_c,
            )

    return save_pub_figure(fig, "fig8_electrochemical_attribution_and_regime_map", manifest)


if __name__ == "__main__":
    make_fig8_electrochemical_attribution_and_regime_map()
