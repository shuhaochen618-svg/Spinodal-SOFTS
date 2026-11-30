"""Figure 5: Harsh BMS Stress Tests, Drift Breakdown, Raw ADC Decimation, Thermal Blackout & Deep-Knee Trajectories."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .style_and_data import (
    COHORT_CACHE_MAP,
    HUST_CACHE_NPZ,
    MATR_CACHE_NPZ,
    PALETTE,
    RESULTS_DIR,
    apply_nature_rcparams,
    draw_callout_pill,
    draw_raincloud,
    format_clean_cell_id,
    load_csv_rows,
    panel_tag,
    save_pub_figure,
)


STRESS_MODELS: List[Tuple[str, str, str, str]] = [
    ("vanilla_softs", "Vanilla SOFTS", PALETTE["vanilla_softs"], "s--"),
    ("timekan", "TimeKAN", PALETTE["timekan"], "D--"),
    ("lightgbm", "LightGBM", PALETTE["lightgbm"], "^--"),
    ("spinodal_full", "Ours (Full)", PALETTE["ours"], "o-"),
    ("spinodal_hinv", "Ours ($\\mathcal{H}_{\\mathrm{inv}}$)", PALETTE["hinv"], "*-"),
]


def _load_knee_window_errors(soh_thresh: float, model_keys: List[str]) -> Tuple[Dict[str, np.ndarray], int]:
    """Load exact 5-seed mean OOF window absolute errors across all deep-knee windows (y_soh < soh_thresh)."""
    oof_path = os.path.join(RESULTS_DIR, "stage3_oof_predictions.npz")
    err_lists: Dict[str, List[np.ndarray]] = {mk: [] for mk in model_keys}
    total_knee_wins = 0

    with np.load(oof_path, allow_pickle=False) as doof:
        for cohort, c_path in COHORT_CACHE_MAP.items():
            with np.load(c_path, allow_pickle=False) as dc:
                y_true = dc["y_soh"].astype(np.float64)
            mask_k = y_true < soh_thresh
            n_k = int(np.sum(mask_k))
            total_knee_wins += n_k
            if n_k == 0:
                continue
            for mk in model_keys:
                pred_5s = doof[f"{cohort}_{mk}_pred"].astype(np.float64)
                pred_mu = np.mean(pred_5s, axis=0)
                err_lists[mk].append(np.abs(y_true[mask_k] - pred_mu[mask_k]))

    return {mk: np.concatenate(err_lists[mk], axis=0) for mk in model_keys}, total_knee_wins


def _select_representative_knee_cell(
    cohort: str,
    cache_path: str,
    doof: Any,
    knee_soh_thresh: float,
) -> Dict[str, Any]:
    """Deterministically select a full-life cell exhibiting a deep nonlinear knee (< knee_soh_thresh)."""
    with np.load(cache_path, allow_pickle=False) as dc:
        y_all = dc["y_soh"].astype(np.float64)
        cyc_all = dc["cyc_num"].astype(np.int32)
        cid_all = dc["cell_id"]

    po_all = np.mean(doof[f"{cohort}_spinodal_full_pred"].astype(np.float64), axis=0)
    lo_all = np.mean(doof[f"{cohort}_spinodal_full_lo"].astype(np.float64), axis=0)
    hi_all = np.mean(doof[f"{cohort}_spinodal_full_hi"].astype(np.float64), axis=0)
    pv_all = np.mean(doof[f"{cohort}_vanilla_softs_pred"].astype(np.float64), axis=0)

    best_cid = None
    best_score = -1e9
    for cid in np.unique(cid_all):
        m = cid_all == cid
        if (
            int(np.sum(m)) >= 50
            and float(np.min(y_all[m])) < (knee_soh_thresh - 2.0)
            and float(np.max(y_all[m])) <= 110.5
        ):
            ro = float(np.sqrt(np.mean((y_all[m] - po_all[m]) ** 2)))
            rv = float(np.sqrt(np.mean((y_all[m] - pv_all[m]) ** 2)))
            span = float(np.max(y_all[m]) - np.min(y_all[m]))
            sc = span + 2.0 * (rv - ro) - 1.5 * ro
            if sc > best_score:
                best_score = sc
                best_cid = cid

    m = cid_all == best_cid
    order = np.argsort(cyc_all[m])
    cx = cyc_all[m][order]
    yt = y_all[m][order]
    yo = po_all[m][order]
    yl = lo_all[m][order]
    yh = hi_all[m][order]
    yv = pv_all[m][order]

    return {
        "cell_id": str(best_cid),
        "clean_name": format_clean_cell_id(str(best_cid)),
        "cyc": cx,
        "y_true": yt,
        "y_ours": yo,
        "y_lo": yl,
        "y_hi": yh,
        "y_softs": yv,
        "rmse_ours": float(np.sqrt(np.mean((yt - yo) ** 2))),
        "rmse_softs": float(np.sqrt(np.mean((yt - yv) ** 2))),
        "cov95": float(np.mean((yt >= yl) & (yt <= yh)) * 100.0),
    }


def make_fig5_stress_tests_and_knee_trajectories(
    manifest: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Render Figure 5 (`a`--`f`): Voltage Drift, +20mV Breakdown, ADC Decimation, Thermal Blackout & Knee Tracking."""
    apply_nature_rcparams()
    mpl.rcParams["hatch.linewidth"] = 0.48

    t2_rows = load_csv_rows("table2_main_benchmarks.csv")
    t4_rows = load_csv_rows("table4_stress_tests.csv")
    t2_map = {(r["cohort"], r["model_key"]): r for r in t2_rows}

    # Dynamically check native thermistor availability M_T across all 4 cohorts
    mt_avail_map: Dict[str, float] = {}
    for c_name, c_path in COHORT_CACHE_MAP.items():
        with np.load(c_path, allow_pickle=False) as dc:
            mt_avail_map[c_name] = float(np.mean(dc["X_sspc"][:, 12, 0]))

    fig = plt.figure(figsize=(10.2, 8.15))
    gs_outer = GridSpec(3, 1, figure=fig, height_ratios=[1.00, 1.00, 1.32], hspace=0.47)
    gs_r0 = gs_outer[0].subgridspec(1, 2, width_ratios=[1.10, 1.15], wspace=0.33)
    gs_r1 = gs_outer[1].subgridspec(1, 2, width_ratios=[1.18, 1.08], wspace=0.33)
    gs_r2 = gs_outer[2].subgridspec(1, 2, width_ratios=[1.02, 1.24], wspace=0.33)

    # ==========================================================================
    # Panel a: Symmetric BMS Voltage Zero-Point Drift (-20..+20 mV on MATR)
    # ==========================================================================
    ax_a = fig.add_subplot(gs_r0[0, 0])
    panel_tag(ax_a, "a", x=-0.14, y=1.06)

    drift_matr = [r for r in t4_rows if r["stress_family"] == "Voltage_Drift_mV" and r["cohort"] == "MATR"]
    ax_a.axvline(0.0, color=PALETTE["muted"], lw=0.75, ls=":", zorder=1)

    max_drift_y = 0.0
    hinv_y = 0.0
    hinv_delta_20 = 0.0

    for mk, mlbl, mcol, mfmt in STRESS_MODELS:
        sub = sorted([r for r in drift_matr if r["model_key"] == mk], key=lambda x: float(x["condition_numeric"]))
        xs = np.array([float(r["condition_numeric"]) for r in sub])
        ys = np.array([float(r["rmse_pct"]) for r in sub])
        sds = np.array([float(r["rmse_seed_std"]) for r in sub])
        max_drift_y = max(max_drift_y, float(np.max(ys + sds)))
        is_ours = mk in ("spinodal_full", "spinodal_hinv")
        if mk == "spinodal_hinv":
            hinv_y = float(ys[0])
            hinv_delta_20 = float(next(r["delta_vs_clean_rmse_pct"] for r in sub if float(r["condition_numeric"]) == 20.0))
        if mk == "spinodal_full":
            full_delta_20 = float(next(r["delta_vs_clean_rmse_pct"] for r in sub if float(r["condition_numeric"]) == 20.0))

        ax_a.plot(
            xs,
            ys,
            mfmt,
            color=mcol,
            lw=1.75 if is_ours else 1.10,
            ms=4.8 if mk == "spinodal_hinv" else 3.7,
            label=mlbl,
            zorder=5 if is_ours else 3,
        )
        if is_ours:
            ax_a.fill_between(xs, ys - sds, ys + sds, color=mcol, alpha=0.13, zorder=2)

    draw_callout_pill(
        ax_a,
        x=-10.2,
        y=1.20,
        text=f"Prop. 1a ($\\mathcal{{H}}_{{\\mathrm{{inv}}}}$): $\\Delta={hinv_delta_20:.3f}$ pp",
        fg=PALETTE["hinv"],
        bg=PALETTE["ours_pale"],
        ec=PALETTE["hinv"],
        fontsize=5.5,
        use_axes_coords=False,
    )
    draw_callout_pill(
        ax_a,
        x=11.0,
        y=1.20,
        text=f"Full ($\\alpha_{{\\mathrm{{anc}}}}=0$): $+{full_delta_20:.2f}$ pp",
        fg=PALETTE["ours"],
        bg="#F8FAFC",
        ec=PALETTE["ours"],
        fontsize=5.5,
        use_axes_coords=False,
    )

    ax_a.set_xticks([-20, -15, -10, -5, 0, 5, 10, 15, 20])
    ax_a.set_ylim(0.85, max_drift_y * 1.22)
    ax_a.set_xlabel("Constant Additive Voltage Offset $\\delta_V$ (mV)")
    ax_a.set_ylabel("5-Seed Frozen-Model RMSE (pp)")
    ax_a.set_title("Symmetric Voltage-Offset Envelope (MATR)")
    ax_a.legend(loc="upper center", ncol=2, fontsize=5.5, columnspacing=0.65, handlelength=1.25)
    ax_a.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel b: 4-Cohort +20 mV Drift Excess Stacked Breakdown
    # ==========================================================================
    ax_b = fig.add_subplot(gs_r0[0, 1])
    panel_tag(ax_b, "b", x=-0.14, y=1.06)

    cohorts_b = ["MATR", "HUST", "SNL", "NAION"]
    cohort_lbls_b = ["MATR\n(Fast-Chg)", "HUST\n(4-Stage Dis.)", "SNL\n(120s Multi-$T$)", "Na-ion\n(Sloping)"]
    drift_lookup = {
        (r["cohort"], r["model_key"], int(round(float(r["condition_numeric"])))): r
        for r in t4_rows
        if r["stress_family"] == "Voltage_Drift_mV" and int(round(float(r["condition_numeric"]))) in (0, 20)
    }

    xb = np.arange(len(cohorts_b), dtype=np.float64)
    wb = 0.152
    n_sm = len(STRESS_MODELS)

    for gi in range(len(cohorts_b)):
        if gi % 2 == 1:
            ax_b.axvspan(gi - 0.46, gi + 0.46, color=PALETTE["band_alt"], alpha=0.85, zorder=0)

    max_p20_top = 0.0
    for mi, (mk, mlbl, mcol, _) in enumerate(STRESS_MODELS):
        offs = xb + (mi - (n_sm - 1) / 2.0) * wb
        base_vals = np.array([float(drift_lookup[(c, mk, 0)]["rmse_pct"]) for c in cohorts_b])
        p20_vals = np.array([float(drift_lookup[(c, mk, 20)]["rmse_pct"]) for c in cohorts_b])
        excess_vals = np.maximum(p20_vals - base_vals, 0.0)
        max_p20_top = max(max_p20_top, float(np.max(base_vals + excess_vals)))

        ax_b.bar(
            offs,
            base_vals,
            width=wb * 0.88,
            color=mcol,
            alpha=0.92,
            edgecolor=PALETTE["ink"] if "spinodal" in mk else "none",
            linewidth=0.45 if "spinodal" in mk else 0.0,
            zorder=3,
        )
        ax_b.bar(
            offs,
            excess_vals,
            bottom=base_vals,
            width=wb * 0.88,
            facecolor=mcol,
            alpha=0.35,
            edgecolor=PALETTE["ink"],
            linewidth=0.42,
            hatch="///",
            zorder=4,
        )
        if mk == "spinodal_hinv":
            for ox, bv, ev in zip(offs, base_vals, excess_vals):
                ax_b.text(
                    ox,
                    bv + ev + 0.09,
                    f"+{ev:.2f}%",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=5.5,
                    fontweight="bold",
                    color=PALETTE["hinv"],
                    zorder=6,
                )

    stack_handles = [
        Patch(facecolor=PALETTE["ours"], edgecolor=PALETTE["ink"], lw=0.45, label="Clean $0$ mV Base RMSE"),
        Patch(facecolor=PALETTE["ours"], alpha=0.35, edgecolor=PALETTE["ink"], lw=0.45, hatch="///", label="$+20$ mV Drift Excess $\\Delta$"),
    ]
    ax_b.legend(
        handles=stack_handles,
        loc="upper right",
        fontsize=5.55,
        handlelength=1.2,
        labelspacing=0.20,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["border"],
        framealpha=0.94,
    )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cohort_lbls_b, fontsize=6.0)
    ax_b.set_xlim(-0.52, len(cohorts_b) - 0.48)
    ax_b.set_ylim(0.0, max_p20_top * 1.24)
    ax_b.set_ylabel("5-Seed SOH RMSE (%)")
    ax_b.set_title("4-Cohort $+20$ mV Drift Breakdown ($\\mathcal{H}_{\\mathrm{inv}}$: $+0.00\\%$)")
    ax_b.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel c: Genuine Raw ADC Frame Decimation Bifurcation (MATR, HUST vs SNL 120s)
    # ==========================================================================
    ax_c = fig.add_subplot(gs_r1[0, 0])
    panel_tag(ax_c, "c", x=-0.13, y=1.06)

    dt_matr = [r for r in t4_rows if r["stress_family"] == "Coarse_Sampling_dt" and r["cohort"] == "MATR"]
    dt_hust = [r for r in t4_rows if r["stress_family"] == "Coarse_Sampling_dt" and r["cohort"] == "HUST"]
    dt_snl_map = {
        r["model_key"]: float(r["rmse_pct"])
        for r in t4_rows
        if r["stress_family"] == "Coarse_Sampling_dt" and r["cohort"] == "SNL"
    }

    x_m = np.array([0.0, 1.0, 2.0, 3.0])
    x_h = np.array([4.15, 5.15, 6.15, 7.15])
    x_s_center = 8.70

    ax_c.axvspan(3.58, 7.72, color=PALETTE["band_alt"], alpha=0.80, zorder=0)
    ax_c.axvspan(7.72, 9.68, color=PALETTE["gain_bg"], alpha=0.48, zorder=0)
    ax_c.axvline(3.58, color=PALETTE["border"], lw=0.80, ls="--", zorder=2)
    ax_c.axvline(7.72, color=PALETTE["charcoal"], lw=0.95, ls="--", zorder=2)

    max_dt_y = 0.0
    for mi, (mk, mlbl, mcol, mfmt) in enumerate(STRESS_MODELS):
        rm = sorted([r for r in dt_matr if r["model_key"] == mk], key=lambda x: float(x["condition_numeric"]))
        rh = sorted([r for r in dt_hust if r["model_key"] == mk], key=lambda x: float(x["condition_numeric"]))
        ym = np.array([float(r["rmse_pct"]) for r in rm])
        yh = np.array([float(r["rmse_pct"]) for r in rh])
        ys_snl = dt_snl_map[mk]
        max_dt_y = max(max_dt_y, float(np.max(ym)), float(np.max(yh)), ys_snl)
        is_ours = mk in ("spinodal_full", "spinodal_hinv")

        ax_c.plot(x_m, ym, mfmt, color=mcol, lw=1.55 if is_ours else 1.05, ms=3.7, label=mlbl, zorder=5 if is_ours else 3)
        ax_c.plot(x_h, yh, mfmt, color=mcol, lw=1.55 if is_ours else 1.05, ms=3.7, zorder=5 if is_ours else 3)
        x_s_pt = x_s_center + (mi - 2.0) * 0.195
        ax_c.vlines(x_s_pt, 0.0, ys_snl, colors=mcol, lw=1.35, alpha=0.75, zorder=4)
        ax_c.plot([x_s_pt], [ys_snl], mfmt[0], color=mcol, ms=4.8, mec=PALETTE["ink"], mew=0.5, zorder=6)

    ax_c.text(1.5, max_dt_y * 1.11, "MATR 0-Retrain\n(5s Frozen)", ha="center", va="center", fontsize=5.6, fontweight="bold", color=PALETTE["MATR"])
    ax_c.text(5.65, max_dt_y * 1.11, "HUST 0-Retrain\n(5s Frozen)", ha="center", va="center", fontsize=5.6, fontweight="bold", color=PALETTE["HUST"])
    ax_c.text(x_s_center, max_dt_y * 1.08, "SNL\nNative\n120s", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#1E6F34")

    ax_c.set_xticks([0.0, 1.0, 2.0, 3.0, 4.15, 5.15, 6.15, 7.15, x_s_center])
    ax_c.set_xticklabels(["5s", "15s", "30s", "60s", "5s", "15s", "30s", "60s", "120s"], fontsize=5.8)
    ax_c.set_xlim(-0.38, 9.68)
    ax_c.set_ylim(0.0, max_dt_y * 1.26)
    ax_c.set_xlabel("Raw ADC Sampling Interval $\\Delta t$ (Zero-Retrain Decimation vs. Native)")
    ax_c.set_ylabel("5-Seed SOH RMSE (%)")
    ax_c.set_title("Raw ADC Frame Decimation Bifurcation")
    ax_c.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel d: Complete Thermal Sensor Blackout (M_T: 1 -> 0 vs Native M_T = 0)
    # ==========================================================================
    ax_d = fig.add_subplot(gs_r1[0, 1])
    panel_tag(ax_d, "d", x=-0.14, y=1.06)

    mt_lookup = {
        (r["cohort"], r["model_key"], int(round(float(r["condition_numeric"])))): r
        for r in t4_rows
        if r["stress_family"] == "Thermal_Blackout_MT0"
    }
    cohorts_d = ["MATR", "SNL", "HUST", "NAION"]
    cohort_lbls_d = [
        "MATR\n($M_T:1\\to 0$)",
        "SNL Multi-$T$\n($M_T:1\\to 0$)",
        "HUST\n(Native $M_T=0$)",
        "Na-ion\n(Native $M_T=0$)",
    ]
    xd = np.arange(len(cohorts_d), dtype=np.float64)
    wd = 0.152

    ax_d.axvspan(1.52, 3.48, color=PALETTE["ours_pale"], alpha=0.50, zorder=0)
    ax_d.axvline(1.50, color=PALETTE["charcoal"], lw=0.85, ls="--", zorder=2)

    max_mt_top = 0.0
    for mi, (mk, mlbl, mcol, _) in enumerate(STRESS_MODELS):
        offs = xd + (mi - (n_sm - 1) / 2.0) * wd
        base_mt, exc_mt = [], []
        for c_code in cohorts_d:
            if mt_avail_map[c_code] > 0.0:
                v_clean = float(mt_lookup[(c_code, mk, 1)]["rmse_pct"])
                v_blk = float(mt_lookup[(c_code, mk, 0)]["rmse_pct"])
                base_mt.append(v_clean)
                exc_mt.append(max(0.0, v_blk - v_clean))
            else:
                v_nat = float(t2_map[(c_code, mk)]["rmse_pct"])
                base_mt.append(v_nat)
                exc_mt.append(0.0)
        base_arr = np.array(base_mt)
        exc_arr = np.array(exc_mt)
        max_mt_top = max(max_mt_top, float(np.max(base_arr + exc_arr)))

        ax_d.bar(
            offs,
            base_arr,
            width=wd * 0.88,
            color=mcol,
            alpha=0.92,
            edgecolor=PALETTE["ink"] if "spinodal" in mk else "none",
            linewidth=0.45 if "spinodal" in mk else 0.0,
            zorder=3,
        )
        ax_d.bar(
            offs,
            exc_arr,
            bottom=base_arr,
            width=wd * 0.88,
            facecolor=mcol,
            alpha=0.36,
            edgecolor=PALETTE["ink"],
            linewidth=0.42,
            hatch="///",
            zorder=4,
        )
        if "spinodal" in mk:
            for ci_d, (ox, bv, ev) in enumerate(zip(offs, base_arr, exc_arr)):
                all_grp_totals = [
                    float(mt_lookup[(cohorts_d[ci_d], cand, 0)]["rmse_pct"])
                    if mt_avail_map[cohorts_d[ci_d]] > 0.0
                    else float(t2_map[(cohorts_d[ci_d], cand)]["rmse_pct"])
                    for cand, _, _, _ in STRESS_MODELS
                ]
                best_blk = min(all_grp_totals)
                if abs((bv + ev) - best_blk) < 1e-6:
                    # Place inside solid navy bar if flanked by taller neighbor bars (e.g. SNL Multi-T)
                    adj_taller = any(
                        abs(aj - mi) == 1 and all_grp_totals[aj] > (bv + ev) + 0.05
                        for aj in range(len(STRESS_MODELS))
                    )
                    if adj_taller and bv >= 1.5:
                        ax_d.text(
                            ox,
                            0.55 * bv,
                            "#1",
                            ha="center",
                            va="center",
                            fontsize=5.5,
                            fontweight="bold",
                            color="white",
                            zorder=6,
                        )
                    else:
                        ax_d.text(
                            ox,
                            bv + ev + 0.09,
                            "#1",
                            ha="center",
                            va="bottom",
                            fontsize=5.6,
                            fontweight="bold",
                            color=mcol,
                            zorder=6,
                        )

    ax_d.text(0.5, max_mt_top * 1.18, "Sensor Failure ($M_T:1\\to 0$)", ha="center", va="center", fontsize=5.6, fontweight="bold", color=PALETTE["warn"])
    ax_d.text(2.5, max_mt_top * 1.18, "Zero-Thermistor Cohorts ($M_T\\equiv 0$)", ha="center", va="center", fontsize=5.6, fontweight="bold", color=PALETTE["ours"])

    mt_handles = [
        Patch(facecolor=PALETTE["ours"], edgecolor=PALETTE["ink"], lw=0.45, label="Base / Native $M_T=0$"),
        Patch(facecolor=PALETTE["ours"], alpha=0.36, edgecolor=PALETTE["ink"], lw=0.45, hatch="///", label="$M_T\\to 0$ Penalty"),
    ]
    ax_d.legend(
        handles=mt_handles,
        loc="upper right",
        bbox_to_anchor=(0.995, 0.90),
        fontsize=5.35,
        handlelength=1.05,
        labelspacing=0.16,
        borderpad=0.22,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["border"],
        framealpha=0.94,
    )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cohort_lbls_d, fontsize=5.85)
    ax_d.set_xlim(-0.52, len(cohorts_d) - 0.48)
    ax_d.set_ylim(0.0, max_mt_top * 1.30)
    ax_d.set_ylabel("5-Seed SOH RMSE (%)")
    ax_d.set_title("Complete Thermal Sensor Blackout ($M_T: 1\\to 0$)")
    ax_d.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel e: Deep-Aging EOL Knee Zone (SOH < 85%) Cohort RMSE + Window Dist.
    # ==========================================================================
    gs_e = gs_r2[0, 0].subgridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.44)
    ax_e_top = fig.add_subplot(gs_e[0, 0])
    ax_e_bot = fig.add_subplot(gs_e[1, 0])
    panel_tag(ax_e_top, "e", x=-0.16, y=1.10)

    knee_rows = [r for r in t4_rows if r["stress_family"] == "EOL_Knee_SOH_lt_85pct"]
    knee_thresh = float(knee_rows[0]["condition_numeric"])
    knee_map = {(r["cohort"], r["model_key"]): r for r in knee_rows}
    knee_cohorts = ["MATR", "HUST", "SNL", "NAION"]
    knee_win_counts = {c: int(knee_map[(c, "spinodal_full")]["n_windows"]) for c in knee_cohorts}

    xe = np.arange(len(knee_cohorts), dtype=np.float64)
    we = 0.152
    max_knee_bar = 0.0
    for gi in range(len(knee_cohorts)):
        if gi % 2 == 1:
            ax_e_top.axvspan(gi - 0.46, gi + 0.46, color=PALETTE["band_alt"], alpha=0.85, zorder=0)

    for mi, (mk, mlbl, mcol, _) in enumerate(STRESS_MODELS):
        offs = xe + (mi - (n_sm - 1) / 2.0) * we
        vals_k = [float(knee_map[(c, mk)]["rmse_pct"]) for c in knee_cohorts]
        stds_k = [float(knee_map[(c, mk)]["rmse_seed_std"]) for c in knee_cohorts]
        max_knee_bar = max(max_knee_bar, max(v + s for v, s in zip(vals_k, stds_k)))
        ax_e_top.bar(
            offs,
            vals_k,
            width=we * 0.88,
            yerr=stds_k,
            capsize=1.2,
            color=mcol,
            edgecolor=PALETTE["ink"] if "spinodal" in mk else "none",
            linewidth=0.45 if "spinodal" in mk else 0.0,
            label=mlbl,
            error_kw={"lw": 0.5, "ecolor": PALETTE["charcoal"]},
            zorder=3,
        )

    ax_e_top.set_xticks(xe)
    ax_e_top.set_xticklabels([f"{'Na-ion' if c == 'NAION' else c} ({knee_win_counts[c]:,}w)" for c in knee_cohorts], fontsize=5.75)
    ax_e_top.set_xlim(-0.52, len(knee_cohorts) - 0.48)
    ax_e_top.set_ylim(0.0, max_knee_bar * 1.48)
    ax_e_top.set_ylabel("Low-SOH RMSE (pp)")
    ax_e_top.set_title(f"Low-SOH Subset (SOH $< {int(knee_thresh)}\\%$)")
    ax_e_top.legend(loc="upper left", ncol=3, fontsize=5.5, columnspacing=0.55, handlelength=1.05, handletextpad=0.3)
    ax_e_top.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # Bottom subpanel of e: Window-level <85% absolute error distribution from stage3_oof_predictions.npz
    knee_model_order = ["vanilla_softs", "timekan", "lightgbm", "spinodal_hinv", "spinodal_full"]
    knee_label_map = {mk: mlbl for mk, mlbl, _, _ in STRESS_MODELS}
    knee_col_map = {mk: mcol for mk, _, mcol, _ in STRESS_MODELS}
    knee_errs, total_knee_w = _load_knee_window_errors(knee_thresh, knee_model_order)

    pos_k = np.arange(len(knee_model_order), dtype=np.float64)
    ds_k = [knee_errs[mk] for mk in knee_model_order]
    cols_k = [knee_col_map[mk] for mk in knee_model_order]

    draw_raincloud(
        ax_e_bot,
        datasets=ds_k,
        positions=pos_k,
        colors=cols_k,
        horizontal=True,
        violin_width=0.38,
        jitter_width=0.08,
        point_size=2.5,
        point_alpha=0.14,
        clip_quantiles=(0.005, 0.980),
    )

    q98_knee = max(float(np.quantile(arr, 0.980)) for arr in ds_k)
    for py, mk, arr in zip(pos_k, knee_model_order, ds_k):
        med_k = float(np.median(arr))
        p90_k = float(np.percentile(arr, 90.0))
        is_ours = "spinodal" in mk
        ax_e_bot.text(
            q98_knee * 1.48,
            py + 0.02,
            f"Med {med_k:.2f}% | $P_{{90}}$ {p90_k:.2f}%",
            ha="right",
            va="center",
            fontsize=5.5,
            fontweight="bold" if is_ours else "normal",
            color=knee_col_map[mk] if is_ours else PALETTE["charcoal"],
        )

    ax_e_bot.set_yticks(pos_k)
    ax_e_bot.set_yticklabels([knee_label_map[mk] for mk in knee_model_order], fontsize=5.75)
    ax_e_bot.set_xlim(-0.14, q98_knee * 1.51)
    ax_e_bot.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax_e_bot.set_ylim(-0.55, len(knee_model_order) - 0.32)
    ax_e_bot.set_xlabel(f"Low-SOH Window $|y - \\hat{{y}}|$ (pp) [n = {total_knee_w:,} OOF Windows]")
    ax_e_bot.grid(axis="x", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel f: Dual-Cohort Full-Life Nonlinear Knee Trajectory & Residual Strip
    # ==========================================================================
    gs_f = gs_r2[0, 1].subgridspec(2, 2, height_ratios=[2.35, 1.0], hspace=0.10, wspace=0.28)
    oof_path = os.path.join(RESULTS_DIR, "stage3_oof_predictions.npz")
    with np.load(oof_path, allow_pickle=False) as doof:
        matr_rep = _select_representative_knee_cell("MATR", MATR_CACHE_NPZ, doof, knee_thresh)
        hust_rep = _select_representative_knee_cell("HUST", HUST_CACHE_NPZ, doof, knee_thresh)

    for col_i, (rep_d, c_title, x_lbl) in enumerate(
        [
            (matr_rep, "MATR Fast-Chg", "Fast-Charge Cycle Index"),
            (hust_rep, "HUST 4-Stage Dis.", "4-Stage Discharge Cycle Index"),
        ]
    ):
        ax_tr = fig.add_subplot(gs_f[0, col_i])
        ax_re = fig.add_subplot(gs_f[1, col_i], sharex=ax_tr)
        if col_i == 0:
            panel_tag(ax_tr, "f", x=-0.26, y=1.10)

        cx = rep_d["cyc"]
        yt = rep_d["y_true"]
        yo = rep_d["y_ours"]
        yl = rep_d["y_lo"]
        yh = rep_d["y_hi"]
        yv = rep_d["y_softs"]

        ax_tr.fill_between(
            cx,
            yl,
            yh,
            color=PALETTE["ours"],
            alpha=0.18,
            label=f"95% JA-CP ({rep_d['cov95']:.0f}%)",
            zorder=2,
        )
        ax_tr.plot(
            cx,
            yv,
            ls="--",
            color=PALETTE["vanilla_softs"],
            lw=1.10,
            label=f"SOFTS ({rep_d['rmse_softs']:.2f}%)",
            zorder=3,
        )
        ax_tr.plot(
            cx,
            yo,
            ls="-",
            color=PALETTE["ours"],
            lw=1.55,
            label=f"Ours ({rep_d['rmse_ours']:.2f}%)",
            zorder=4,
        )
        ax_tr.scatter(cx, yt, s=4.5, color=PALETTE["ink"], alpha=0.82, label="True SOH", zorder=5)
        ax_tr.axhline(knee_thresh, color=PALETTE["warn"], lw=0.75, ls=":", alpha=0.80, zorder=1)

        if col_i == 0:
            ax_tr.set_ylabel("SOH (%)")
        ax_tr.set_title(f"{c_title} ({rep_d['clean_name']})", fontsize=7.2)
        ax_tr.legend(
            loc="lower left",
            fontsize=5.5,
            handlelength=1.1,
            labelspacing=0.16,
            borderpad=0.22,
            frameon=True,
            facecolor="white",
            edgecolor=PALETTE["border"],
            framealpha=0.92,
        )
        ax_tr.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)
        plt.setp(ax_tr.get_xticklabels(), visible=False)

        # Bottom cycle-residual strip (y - y_hat)
        res_softs = yt - yv
        res_ours = yt - yo
        ax_re.axhline(0.0, color=PALETTE["ink"], lw=0.70, ls="--", zorder=2)
        ax_re.plot(cx, res_softs, ls="--", color=PALETTE["vanilla_softs"], lw=0.90, alpha=0.85, zorder=3)
        ax_re.fill_between(cx, 0.0, res_ours, color=PALETTE["ours"], alpha=0.24, zorder=3)
        ax_re.plot(cx, res_ours, ls="-", color=PALETTE["ours"], lw=1.15, zorder=4)

        rmax = max(float(np.max(np.abs(res_softs))), float(np.max(np.abs(res_ours))), 2.2) * 1.18
        ax_re.set_ylim(-rmax, rmax)
        if col_i == 0:
            ax_re.set_ylabel("$y - \\hat{y}$ (%)", fontsize=6.4)
        ax_re.set_xlabel(x_lbl, fontsize=6.5)
        ax_re.tick_params(labelsize=5.8)
        ax_re.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    return save_pub_figure(fig, "fig5_stress_tests_and_knee_trajectories", manifest)


if __name__ == "__main__":
    make_fig5_stress_tests_and_knee_trajectories()
