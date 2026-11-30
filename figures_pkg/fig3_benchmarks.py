"""Figure 3: Global 4-Cohort 5-Seed Benchmarks, Forest CIs, Polar Radar, 298-Cell Rainclouds, ECDF & Friedman CD."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .style_and_data import (
    PALETTE,
    RESULTS_DIR,
    apply_nature_rcparams,
    compute_per_cell_oof_metrics,
    draw_callout_pill,
    draw_raincloud,
    format_model_short,
    load_csv_rows,
    load_json_file,
    panel_tag,
    save_pub_figure,
)


MODEL_COLOR_MAP: Dict[str, str] = {
    "spinodal_full": PALETTE["ours"],
    "spinodal_hinv": PALETTE["hinv"],
    "lightgbm": PALETTE["lightgbm"],
    "vanilla_softs": PALETTE["vanilla_softs"],
    "bigru": PALETTE["bigru"],
    "timekan": PALETTE["timekan"],
    "timemixer": PALETTE["timemixer"],
    "patchtst": PALETTE["patchtst"],
    "itransformer": PALETTE["itransformer"],
    "rescnn1d": PALETTE["rescnn1d"],
    "dlinear": PALETTE["dlinear"],
    "ridge": PALETTE["muted"],
}

SHORT_MODEL_LABELS: Dict[str, str] = {
    "spinodal_full": "Ours (Full)",
    "spinodal_hinv": "Ours ($\\mathcal{H}_{\\mathrm{inv}}$)",
    "lightgbm": "LightGBM",
    "vanilla_softs": "Vanilla SOFTS",
    "bigru": "BiGRU",
    "timekan": "TimeKAN",
    "timemixer": "TimeMixer",
    "patchtst": "PatchTST",
    "itransformer": "iTransformer",
    "rescnn1d": "1D-ResCNN",
    "dlinear": "DLinear",
    "ridge": "Ridge",
}


def make_fig3_global_benchmarks_and_distributions(
    manifest: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Render Figure 3 (`a`--`f`): 4-Cohort Benchmarks, Forest Plot, Polar Radar, Raincloud, ECDF, and CD Ranks."""
    apply_nature_rcparams()

    t2_rows = load_csv_rows("table2_main_benchmarks.csv")
    t2b_rows = load_csv_rows("table2b_cross_protocol_transfer.csv")
    t2c_rows = load_csv_rows("table2c_single_window_blind_mode.csv")
    t4_rows = load_csv_rows("table4_stress_tests.csv")
    st3 = load_json_file(os.path.join(RESULTS_DIR, "stage3_benchmark_report.json"))

    by_ck = {(r["cohort"], r["model_key"]): r for r in t2_rows}
    by_ck_blind = {(r["cohort"], r["model_key"]): r for r in t2c_rows}
    n_cells_map = {c: int(by_ck[(c, "spinodal_full")]["n_cells"]) for c in ("MATR", "HUST", "SNL", "NAION")}

    # Compute exact 5-seed OOF per-cell and per-window metrics across all physical cells
    top6_keys = ["spinodal_full", "spinodal_hinv", "bigru", "lightgbm", "timekan", "vanilla_softs"]
    oof_stats = compute_per_cell_oof_metrics(top6_keys)
    n_total_cells = int(len(oof_stats["spinodal_full"]["cell_rmse"]))
    n_total_windows = int(len(oof_stats["spinodal_full"]["win_abs_err"]))

    fig = plt.figure(figsize=(10.2, 7.85))
    gs_outer = GridSpec(3, 1, figure=fig, height_ratios=[1.12, 1.08, 1.08], hspace=0.48)
    gs_r0 = gs_outer[0].subgridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.33)
    gs_r1 = gs_outer[1].subgridspec(1, 2, width_ratios=[0.96, 1.24], wspace=0.34)
    gs_r2 = gs_outer[2].subgridspec(1, 2, width_ratios=[0.98, 1.22], wspace=0.35)

    # ==========================================================================
    # Panel a (Wide Hero): 4-Cohort 5-Seed Flat-B1 + Cross-Chemistry NA-ion Sweep
    # ==========================================================================
    ax_a = fig.add_subplot(gs_r0[0, 0])
    panel_tag(ax_a, "a", x=-0.09, y=1.06)

    hero_models = [
        "ridge",
        "dlinear",
        "patchtst",
        "vanilla_softs",
        "timekan",
        "bigru",
        "lightgbm",
        "spinodal_hinv",
        "spinodal_full",
    ]
    snl_dt_row = next(r for r in t4_rows if r["stress_family"] == "Coarse_Sampling_dt" and r["cohort"] == "SNL")
    snl_dt_sec = int(round(float(snl_dt_row["condition_numeric"])))

    cohort_groups = [
        ("MATR", "rmse_flat_B1_pct", "rmse_flat_B1_seed_std", "MATR Low-Slope $\\mathcal{B}_1$\n(134/169 cells)"),
        ("HUST", "rmse_flat_B1_pct", "rmse_flat_B1_seed_std", "HUST Dynamic-$\\mathcal{B}_1$\n(77/77 cells)"),
        ("SNL", "rmse_flat_B1_pct", "rmse_flat_B1_seed_std", f"SNL {snl_dt_sec}s-$\\mathcal{{B}}_1$\n(18/18 cells)"),
        ("NAION", "rmse_pct", "rmse_seed_std", f"Na-ion Control\n({n_cells_map['NAION']} cells)"),
    ]

    x_grp = np.arange(len(cohort_groups), dtype=np.float64)
    bar_w = 0.088
    n_hm = len(hero_models)

    for gi in range(len(cohort_groups)):
        if gi % 2 == 1:
            ax_a.axvspan(gi - 0.46, gi + 0.46, color=PALETTE["band_alt"], alpha=0.85, zorder=0)

    max_bar_top = 0.0
    for mi, mk in enumerate(hero_models):
        vals = [float(by_ck[(c, mk)][vk]) for c, vk, _, _ in cohort_groups]
        stds = [float(by_ck[(c, mk)][sk]) for c, _, sk, _ in cohort_groups]
        offs = x_grp + (mi - (n_hm - 1) / 2.0) * bar_w
        is_ours = mk in ("spinodal_full", "spinodal_hinv")
        bars = ax_a.bar(
            offs,
            vals,
            width=bar_w * 0.90,
            yerr=stds,
            capsize=1.4,
            color=MODEL_COLOR_MAP[mk],
            edgecolor=PALETTE["ink"] if is_ours else "none",
            linewidth=0.60 if is_ours else 0.0,
            label=SHORT_MODEL_LABELS[mk],
            error_kw={"lw": 0.58, "ecolor": PALETTE["charcoal"]},
            zorder=3,
        )
        for gi, (bx, vv, sv) in enumerate(zip(bars, vals, stds)):
            max_bar_top = max(max_bar_top, vv + sv)
            c_code, vk_code, _, _ = cohort_groups[gi]
            best_in_grp = min(float(by_ck[(c_code, cand)][vk_code]) for cand in hero_models)
            if abs(vv - best_in_grp) < 1e-6:
                ax_a.text(
                    bx.get_x() + bx.get_width() / 2.0,
                    vv + sv + 0.09,
                    "#1",
                    ha="center",
                    va="bottom",
                    fontsize=5.6,
                    fontweight="bold",
                    color=MODEL_COLOR_MAP[mk],
                    zorder=6,
                )

    for gi, (c_code, vk_code, sk_code, _) in enumerate(cohort_groups):
        v_softs = float(by_ck[(c_code, "vanilla_softs")][vk_code])
        v_best_ours = min(
            float(by_ck[(c_code, "spinodal_full")][vk_code]),
            float(by_ck[(c_code, "spinodal_hinv")][vk_code]),
        )
        rel_red_pct = (v_best_ours - v_softs) / v_softs * 100.0
        grp_peak = max(
            float(by_ck[(c_code, cand)][vk_code]) + float(by_ck[(c_code, cand)][sk_code])
            for cand in hero_models
        )
        pill_y = grp_peak + (0.58 if c_code != "SNL" else 0.44)
        draw_callout_pill(
            ax_a,
            x=float(x_grp[gi]),
            y=pill_y,
            text=f"{rel_red_pct:.1f}% vs SOFTS",
            fg="#1E6F34",
            bg=PALETTE["gain_bg"],
            ec="#8CE99A",
            fontsize=5.6,
            use_axes_coords=False,
        )

    ax_a.set_xticks(x_grp)
    ax_a.set_xticklabels([lbl for _, _, _, lbl in cohort_groups], fontsize=6.3)
    ax_a.set_ylabel("5-Seed SOH RMSE (pp)")
    ax_a.set_ylim(0.0, max_bar_top * 1.46)
    ax_a.set_xlim(-0.52, len(cohort_groups) - 0.48)
    ax_a.set_title("Low-Slope $\\mathcal{B}_1$ & Cross-Chemistry Benchmark Sweep")
    ax_a.legend(
        loc="upper left",
        ncol=5,
        fontsize=5.4,
        columnspacing=0.55,
        handlelength=1.05,
        handletextpad=0.30,
        borderaxespad=0.25,
    )
    ax_a.grid(axis="y", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel b: Dual-Level Pale-Banded Forest Plot (10k Boot CI + 1-Win Blind Mode)
    # ==========================================================================
    ax_b = fig.add_subplot(gs_r0[0, 1])
    panel_tag(ax_b, "b", x=-0.22, y=1.06)

    baseline_keys = [
        r["model_key"]
        for r in t2_rows
        if r["cohort"] == "MATR" and r["model_key"] not in ("spinodal_full", "spinodal_hinv")
    ]
    baseline_keys = sorted(
        baseline_keys,
        key=lambda k: 0.5
        * (
            float(by_ck[("MATR", k)]["delta_rmse_ours_minus_model_pct"])
            + float(by_ck[("HUST", k)]["delta_rmse_ours_minus_model_pct"])
        ),
    )

    y_f = np.arange(len(baseline_keys), dtype=np.float64)
    for yi in range(len(baseline_keys)):
        if yi % 2 == 1:
            ax_b.axhspan(yi - 0.5, yi + 0.5, color=PALETTE["band_alt"], alpha=0.95, zorder=0)

    ax_b.plot([0.0, 0.0], [-0.6, len(baseline_keys) - 0.35], color=PALETTE["ink"], lw=0.85, ls="--", zorder=2)

    cohort_forest_specs = [
        ("MATR", PALETTE["MATR"], "o", +0.17),
        ("HUST", PALETTE["lightgbm"], "s", -0.17),
    ]
    for cname, col, mk_sym, y_off in cohort_forest_specs:
        d_ema = np.array([float(by_ck[(cname, k)]["delta_rmse_ours_minus_model_pct"]) for k in baseline_keys])
        ci_lo = np.array([float(by_ck[(cname, k)]["boot_ci95_low_pct"]) for k in baseline_keys])
        ci_hi = np.array([float(by_ck[(cname, k)]["boot_ci95_high_pct"]) for k in baseline_keys])
        d_blind = np.array(
            [float(by_ck_blind[(cname, k)]["delta_blind_rmse_ours_minus_model_pct"]) for k in baseline_keys]
        )
        err_l = np.maximum(d_ema - ci_lo, 0.0)
        err_r = np.maximum(ci_hi - d_ema, 0.0)

        ax_b.errorbar(
            d_ema,
            y_f + y_off,
            xerr=[err_l, err_r],
            fmt=mk_sym,
            color=col,
            ms=3.5,
            lw=0.95,
            capsize=1.6,
            zorder=4,
        )
        ax_b.plot(
            d_blind,
            y_f + y_off,
            linestyle="none",
            marker="D",
            ms=3.6,
            markerfacecolor="white",
            markeredgecolor=col,
            markeredgewidth=0.90,
            zorder=5,
        )

    ax_b.set_xscale("symlog", linthresh=0.45, linscale=1.65)
    ax_b.set_xticks([-2.5, -1.0, -0.4, -0.2, 0.0, 0.2])
    ax_b.set_xticklabels(["-2.5", "-1.0", "-0.4", "-0.2", "0", "+0.2"])
    ax_b.set_xlim(-3.20, 0.30)
    ax_b.set_ylim(-0.6, len(baseline_keys) + 0.88)
    ax_b.set_yticks(y_f)
    ax_b.set_yticklabels([SHORT_MODEL_LABELS[k] for k in baseline_keys], fontsize=6.1)
    ax_b.set_xlabel("$\\Delta\\mathrm{RMSE} = \\mathrm{Ours} - \\mathrm{Baseline}$ (pp SOH) [$<0$ Favors Ours]")
    ax_b.set_title("Paired 95% Boot CI & 1-Win Memoryless $\\Delta\\mathrm{RMSE}$")
    ax_b.grid(axis="x", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    forest_handles = [
        Line2D([0], [0], color=PALETTE["MATR"], marker="o", lw=1.0, ms=3.4, label=f"MATR EMA ({n_cells_map['MATR']}c)"),
        Line2D([0], [0], color=PALETTE["lightgbm"], marker="s", lw=1.0, ms=3.4, label=f"HUST EMA ({n_cells_map['HUST']}c)"),
        Line2D([0], [0], color=PALETTE["charcoal"], marker="D", ls="none", mfc="white", mew=0.9, ms=3.5, label="1-Win Memoryless"),
    ]
    ax_b.legend(
        handles=forest_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=3,
        fontsize=5.4,
        columnspacing=0.55,
        handlelength=1.0,
        handletextpad=0.28,
        borderpad=0.22,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["border"],
        framealpha=0.95,
    )

    # ==========================================================================
    # Panel c (Polar Projection): 6-Axis Normalized Relative Performance Radar
    # ==========================================================================
    gs_c = gs_r1[0, 0].subgridspec(2, 1, height_ratios=[1.0, 0.22], hspace=0.26)
    ax_c = fig.add_subplot(gs_c[0, 0], projection="polar")
    ax_c_leg = fig.add_subplot(gs_c[1, 0])
    ax_c_leg.axis("off")
    panel_tag(ax_c, "c", x=-0.56, y=1.12)

    m2h_fs_lookup: Dict[str, float] = {}
    for r in t2b_rows:
        if r["transfer_direction"] == "MATR_to_HUST" and r["protocol"].startswith("Few-Shot"):
            m_raw = r["model"]
            if "(Ours)" in m_raw:
                m2h_fs_lookup["spinodal_full"] = float(r["rmse_pct"])
            elif "(H_inv)" in m_raw:
                m2h_fs_lookup["spinodal_hinv"] = float(r["rmse_pct"])
            elif "LightGBM" in m_raw:
                m2h_fs_lookup["lightgbm"] = float(r["rmse_pct"])
            elif "TimeKAN" in m_raw:
                m2h_fs_lookup["timekan"] = float(r["rmse_pct"])
            elif "Vanilla SOFTS" in m_raw:
                m2h_fs_lookup["vanilla_softs"] = float(r["rmse_pct"])
            elif "TimeMixer" in m_raw:
                m2h_fs_lookup["timemixer"] = float(r["rmse_pct"])

    drift20_lookup: Dict[str, float] = {
        r["model_key"]: float(r["rmse_pct"])
        for r in t4_rows
        if r["stress_family"] == "Voltage_Drift_mV" and r["cohort"] == "MATR" and float(r["condition_numeric"]) == 20.0
    }

    radar_models = ["spinodal_full", "spinodal_hinv", "lightgbm", "bigru", "timekan", "vanilla_softs"]
    axis_defs = [
        ("MATR Flat-$\\mathcal{B}_1$", {mk: float(by_ck[("MATR", mk)]["rmse_flat_B1_pct"]) for mk in radar_models}),
        ("HUST\nDyn.-$\\mathcal{B}_1$", {mk: float(by_ck[("HUST", mk)]["rmse_flat_B1_pct"]) for mk in radar_models}),
        (f"SNL\n{snl_dt_sec}s-$\\mathcal{{B}}_1$", {mk: float(by_ck[("SNL", mk)]["rmse_flat_B1_pct"]) for mk in radar_models}),
        ("Na-ion All", {mk: float(by_ck[("NAION", mk)]["rmse_pct"]) for mk in radar_models}),
        ("MATR$\\to$HUST\nFew-Shot", {mk: m2h_fs_lookup[mk] for mk in radar_models if mk in m2h_fs_lookup}),
        ("$+20$ mV\nDrift", {mk: drift20_lookup[mk] for mk in radar_models if mk in drift20_lookup}),
    ]

    n_axes = len(axis_defs)
    angles = np.linspace(0.0, 2.0 * np.pi, n_axes, endpoint=False)
    ax_c.set_theta_offset(np.pi / 2.0)
    ax_c.set_theta_direction(-1)

    best_per_axis = [min(d.values()) for _, d in axis_defs]

    for mk in radar_models[::-1]:
        col = MODEL_COLOR_MAP[mk]
        is_ours = mk in ("spinodal_full", "spinodal_hinv")
        avail_idx = [ai for ai, (_, d) in enumerate(axis_defs) if mk in d]
        if len(avail_idx) == n_axes:
            scores = [best_per_axis[ai] / axis_defs[ai][1][mk] for ai in range(n_axes)]
            ang_closed = np.concatenate([angles, [angles[0]]])
            sc_closed = np.concatenate([scores, [scores[0]]])
            ls_p = "-" if is_ours else ("--" if mk in ("lightgbm", "vanilla_softs") else "-.")
            lw_p = 1.75 if mk == "spinodal_full" else (1.50 if mk == "spinodal_hinv" else 1.05)
            ax_c.plot(ang_closed, sc_closed, ls=ls_p, lw=lw_p, color=col, label=SHORT_MODEL_LABELS[mk], zorder=5 if is_ours else 3)
            if is_ours:
                ax_c.fill(ang_closed, sc_closed, color=col, alpha=0.11 if mk == "spinodal_full" else 0.07, zorder=2)
        else:
            ang_sub = np.array([angles[ai] for ai in avail_idx])
            sc_sub = np.array([best_per_axis[ai] / axis_defs[ai][1][mk] for ai in avail_idx])
            ax_c.plot(
                ang_sub,
                sc_sub,
                ls=":",
                lw=1.15,
                marker="s",
                ms=3.2,
                color=col,
                label=f"{SHORT_MODEL_LABELS[mk]} (In-Dom.)",
                zorder=4,
            )

    ax_c.set_ylim(0.25, 1.04)
    ax_c.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_c.set_yticklabels(["0.4", "0.6", "0.8", "1.0"], fontsize=5.2, color=PALETTE["muted"])
    ax_c.set_rlabel_position(202.0)
    for r_lbl_obj in ax_c.get_yticklabels():
        r_lbl_obj.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 0.20, "alpha": 0.82})
    ax_c.set_xticks(angles)
    ax_c.set_xticklabels([])
    ax_c.spines["polar"].set_color(PALETTE["border"])
    ax_c.spines["polar"].set_linewidth(0.75)
    ax_c.grid(color=PALETTE["grid"], ls=":", lw=0.65, alpha=0.75)

    for ai, (lbl_sp, _) in enumerate(axis_defs):
        ang = angles[ai]
        deg = np.degrees(ang) % 360.0
        if deg < 15.0 or deg > 345.0:
            ha_s, va_s, r_lbl = "center", "bottom", 1.12
        elif 165.0 < deg < 195.0:
            ha_s, va_s, r_lbl = "center", "top", 1.13
        elif deg <= 180.0:
            ha_s, va_s, r_lbl = "left", "center", 1.15
        else:
            ha_s, va_s, r_lbl = "right", "center", 1.15
        ax_c.text(
            ang,
            r_lbl,
            lbl_sp,
            ha=ha_s,
            va=va_s,
            fontsize=5.7,
            fontweight="bold",
            color=PALETTE["ink"],
            clip_on=False,
        )

    ax_c.set_title("6-Axis Score ($\\mathrm{RMSE}_{\\mathrm{best}}/\\mathrm{RMSE}$)", pad=18.5)
    hc, lc = ax_c.get_legend_handles_labels()
    ax_c_leg.legend(
        hc[::-1],
        lc[::-1],
        loc="center",
        ncol=3,
        fontsize=5.6,
        columnspacing=0.65,
        handlelength=1.2,
        handletextpad=0.32,
        labelspacing=0.25,
    )

    # ==========================================================================
    # Panel d: Physical Per-Cell RMSE Raincloud Across All Cohorts
    # ==========================================================================
    ax_d = fig.add_subplot(gs_r1[0, 1])
    panel_tag(ax_d, "d", x=-0.14, y=1.06)

    rc_order = ["vanilla_softs", "timekan", "lightgbm", "bigru", "spinodal_hinv", "spinodal_full"]
    rc_datasets = [oof_stats[mk]["cell_rmse"] for mk in rc_order]
    rc_positions = np.arange(len(rc_order), dtype=np.float64)
    rc_colors = [MODEL_COLOR_MAP[mk] for mk in rc_order]

    for yi in range(len(rc_order)):
        if yi % 2 == 1:
            ax_d.axhspan(yi - 0.5, yi + 0.5, color=PALETTE["band_alt"], alpha=0.80, zorder=0)

    draw_raincloud(
        ax_d,
        datasets=rc_datasets,
        positions=rc_positions,
        colors=rc_colors,
        horizontal=True,
        violin_width=0.38,
        jitter_width=0.09,
        point_size=5.0,
        point_alpha=0.36,
        clip_quantiles=(0.005, 0.990),
    )

    q99_max = max(float(np.quantile(ds, 0.990)) for ds in rc_datasets)
    x_right_lim = q99_max * 1.42
    x_med_col = q99_max * 1.39

    for pos, mk, ds in zip(rc_positions, rc_order, rc_datasets):
        med_v = float(np.median(ds))
        iqr_v = float(np.percentile(ds, 75.0) - np.percentile(ds, 25.0))
        is_ours = mk in ("spinodal_full", "spinodal_hinv")
        ax_d.text(
            x_med_col,
            pos + 0.02,
            f"Med {med_v:.2f}% (IQR {iqr_v:.2f})",
            ha="right",
            va="center",
            fontsize=5.6,
            fontweight="bold" if is_ours else "normal",
            color=MODEL_COLOR_MAP[mk] if is_ours else PALETTE["charcoal"],
            bbox={
                "boxstyle": "round,pad=0.14,rounding_size=0.25",
                "facecolor": PALETTE["ours_pale"] if mk == "spinodal_full" else "white",
                "edgecolor": PALETTE["border"] if not is_ours else MODEL_COLOR_MAP[mk],
                "linewidth": 0.45,
                "alpha": 0.94,
            },
            zorder=7,
        )

    ax_d.set_yticks(rc_positions)
    ax_d.set_yticklabels([SHORT_MODEL_LABELS[mk] for mk in rc_order], fontsize=6.2)
    ax_d.set_xlim(0.0, x_right_lim)
    ax_d.set_ylim(-0.52, len(rc_order) - 0.35)
    ax_d.set_xlabel(f"5-Seed OOF Per-Cell SOH RMSE (%) [All N = {n_total_cells} Physical Cells]")
    ax_d.set_title(f"Per-Cell Error Raincloud Distribution (N = {n_total_cells} Cells)")
    ax_d.grid(axis="x", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel e: Window-Level Absolute SOH Error ECDF (All OOF Windows + Tail Inset)
    # ==========================================================================
    ax_e = fig.add_subplot(gs_r2[0, 0])
    panel_tag(ax_e, "e", x=-0.16, y=1.06)

    ecdf_models = ["spinodal_full", "spinodal_hinv", "bigru", "lightgbm", "timekan", "vanilla_softs"]
    p90_vals: Dict[str, float] = {}

    ax_ins = ax_e.inset_axes([0.48, 0.07, 0.49, 0.22])
    ax_ins.set_facecolor("#FAFCFF")
    for sp in ("top", "right"):
        ax_ins.spines[sp].set_visible(True)
        ax_ins.spines[sp].set_color(PALETTE["border"])
        ax_ins.spines[sp].set_linewidth(0.55)

    for mk in ecdf_models[::-1]:
        errs = np.sort(oof_stats[mk]["win_abs_err"])
        n_w = len(errs)
        y_cdf = np.arange(1, n_w + 1, dtype=np.float64) / float(n_w)
        p90_vals[mk] = float(np.percentile(errs, 90.0))

        idx_sub = np.unique(np.linspace(0, n_w - 1, 900, dtype=int))
        is_ours = mk in ("spinodal_full", "spinodal_hinv")
        ls_e = "-" if is_ours else ("--" if mk in ("lightgbm", "vanilla_softs") else "-.")
        lw_e = 1.65 if mk == "spinodal_full" else (1.40 if mk == "spinodal_hinv" else 1.05)
        ax_e.plot(
            errs[idx_sub],
            y_cdf[idx_sub],
            ls=ls_e,
            lw=lw_e,
            color=MODEL_COLOR_MAP[mk],
            label=f"{SHORT_MODEL_LABELS[mk]} ({p90_vals[mk]:.2f}%)",
            zorder=5 if is_ours else 3,
        )
        ax_ins.plot(
            errs[idx_sub],
            y_cdf[idx_sub],
            ls=ls_e,
            lw=lw_e * 0.90,
            color=MODEL_COLOR_MAP[mk],
            zorder=5 if is_ours else 3,
        )

    ax_e.axhline(0.90, color=PALETTE["warn"], lw=0.85, ls="--", alpha=0.85, zorder=2)
    ax_e.text(
        0.12,
        0.915,
        "90th Pct ($P_{90}$)",
        fontsize=5.7,
        fontweight="bold",
        color=PALETTE["warn"],
        ha="left",
        va="bottom",
    )

    p90_min = min(p90_vals.values())
    p90_max = max(p90_vals.values())
    ax_ins.axhline(0.90, color=PALETTE["warn"], lw=0.75, ls="--", alpha=0.80)
    ax_ins.set_xlim(max(1.8, p90_min * 0.72), p90_max * 1.48)
    ax_ins.set_ylim(0.84, 0.992)
    ax_ins.set_title("Upper-Tail Zoom ($P_{84}$–$P_{99}$)", fontsize=5.6, pad=2.2, color=PALETTE["ink"])
    ax_ins.tick_params(labelsize=5.5, pad=1.2)
    ax_ins.grid(True, ls=":", color=PALETTE["grid"], alpha=0.55)

    he, le = ax_e.get_legend_handles_labels()
    ax_e.legend(
        he[::-1],
        le[::-1],
        title="Model ($P_{90}$ Error)",
        title_fontsize=5.4,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.85),
        fontsize=5.35,
        handlelength=1.1,
        labelspacing=0.10,
        borderpad=0.20,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["border"],
        framealpha=0.94,
    )

    ax_e.set_xlim(0.0, p90_max * 1.92)
    ax_e.set_ylim(0.0, 1.03)
    ax_e.set_xlabel("Window-Level Absolute SOH Error $|y - \\hat{y}|$ (%)")
    ax_e.set_ylabel("Empirical CDF $F(|e|)$")
    ax_e.set_title(f"Window Error ECDF (n = {n_total_windows:,} OOF Windows)")
    ax_e.grid(True, ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    # ==========================================================================
    # Panel f: Dual-Domain Friedman-Nemenyi Critical Difference Rank Spectrum
    # ==========================================================================
    ax_f = fig.add_subplot(gs_r2[0, 1])
    panel_tag(ax_f, "f", x=-0.20, y=1.06)

    fn_all = st3["friedman_nemenyi_298cells"]
    fn_b1 = st3["friedman_nemenyi_all_flat_B1"]
    ranks_all = fn_all["mean_ranks_298cells"]
    ranks_b1 = fn_b1["mean_ranks_all_flat_B1"]
    cd_b1 = float(fn_b1["nemenyi_cd_alpha005"])
    n_b1_cells = int(fn_b1["n_independent_physical_cells"])
    n_all_cells = int(fn_all["n_independent_physical_cells"])
    chi2_b1 = float(fn_b1["friedman_chi2"])
    chi2_all = float(fn_all["friedman_chi2"])

    sorted_b1 = sorted(ranks_b1.items(), key=lambda kv: kv[1])
    n_m_cd = len(sorted_b1)
    y_cd = np.arange(n_m_cd, dtype=np.float64)[::-1]

    r_top_b1 = float(sorted_b1[0][1])
    ax_f.axvspan(r_top_b1, r_top_b1 + cd_b1, color=PALETTE["ours_pale"], alpha=0.85, zorder=0)
    ax_f.axvline(r_top_b1 + cd_b1, color=PALETTE["hinv"], lw=0.80, ls="--", alpha=0.85, zorder=1)

    y_tick_labels_cd: List[str] = []
    max_r_seen = 0.0
    min_r_seen = 99.0

    for idx_row, (yi, (m_raw, r_b1_val)) in enumerate(zip(y_cd, sorted_b1)):
        if idx_row % 2 == 1:
            ax_f.axhspan(yi - 0.5, yi + 0.5, color=PALETTE["band_alt"], alpha=0.65, zorder=0)
        r_b1_f = float(r_b1_val)
        r_ov_f = float(ranks_all[m_raw])
        max_r_seen = max(max_r_seen, r_b1_f, r_ov_f)
        min_r_seen = min(min_r_seen, r_b1_f, r_ov_f)

        short_m = format_model_short(m_raw)
        y_tick_labels_cd.append(short_m)

        is_ours_full = "(Ours)" in m_raw
        is_hinv = "H_inv" in m_raw
        c_row = PALETTE["ours"] if is_ours_full else (PALETTE["hinv"] if is_hinv else PALETTE["charcoal"])

        ax_f.plot([r_b1_f, r_ov_f], [yi, yi], color=c_row, lw=1.05, alpha=0.65, zorder=3)
        ax_f.plot(
            r_b1_f,
            yi,
            marker="o",
            color=c_row,
            ms=4.6 if (is_ours_full or is_hinv) else 3.6,
            zorder=5,
        )
        ax_f.plot(
            r_ov_f,
            yi,
            marker="D",
            mfc="white",
            mec=c_row,
            mew=0.95,
            ms=3.7,
            zorder=4,
        )
        ax_f.text(
            max(r_b1_f, r_ov_f) + 0.14,
            yi,
            f"{r_b1_f:.2f} | {r_ov_f:.2f}",
            va="center",
            ha="left",
            fontsize=5.6,
            fontweight="bold" if (is_ours_full or is_hinv) else "normal",
            color=c_row,
        )

    # CD_0.05 bar positioned directly above the shaded top-rank equivalence zone
    y_cd_bar = n_m_cd - 0.05
    ax_f.plot([r_top_b1, r_top_b1 + cd_b1], [y_cd_bar, y_cd_bar], color=PALETTE["ours"], lw=1.8, zorder=6)
    ax_f.plot([r_top_b1, r_top_b1], [y_cd_bar - 0.16, y_cd_bar + 0.16], color=PALETTE["ours"], lw=1.1, zorder=6)
    ax_f.plot(
        [r_top_b1 + cd_b1, r_top_b1 + cd_b1],
        [y_cd_bar - 0.16, y_cd_bar + 0.16],
        color=PALETTE["ours"],
        lw=1.1,
        zorder=6,
    )
    ax_f.text(
        r_top_b1 + cd_b1 + 0.14,
        y_cd_bar,
        f"$\\mathcal{{B}}_1\\;\\mathrm{{CD}}_{{0.05}} = {cd_b1:.2f}$",
        ha="left",
        va="center",
        fontsize=5.7,
        fontweight="bold",
        color=PALETTE["ours"],
    )

    ax_f.set_yticks(y_cd)
    ax_f.set_yticklabels(y_tick_labels_cd, fontsize=6.0)
    for tick_lbl in ax_f.get_yticklabels():
        if "Ours" in tick_lbl.get_text():
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(PALETTE["ours"] if "Full" in tick_lbl.get_text() else PALETTE["hinv"])

    ax_f.set_xlim(min_r_seen - 0.38, max_r_seen + 1.45)
    ax_f.set_ylim(-0.62, n_m_cd + 0.65)
    ax_f.set_xlabel(
        f"Mean Cell Rank ($\\mathcal{{B}}_1\\;\\chi^2_F={chi2_b1:.1f}$ | Overall $\\chi^2_F={chi2_all:.1f}$; Lower = Better)"
    )
    ax_f.set_title("Dual-Domain Friedman–Nemenyi Rank Spectrum")
    ax_f.grid(axis="x", ls=":", color=PALETTE["grid"], alpha=0.55, zorder=1)

    cd_handles = [
        Line2D([0], [0], marker="o", color=PALETTE["ours"], ls="none", ms=4.2, label=f"Flat-$\\mathcal{{B}}_1$ ({n_b1_cells}c)"),
        Line2D([0], [0], marker="D", mfc="white", mec=PALETTE["charcoal"], ls="none", ms=3.8, label=f"Overall ({n_all_cells}c)"),
        Patch(facecolor=PALETTE["ours_pale"], edgecolor=PALETTE["hinv"], linestyle="--", lw=0.6, label="$\\mathrm{CD}_{0.05}$ Zone"),
    ]
    ax_f.legend(
        handles=cd_handles,
        loc="upper right",
        fontsize=5.6,
        handlelength=1.15,
        handletextpad=0.35,
        labelspacing=0.20,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["border"],
        framealpha=0.94,
    )

    return save_pub_figure(fig, "fig3_global_benchmarks_and_distributions", manifest)


if __name__ == "__main__":
    make_fig3_global_benchmarks_and_distributions()
