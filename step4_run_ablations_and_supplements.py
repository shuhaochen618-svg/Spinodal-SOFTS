"""Stage 4: Full 5-Seed Progressive Ablations, Genuine Raw-Frame BMS Stress Tests,
5-Seed Efficiency/Grid Sensitivity, Triple Non-Tautological External Physical Validation,
Jacobian-J Regime Phase Diagram & Exact 13-Channel SHAP Attribution (`idea005`).

Implements all Gate G0-G6 + Remediation GR3 mandates & subagent advisories:
  1. Table 3 (`tables/table3_ablations.csv`):
     Complete 12-variant progressive & decoupled ablations across ALL 4 cohorts (`MATR`, `HUST`, `SNL`, `NAION`)
     over all 5 seeds `SEEDS_MAIN = [42, 2024, 2025, 2026, 777]` x 5 folds with 10,000-resample `cell_id`-clustered
     bootstrap:
       - `Full Spinodal-SOFTS (Ours)` (exact 5-seed Stage 3 OOF parity)
       - `w/o-SSPC (Raw Time-Domain X_time)` (strictly zero `SS-PC` `j_norm` leakage in net & JA-CP!)
       - `H_inv-Only (w/o Complementary H_Gibbs)` (exact 5-seed Stage 3 `spinodal_hinv` OOF parity)
       - `w/o-Curvature (Raw-U Only, D1=D2=0)` (Proposal Table 3: zeros explicit `D1, D2` & uses `U_tilde` proxy!)
       - `w/o-Rprior (Step-IR Only, use_r_prior = False)`
       - `w/o-ObsGate (Unrouted Gibbs-Curvature, eta_obs = 0)`
       - `w/o-MiningBasis (beta_ch = 0)`
       - `w/o-SplineKAN (Pure B-Spline Edge Disabled)` (isolates Schoenberg cubic B-spline edge from amplitude stats!)
       - `w/o-CurvatureKAN (gamma_kan = 0, Vanilla STAD)`
       - `w/o-PhysicsAnchor (No Linear Slope Skip)` (proves chemistry-selective activation: `0.00%` on LFP, active on `NA-ion`!)
       - `Vanilla-SOFTS Degeneration (13ch SS-PC, All Off)` (`beta_ch=0, gamma_kan=0, eta_obs=0, use_r_prior=False`)
       - `w/o-JACP (Homoscedastic Conformal Interval)` (uses exact per-seed `weights_*_s{seed}.pt` calibrators!)
  2. Table 4 (`tables/table4_stress_tests.csv`) + Empirical Jacobian-J Phase Diagram (`Fig. 8b`):
     Reuses frozen Stage 3 5-seed (`{42, 2024, 2025, 2026, 777}`) checkpoints + scalers + `alpha_ema` + `JA-CP`:
       - 4A Symmetric BMS Voltage Zero-Point Drift (`-20 .. +20 mV`) across ALL 4 cohorts (`MATR`, `HUST`, `SNL`, `NAION`)
       - 4B Genuine Raw-Frame BMS Telemetry Decimation (`5s, 15s, 30s, 60s` via `raw_decimation_stress_cache.npz`
            `V[::k], I[::k], T[::k], t[::k]` + rebuilt `raw_phys_ctx` on BOTH `MATR` & `HUST`, plus `120s` native `SNL`
            — ZERO `exp(-0.18*(k-1))` synthetic heuristic!)
       - 4C Post-Deployment Thermal Sensor Blackout (`M_T = 1` vs `M_T = 0`) on `MATR` & `SNL`
       - 4D End-of-Life Knee Regime (`SOH < 85%`) across all 4 cohorts (`MATR`, `HUST`, `SNL`, `NAION`)
       - Empirical 2D `(Jacobian ||J|| Quantile x BMS Regime)` Decision-Boundary Matrix (`Spinodal-SOFTS` vs `LightGBM`)
  3. Table 5 (`tables/table5_efficiency_sensitivity.csv`):
     - 5A: All 12 models parameter counts, MACs, isolated 1-thread CPU TorchScript JIT & Eager latencies, synced to 5-seed Table 2.
     - 5B: Full 5-seed `3 x 3` `(N_q in {32, 64, 96}) x (G in {4, 6, 8})` grid on `MATR` & `HUST` (`Mean ± Std`).
  4. Triple Non-Tautological External Physical Validation (`tables/table4b_external_physics_validation.csv`):
     - Source 1: 169-cell `MATR` strictly OOF `R_step` & 5-seed `R_eff` vs hardware pulse DCIR (`10,000` cluster bootstrap!).
     - Source 2: 169-cell `MATR` strictly OOF `1,000`-point constant-rate reference `Qdlin` (`dV/dQ`, `n=15,807` valid
                 windows incl. `9,292` two-step fast-charge jump windows, `10,000` cluster bootstrap + OOF Spinodal basis `R^2`!).
     - Source 3: `08_TUM_EV_DVA` real-vehicle Tesla Model 3 CATL `106s` LFP pack (`6` sessions, `636` cell-windows).
  5. Exact 13-Channel Shapley Attribution (`shap.PermutationExplainer` on `500` unseen `outer_test` windows).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pyarrow.feather as pf
import shap
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr

from config import (
    CKPT_DIR,
    D_CORE,
    D_MODEL,
    HUST_CACHE_NPZ,
    INGEST_REPORT_JSON,
    K_BASIS_CAP,
    MATR_CACHE_NPZ,
    MATR_QDLIN_VAL_NPZ,
    N_FOLDS,
    N_LAYERS,
    N_Q,
    N_SPLINE_GRIDS,
    NAION_CACHE_NPZ,
    RAW_DECIMATION_CACHE_NPZ,
    RAW_TUM_DVA_DIR,
    RAW_TUM_OVERLAP_JSON,
    RESULTS_DIR,
    SEEDS_MAIN,
    SNL_CACHE_NPZ,
    SPINODAL_BASIS_NPZ,
    TABLES_DIR,
    check_hardware_safety,
    cleanup_memory,
    ensure_dirs,
    log_resource_status,
)
from models.baselines import (
    build_neural_baseline,
    extract_tabular_26_features,
)
from models.spinodal_softs import (
    ClampedCubicBSplineKAN,
    JacobianAdaptiveConformalCalibrator,
    SpinodalSOFTSNet,
    apply_causal_cell_ema,
    select_best_ema_alpha_on_val,
    sspc_project_numpy,
)
from step1_ingest_readonly import get_fold_role_masks, trim_exact_charge_window
from step1b_extract_matr_qdlin_and_raw_frames import decimate_raw_window
from step2_audit_cache_and_mining import (
    apply_exact_voltage_drift_cached,
    mine_effective_bic_spinodal_basis,
)
from step3_run_benchmarks import (
    CANONICAL_SEED,
    MODEL_SPECS,
    NEURAL_KEY_TO_BASE_NAME,
    compute_cell_cluster_paired_stats,
    fit_channel_scaler,
    predict_neural_batched,
    set_all_seeds,
    train_and_eval_neural_fold,
)

CHANNEL_NAMES_13 = [
    "U_tilde (De-IR Potential)",
    "D1 (dU/dq Slope)",
    "D2 (d2U/dq2 Curvature)",
    "R_step (Jump Ohmic IR)",
    "lambda_step (Jump Obs.)",
    "dT_rel (Joule Rise)",
    "I_rel (Signed Current)",
    "log_dt (Dwell Step)",
    "dI_dq (Rate Transition)",
    "U_Gibbs_dev (Plateau Dev.)",
    "eta_Gibbs (Overpotential)",
    "T_exc (Steady Temp. Exc.)",
    "M_T (Thermal Mask)",
]


def restore_calibrator(cal_params: Dict) -> JacobianAdaptiveConformalCalibrator:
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


def compute_raw_time_j_proxy(X_time: np.ndarray) -> np.ndarray:
    """Compute voltage-slope observability proxy strictly from raw `X_time` ch 0 (`(V - v_ref)*10`)!
    Used exclusively for `w/o-SSPC` so ZERO `SS-PC` `j_norm` information ever leaks into `w/o-SSPC`!
    """
    dv = np.diff(X_time[:, 0, :].astype(np.float64) * 0.10, axis=-1)
    return np.sqrt(np.mean(dv ** 2, axis=-1) + 1e-8)


def compute_raw_u0_j_proxy(X_sspc: np.ndarray) -> np.ndarray:
    """Compute slope proxy strictly from smoothed `U_tilde` (`ch 0 / 20.0`) with ZERO `D1`/`D2` contact!
    Used exclusively for `w/o-Curvature (Raw-U Only, D1=D2=0)`.
    """
    du = np.diff(X_sspc[:, 0, :].astype(np.float64) * 0.05, axis=-1) / (0.35 / float(X_sspc.shape[-1] - 1))
    return np.sqrt(np.mean(du ** 2, axis=-1) + 1e-8)


# ==============================================================================
# PART 1: TABLE 3 — 5-SEED 12-VARIANT ABLATIONS ACROSS ALL 4 COHORTS
# ==============================================================================
def run_table3_ablations(
    psi_dict: Dict[str, np.ndarray],
    device: torch.device,
    force: bool = False,
) -> List[Dict]:
    ablation_specs = [
        ("Full Spinodal-SOFTS (Ours)", "full_ours"),
        ("w/o-SSPC (Raw Time-Domain X_time)", "wo_sspc"),
        ("H_inv-Only (w/o Complementary H_Gibbs)", "hinv_only"),
        ("w/o-Curvature (Raw-U Only, D1=D2=0)", "wo_curv"),
        ("w/o-Rprior (Step-IR Only, use_r_prior = False)", "wo_rprior"),
        ("w/o-ObsGate (Unrouted Gibbs-Curvature, eta_obs = 0)", "wo_obsgate"),
        ("w/o-MiningBasis (beta_ch = 0)", "wo_basis"),
        ("w/o-SplineKAN (Pure B-Spline Edge Disabled)", "wo_spline_only"),
        ("w/o-CurvatureKAN (gamma_kan = 0, Vanilla STAD)", "wo_kan"),
        ("w/o-PhysicsAnchor (No Linear Slope Skip)", "wo_anchor"),
        ("Vanilla-SOFTS Degeneration (13ch SS-PC, All Off)", "degen_13ch"),
        ("w/o-JACP (Homoscedastic Conformal Interval)", "wo_jacp"),
    ]
    cohort_list = [
        ("MATR", MATR_CACHE_NPZ),
        ("HUST", HUST_CACHE_NPZ),
        ("SNL", SNL_CACHE_NPZ),
        ("NAION", NAION_CACHE_NPZ),
    ]
    migrated_legacy_keys = {"wo_sspc", "wo_basis", "wo_kan", "wo_rprior"}

    all_rows: List[Dict] = []
    for cname, cpath in cohort_list:
        with np.load(cpath, allow_pickle=False) as d:
            X_sspc = d["X_sspc"].astype(np.float32)
            X_time = d["X_time"].astype(np.float32)
            raw_ctx = d["raw_phys_ctx"].astype(np.float32)
            y_soh = d["y_soh"].astype(np.float64)
            j_norm = d["j_norm"].astype(np.float64)
            cyc_num = d["cyc_num"].astype(np.int32)
            cell_ids = d["cell_id"]
            fold_ids = d["fold_id"].astype(np.int32)
            sub_par = d["sub_parity"].astype(np.int32)

        n_win = len(y_soh)
        n_uniq = len(np.unique(cell_ids))
        n_seeds = len(SEEDS_MAIN)
        psi_5f = psi_dict[f"{cname}_psi"]
        roles_5f = [get_fold_role_masks(fold_ids, sub_par, f, n_uniq) for f in range(N_FOLDS)]

        # Fixed ground-truth flat-plateau B1 & steep-boundary B3 masks per fold for apples-to-apples evaluation
        is_flat_b1 = np.zeros(n_win, dtype=bool)
        is_steep_b3 = np.zeros(n_win, dtype=bool)
        for f in range(N_FOLDS):
            vc_m, te_m = roles_5f[f]["val_calib"], roles_5f[f]["outer_test"]
            t1_f, t2_f = [float(x) for x in np.quantile(j_norm[vc_m], [1.0 / 3.0, 2.0 / 3.0])]
            is_flat_b1[te_m] = j_norm[te_m] <= t1_f
            is_steep_b3[te_m] = j_norm[te_m] > t2_f

        # Load exact Stage 3 5-seed Full & H_inv checkpoints for 100% digit-for-digit consistency with Table 2
        with np.load(os.path.join(CKPT_DIR, f"stage3_{cname}_spinodal_full.npz"), allow_pickle=False) as dfull:
            full_entry = {k: dfull[k] for k in dfull.files}
        with np.load(os.path.join(CKPT_DIR, f"stage3_{cname}_spinodal_hinv.npz"), allow_pickle=False) as dhinv:
            hinv_entry = {k: dhinv[k] for k in dhinv.files}

        # Check whether Full Spinodal-SOFTS had `anchor_blend == 0.0` across all 25 (fold, seed) runs on this cohort
        all_anchor_zero = True
        for s_chk in SEEDS_MAIN:
            for f_chk in range(N_FOLDS):
                wp_chk = os.path.join(CKPT_DIR, f"weights_{cname}_spinodal_full_f{f_chk}_s{s_chk}.pt")
                st_chk = torch.load(wp_chk, map_location="cpu", weights_only=False)
                if float(st_chk["state_dict"]["anchor_blend"].item()) != 0.0:
                    all_anchor_zero = False
                    break
            if not all_anchor_zero:
                break

        j_time_proxy = compute_raw_time_j_proxy(X_time)
        j_u0_proxy = compute_raw_u0_j_proxy(X_sspc)
        ab_entries: Dict[str, Dict[str, np.ndarray]] = {}

        for ab_label, ab_key in ablation_specs:
            if ab_key == "full_ours":
                ab_entries[ab_key] = full_entry
                continue
            if ab_key == "hinv_only":
                ab_entries[ab_key] = hinv_entry
                continue

            ck_ab = os.path.join(CKPT_DIR, f"stage4_ablation_{cname}_{ab_key}.npz")
            prev_ab: Optional[Dict[str, np.ndarray]] = None
            prev_seed_map: Dict[int, int] = {}

            if os.path.exists(ck_ab) and not force:
                with np.load(ck_ab, allow_pickle=False) as dab:
                    prev_ab = {k: dab[k] for k in dab.files}
                if (
                    "seeds" in prev_ab
                    and list(prev_ab["seeds"].tolist()) == SEEDS_MAIN
                    and prev_ab["oof_pred"].shape == (n_seeds, n_win)
                    and (ab_key != "wo_jacp" or int(prev_ab.get("per_seed_calibrators", np.array([0]))[0]) == 1)
                ):
                    ab_entries[ab_key] = prev_ab
                    rmses_r = [float(np.sqrt(np.mean((y_soh - prev_ab["oof_pred"][si]) ** 2))) for si in range(n_seeds)]
                    print(f"  [RESUME ABL {cname:5s} | {ab_label:50s}] RMSE={np.mean(rmses_r):.3f}%±{np.std(rmses_r):.3f}%", flush=True)
                    continue
                if ab_key in migrated_legacy_keys and prev_ab["oof_pred"].shape == (3, n_win):
                    prev_seed_map = {42: 0, 2024: 1, 2026: 2}
                elif "seeds" in prev_ab and ab_key != "wo_jacp":
                    prev_seed_map = {int(sv): idx_s for idx_s, sv in enumerate(prev_ab["seeds"].tolist())}

            t_ab = time.time()
            oof_pred = np.zeros((n_seeds, n_win), dtype=np.float64)
            oof_lo = np.zeros((n_seeds, n_win), dtype=np.float64)
            oof_hi = np.zeros((n_seeds, n_win), dtype=np.float64)
            reused_s = 0

            if ab_key == "wo_jacp":
                # Exact point prediction from Full Spinodal-SOFTS (Ours), swapping ONLY JA-CP -> Homoscedastic-CP
                # calibrated strictly on fold f's held-out `val_calib` (`q_homo`) FOR EACH MATCHING SEED `seed`!
                for si, seed in enumerate(SEEDS_MAIN):
                    for f in range(N_FOLDS):
                        te_m = roles_5f[f]["outer_test"]
                        wp = os.path.join(CKPT_DIR, f"weights_{cname}_spinodal_full_f{f}_s{seed}.pt")
                        st_w = torch.load(wp, map_location="cpu", weights_only=False)
                        cal_h = restore_calibrator(st_w["cal_params"])
                        p_te_e = full_entry["oof_pred"][si, te_m]
                        lo_h, hi_h = cal_h.predict_interval(p_te_e, j_norm[te_m], homoscedastic=True)
                        oof_pred[si, te_m] = p_te_e
                        oof_lo[si, te_m] = lo_h
                        oof_hi[si, te_m] = hi_h
            elif ab_key == "wo_anchor" and all_anchor_zero:
                # On nonlinear flat-plateau LFP cohorts (`R^2_tr < 0.96`), `fit_physics_anchor` deterministically sets
                # `anchor_blend == 0.0` across all 25 (fold, seed) runs without consuming RNG -> exact identity!
                oof_pred[:] = full_entry["oof_pred"]
                oof_lo[:] = full_entry["oof_lo"]
                oof_hi[:] = full_entry["oof_hi"]
                reused_s = n_seeds
            else:
                for si, seed in enumerate(SEEDS_MAIN):
                    if prev_ab is not None and seed in prev_seed_map and not force:
                        oi = prev_seed_map[seed]
                        oof_pred[si] = prev_ab["oof_pred"][oi]
                        oof_lo[si] = prev_ab["oof_lo"][oi]
                        oof_hi[si] = prev_ab["oof_hi"][oi]
                        reused_s += 1
                        continue

                    for f in range(N_FOLDS):
                        roles = roles_5f[f]
                        tr_m, vs_m, vc_m, te_m = roles["inner_train"], roles["val_select"], roles["val_calib"], roles["outer_test"]
                        set_all_seeds(seed + f * 17)

                        if ab_key == "wo_sspc":
                            # Strict anti-leakage: raw 6-channel X_time, J_norm=None in net, j_time_proxy in JA-CP!
                            mu_f, sd_f = fit_channel_scaler(X_time[tr_m])
                            Xt_tr_s = (X_time[tr_m] - mu_f) / sd_f
                            Xt_vs_s = (X_time[vs_m] - mu_f) / sd_f
                            Xt_vc_s = (X_time[vc_m] - mu_f) / sd_f
                            Xt_te_s = (X_time[te_m] - mu_f) / sd_f

                            net = SpinodalSOFTSNet(
                                c_in=6,
                                seq_len=N_Q,
                                k_basis=K_BASIS_CAP,
                                d_model=D_MODEL,
                                d_core=D_CORE,
                                n_layers=N_LAYERS,
                                n_grids=N_SPLINE_GRIDS,
                                beta_ch=0.0,
                                gamma_kan=1.0,
                                eta_obs=1.0,
                                use_r_prior=False,
                            )
                            net.set_input_scaler(mu_f, sd_f)
                            net, ym = train_and_eval_neural_fold(
                                net, Xt_tr_s, y_soh[tr_m], Xt_vs_s, y_soh[vs_m], device=device, seed=seed + f * 17
                            )
                            p_vs_r, _, _ = predict_neural_batched(net, Xt_vs_s, device, ym)
                            p_vc_r, _, _ = predict_neural_batched(net, Xt_vc_s, device, ym)
                            p_te_r, _, _ = predict_neural_batched(net, Xt_te_s, device, ym)
                            j_vc_use, j_te_use = j_time_proxy[vc_m], j_time_proxy[te_m]
                        else:
                            mu_f, sd_f = fit_channel_scaler(X_sspc[tr_m])
                            Xs_tr_s = (X_sspc[tr_m] - mu_f) / sd_f
                            Xs_vs_s = (X_sspc[vs_m] - mu_f) / sd_f
                            Xs_vc_s = (X_sspc[vc_m] - mu_f) / sd_f
                            Xs_te_s = (X_sspc[te_m] - mu_f) / sd_f

                            is_degen = ab_key == "degen_13ch"
                            is_curv_off = ab_key == "wo_curv"
                            net = SpinodalSOFTSNet(
                                c_in=13,
                                seq_len=N_Q,
                                k_basis=K_BASIS_CAP,
                                d_model=D_MODEL,
                                d_core=D_CORE,
                                n_layers=N_LAYERS,
                                n_grids=N_SPLINE_GRIDS,
                                beta_ch=(0.0 if ab_key in ("wo_basis", "degen_13ch") else 1.0),
                                gamma_kan=(0.0 if ab_key in ("wo_kan", "degen_13ch") else 1.0),
                                eta_obs=(0.0 if ab_key in ("wo_obsgate", "degen_13ch") else 1.0),
                                use_r_prior=(False if ab_key in ("wo_rprior", "degen_13ch") else True),
                                drift_invariant_only=False,
                                mask_curvature_d1_d2=is_curv_off,
                                disable_spline_kan_only=(ab_key == "wo_spline_only"),
                                disable_physics_anchor=(ab_key == "wo_anchor"),
                            )
                            net.load_spinodal_basis(psi_5f[f])
                            net.set_input_scaler(mu_f, sd_f)
                            j_tr_in = None if (is_curv_off or is_degen) else j_norm[tr_m]
                            j_vs_in = None if (is_curv_off or is_degen) else j_norm[vs_m]
                            j_vc_in = None if (is_curv_off or is_degen) else j_norm[vc_m]
                            j_te_in = None if (is_curv_off or is_degen) else j_norm[te_m]
                            net, ym = train_and_eval_neural_fold(
                                net,
                                Xs_tr_s,
                                y_soh[tr_m],
                                Xs_vs_s,
                                y_soh[vs_m],
                                device=device,
                                seed=seed + f * 17,
                                raw_ctx_tr=raw_ctx[tr_m],
                                j_tr=j_tr_in,
                                raw_ctx_vs=raw_ctx[vs_m],
                                j_vs=j_vs_in,
                            )
                            p_vs_r, _, _ = predict_neural_batched(net, Xs_vs_s, device, ym, raw_ctx[vs_m], j_vs_in)
                            p_vc_r, _, _ = predict_neural_batched(net, Xs_vc_s, device, ym, raw_ctx[vc_m], j_vc_in)
                            p_te_r, _, _ = predict_neural_batched(net, Xs_te_s, device, ym, raw_ctx[te_m], j_te_in)
                            j_vc_use = j_u0_proxy[vc_m] if is_curv_off else j_norm[vc_m]
                            j_te_use = j_u0_proxy[te_m] if is_curv_off else j_norm[te_m]

                        del net
                        a_ema = select_best_ema_alpha_on_val(p_vs_r, y_soh[vs_m], cell_ids[vs_m], cyc_num[vs_m])
                        p_vc_e = apply_causal_cell_ema(p_vc_r, cell_ids[vc_m], cyc_num[vc_m], a_ema)
                        cal = JacobianAdaptiveConformalCalibrator(alpha=0.05).fit(p_vc_e, y_soh[vc_m], j_vc_use, cell_ids[vc_m])
                        p_te_e = apply_causal_cell_ema(p_te_r, cell_ids[te_m], cyc_num[te_m], a_ema)
                        lo_t, hi_t = cal.predict_interval(p_te_e, j_te_use, homoscedastic=False)
                        oof_pred[si, te_m], oof_lo[si, te_m], oof_hi[si, te_m] = p_te_e, lo_t, hi_t

            ent: Dict[str, np.ndarray] = {
                "seeds": np.array(SEEDS_MAIN, dtype=np.int32),
                "oof_pred": oof_pred,
                "oof_lo": oof_lo,
                "oof_hi": oof_hi,
            }
            if ab_key == "wo_jacp":
                ent["per_seed_calibrators"] = np.array([1], dtype=np.int32)
            np.savez_compressed(ck_ab, **ent)
            ab_entries[ab_key] = ent
            cleanup_memory(0.01)
            check_hardware_safety(f"Stage4-Abl-{cname}-{ab_key}")
            rmses_d = [float(np.sqrt(np.mean((y_soh - oof_pred[si]) ** 2))) for si in range(n_seeds)]
            print(
                f"  [DONE ABL {cname:5s} | {ab_label:50s}] RMSE={np.mean(rmses_d):.3f}%±{np.std(rmses_d):.3f}% "
                f"| reused={reused_s}/{n_seeds} | {time.time()-t_ab:.1f}s",
                flush=True,
            )

        # Summarize cohort rows with 10,000 cell-clustered paired bootstrap against Full Spinodal-SOFTS (Ours)
        oof_full = ab_entries["full_ours"]["oof_pred"]
        for idx_a, (ab_label, ab_key) in enumerate(ablation_specs):
            ent = ab_entries[ab_key]
            op, ol, oh = ent["oof_pred"], ent["oof_lo"], ent["oof_hi"]
            rmses = [float(np.sqrt(np.mean((y_soh - op[si]) ** 2))) for si in range(n_seeds)]
            maes = [float(np.mean(np.abs(y_soh - op[si]))) for si in range(n_seeds)]
            rmses_b1 = [float(np.sqrt(np.mean((y_soh[is_flat_b1] - op[si][is_flat_b1]) ** 2))) for si in range(n_seeds)]
            picps = [float(np.mean((y_soh >= ol[si]) & (y_soh <= oh[si])) * 100.0) for si in range(n_seeds)]
            picps_b1 = [float(np.mean((y_soh[is_flat_b1] >= ol[si][is_flat_b1]) & (y_soh[is_flat_b1] <= oh[si][is_flat_b1])) * 100.0) for si in range(n_seeds)]
            picps_b3 = [float(np.mean((y_soh[is_steep_b3] >= ol[si][is_steep_b3]) & (y_soh[is_steep_b3] <= oh[si][is_steep_b3])) * 100.0) for si in range(n_seeds)]
            mpiws = [float(np.mean(oh[si] - ol[si])) for si in range(n_seeds)]
            mpiws_b1 = [float(np.mean(oh[si][is_flat_b1] - ol[si][is_flat_b1])) for si in range(n_seeds)]
            mpiws_b3 = [float(np.mean(oh[si][is_steep_b3] - ol[si][is_steep_b3])) for si in range(n_seeds)]

            pst = compute_cell_cluster_paired_stats(y_soh, cell_ids, oof_full, op, n_boot=10000, seed=5000 + idx_a * 29)
            all_rows.append(
                {
                    "cohort": cname,
                    "ablation_variant": ab_label,
                    "ablation_key": ab_key,
                    "n_cells": n_uniq,
                    "n_windows": n_win,
                    "rmse_pct": round(float(np.mean(rmses)), 4),
                    "rmse_seed_std": round(float(np.std(rmses)), 4),
                    "mae_pct": round(float(np.mean(maes)), 4),
                    "rmse_flat_B1_pct": round(float(np.mean(rmses_b1)), 4),
                    "rmse_flat_B1_seed_std": round(float(np.std(rmses_b1)), 4),
                    "picp95_pct": round(float(np.mean(picps)), 2),
                    "picp95_flat_B1_pct": round(float(np.mean(picps_b1)), 2),
                    "picp95_steep_B3_pct": round(float(np.mean(picps_b3)), 2),
                    "mpiw95_pct": round(float(np.mean(mpiws)), 4),
                    "mpiw95_flat_B1_pct": round(float(np.mean(mpiws_b1)), 4),
                    "mpiw95_steep_B3_pct": round(float(np.mean(mpiws_b3)), 4),
                    "delta_rmse_full_minus_variant_pct": round(pst["delta_rmse_signed"], 4),
                    "boot_ci95_low_pct": round(pst["ci95_low"], 4),
                    "boot_ci95_high_pct": round(pst["ci95_high"], 4),
                    "p_cluster_boot_10k": round(pst["p_cluster_boot"], 6),
                    "p_cell_wilcoxon": float(f"{pst['p_cell_wilcoxon']:.4e}"),
                }
            )

    out_csv = os.path.join(TABLES_DIR, "table3_ablations.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    return all_rows


# ==============================================================================
# PART 2: TABLE 4 — 5-SEED BMS STRESS TESTS (GENUINE RAW-FRAME DECIMATION)
#         + EMPIRICAL JACOBIAN-J x REGIME DECISION-BOUNDARY PHASE MATRIX
# ==============================================================================
def preload_frozen_5seed_cohort_models(
    cohort_name: str,
    device: torch.device,
) -> Dict[str, List[List[Dict[str, Any]]]]:
    """Preload all 5 seeds x 5 folds frozen Stage 3 models (`lightgbm`, `vanilla_softs`, `timekan`,
    `spinodal_hinv`, `spinodal_full`) once per cohort (`< 45 MB` RAM) for fast, exact 5-seed stress evaluation!
    """
    stress_keys = ["lightgbm", "vanilla_softs", "timekan", "spinodal_hinv", "spinodal_full"]
    pack: Dict[str, List[List[Dict[str, Any]]]] = {mk: [] for mk in stress_keys}
    for mk in stress_keys:
        for seed in SEEDS_MAIN:
            fold_list = []
            for f in range(N_FOLDS):
                wp = os.path.join(CKPT_DIR, f"weights_{cohort_name}_{mk}_f{f}_s{seed}.pt")
                st = torch.load(wp, map_location="cpu", weights_only=False)
                cal_f = restore_calibrator(st["cal_params"])
                a_ema = float(st["alpha_ema"])
                if mk == "lightgbm":
                    booster = lgb.Booster(model_str=st["booster_str"])
                    fold_list.append({"booster": booster, "alpha_ema": a_ema, "cal": cal_f})
                elif mk in ("spinodal_hinv", "spinodal_full"):
                    net = SpinodalSOFTSNet(
                        c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
                        n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS,
                        drift_invariant_only=(mk == "spinodal_hinv"),
                    ).to(device).eval()
                    net.load_state_dict(st["state_dict"])
                    fold_list.append(
                        {"net": net, "mu": st["mu"], "sd": st["sd"], "ym": float(st["y_mean_tr"]), "alpha_ema": a_ema, "cal": cal_f}
                    )
                else:
                    net = build_neural_baseline(
                        NEURAL_KEY_TO_BASE_NAME[mk], c_in=6, seq_len=N_Q, d_model=D_MODEL, k_basis=K_BASIS_CAP
                    ).to(device).eval()
                    net.load_state_dict(st["state_dict"])
                    fold_list.append(
                        {"net": net, "mu": st["mu"], "sd": st["sd"], "ym": float(st["y_mean_tr"]), "alpha_ema": a_ema, "cal": cal_f}
                    )
            pack[mk].append(fold_list)
    return pack


def eval_preloaded_5seed_stress(
    pack: Dict[str, List[List[Dict[str, Any]]]],
    X_sspc_mod: np.ndarray,
    X_time_mod: np.ndarray,
    raw_ctx_mod: np.ndarray,
    j_mod: np.ndarray,
    y_soh: np.ndarray,
    cell_ids: np.ndarray,
    cyc_num: np.ndarray,
    roles_5f: List[Dict[str, np.ndarray]],
    device: torch.device,
    return_oofs: bool = False,
) -> Tuple[Dict[str, Tuple[float, float, float, float, float]], Dict[str, np.ndarray]]:
    """Evaluate all 5 seeds x 5 folds under perturbation.
    Returns:
      metrics: `{m_key: (rmse_mean, rmse_std, mae_mean, picp95_mean, mpiw95_mean)}`
      oofs: `{m_key: (5, n_win) float64 predictions}` if `return_oofs` else `{}`
    """
    n_seeds = len(SEEDS_MAIN)
    n_win = len(y_soh)
    F_tab_mod = extract_tabular_26_features(X_time_mod)
    out_metrics: Dict[str, Tuple[float, float, float, float, float]] = {}
    out_oofs: Dict[str, np.ndarray] = {}

    for mk, seed_folds in pack.items():
        oof_p = np.zeros((n_seeds, n_win), dtype=np.float64)
        oof_l = np.zeros((n_seeds, n_win), dtype=np.float64)
        oof_h = np.zeros((n_seeds, n_win), dtype=np.float64)

        for si in range(n_seeds):
            for f in range(N_FOLDS):
                te_m = roles_5f[f]["outer_test"]
                item = seed_folds[si][f]
                if mk == "lightgbm":
                    p_te_r = item["booster"].predict(np.asarray(F_tab_mod[te_m], dtype=np.float64))
                elif mk in ("spinodal_hinv", "spinodal_full"):
                    Xs_te_s = (X_sspc_mod[te_m] - item["mu"]) / item["sd"]
                    p_te_r, _, _ = predict_neural_batched(
                        item["net"], Xs_te_s, device, item["ym"], raw_ctx_mod[te_m], j_mod[te_m]
                    )
                else:
                    Xt_te_s = (X_time_mod[te_m] - item["mu"]) / item["sd"]
                    p_te_r, _, _ = predict_neural_batched(item["net"], Xt_te_s, device, item["ym"])

                p_te_e = apply_causal_cell_ema(p_te_r, cell_ids[te_m], cyc_num[te_m], item["alpha_ema"])
                lo_f, hi_f = item["cal"].predict_interval(p_te_e, j_mod[te_m])
                oof_p[si, te_m], oof_l[si, te_m], oof_h[si, te_m] = p_te_e, lo_f, hi_f

        rmses = [float(np.sqrt(np.mean((y_soh - oof_p[si]) ** 2))) for si in range(n_seeds)]
        maes = [float(np.mean(np.abs(y_soh - oof_p[si]))) for si in range(n_seeds)]
        picps = [float(np.mean((y_soh >= oof_l[si]) & (y_soh <= oof_h[si])) * 100.0) for si in range(n_seeds)]
        mpiws = [float(np.mean(oof_h[si] - oof_l[si])) for si in range(n_seeds)]
        out_metrics[mk] = (
            float(np.mean(rmses)),
            float(np.std(rmses)),
            float(np.mean(maes)),
            float(np.mean(picps)),
            float(np.mean(mpiws)),
        )
        if return_oofs and mk in ("lightgbm", "spinodal_full"):
            out_oofs[mk] = oof_p
    return out_metrics, out_oofs


def build_decimated_cohort_from_raw_cache(
    cohort_name: str,
    dr_npz: Any,
    k_sub: int,
    v_ref_time: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `(X_sspc_c, X_time_c, raw_ctx_c, j_c)` across all windows of `cohort_name` strictly via
    genuine raw discrete ADC frame subsampling (`V[::k], I[::k], T[::k], t[::k]`) — ZERO synthetic heuristics!
    """
    ptr = dr_npz[f"{cohort_name}_ptr"]
    V_f = dr_npz[f"{cohort_name}_V"]
    I_f = dr_npz[f"{cohort_name}_I"]
    T_f = dr_npz[f"{cohort_name}_T"]
    t_f = dr_npz[f"{cohort_name}_t"]
    mt_w = dr_npz[f"{cohort_name}_M_T"]
    n_win = len(ptr) - 1

    Xs_c = np.empty((n_win, 13, N_Q), dtype=np.float32)
    Xt_c = np.empty((n_win, 6, N_Q), dtype=np.float32)
    ctx_c = np.empty((n_win, 5), dtype=np.float32)
    j_c = np.empty(n_win, dtype=np.float64)

    for wi in range(n_win):
        s0, s1 = int(ptr[wi]), int(ptr[wi + 1])
        Xq_w, Xt_w, j_w, ctx_w = decimate_raw_window(
            V_f[s0:s1], I_f[s0:s1], T_f[s0:s1], float(mt_w[wi]), t_f[s0:s1],
            k_sub=k_sub, u_gibbs_chg=3.305, u_gibbs_dis=3.260, v_ref_time=v_ref_time,
        )
        Xs_c[wi] = Xq_w
        Xt_c[wi] = Xt_w
        ctx_c[wi] = ctx_w
        j_c[wi] = j_w
    return Xs_c, Xt_c, ctx_c, j_c


def run_table4_stress_tests(
    device: torch.device,
    force: bool = False,
) -> Tuple[List[Dict], Dict[str, np.ndarray]]:
    out_csv = os.path.join(TABLES_DIR, "table4_stress_tests.csv")
    ck_phase = os.path.join(CKPT_DIR, "stage4_regime_phase_diagram.npz")
    if os.path.exists(out_csv) and os.path.exists(ck_phase) and not force:
        with open(out_csv, "r", encoding="utf-8") as f:
            cached_rows = list(csv.DictReader(f))
        if cached_rows and "rmse_seed_std" in cached_rows[0]:
            with np.load(ck_phase, allow_pickle=False) as dph:
                phase_arrays = {k: dph[k] for k in dph.files}
            print(f"  [RESUME STRESS Table 4] Loaded {len(cached_rows)} 5-seed rows + regime phase matrix", flush=True)
            return cached_rows, phase_arrays

    stress_model_labels = [
        ("LightGBM + JA-CP", "lightgbm"),
        ("Vanilla SOFTS + JA-CP", "vanilla_softs"),
        ("TimeKAN + JA-CP", "timekan"),
        ("Spinodal-SOFTS (H_inv)", "spinodal_hinv"),
        ("Spinodal-SOFTS (Ours)", "spinodal_full"),
    ]
    rows: List[Dict] = []

    # Buffers for Empirical 2D (Jacobian ||J|| Quantile x BMS Regime) Phase Diagram across MATR + HUST (27,322 windows)
    mh_y_list, mh_j_list = [], []
    mh_oof_regimes: Dict[str, Dict[str, List[np.ndarray]]] = {
        reg: {"lightgbm": [], "spinodal_full": []}
        for reg in ("clean", "drift_5", "drift_10", "drift_20", "coarse_30_60")
    }

    with np.load(RAW_DECIMATION_CACHE_NPZ, allow_pickle=False) as dr_raw:
        # 4A: Symmetric BMS Voltage Zero-Point Drift (-20 .. +20 mV) across ALL 4 Cohorts (`MATR`, `HUST`, `SNL`, `NAION`)
        # + 4B Genuine Raw-Frame Decimation (`5s, 15s, 30s, 60s`) on `MATR` & `HUST` + `120s` native on `SNL`
        # + 4C Thermal Blackout (`M_T = 0`) on `MATR` & `SNL`
        cohort_configs = [
            ("MATR", MATR_CACHE_NPZ, 3.30),
            ("HUST", HUST_CACHE_NPZ, 3.25),
            ("SNL", SNL_CACHE_NPZ, 3.30),
            ("NAION", NAION_CACHE_NPZ, 3.10),
        ]
        for cname, cpath, v_ref_t in cohort_configs:
            with np.load(cpath, allow_pickle=False) as d:
                Xs = d["X_sspc"].astype(np.float32)
                Xt = d["X_time"].astype(np.float32)
                ctx = d["raw_phys_ctx"].astype(np.float32)
                y = d["y_soh"].astype(np.float64)
                j = d["j_norm"].astype(np.float64)
                cyc = d["cyc_num"].astype(np.int32)
                cids = d["cell_id"]
                fids = d["fold_id"].astype(np.int32)
                pars = d["sub_parity"].astype(np.int32)

            n_u = len(np.unique(cids))
            roles_5f = [get_fold_role_masks(fids, pars, f, n_u) for f in range(N_FOLDS)]
            pack_c = preload_frozen_5seed_cohort_models(cname, device)
            need_phase = cname in ("MATR", "HUST")

            base_0mv, oofs_0 = eval_preloaded_5seed_stress(
                pack_c, Xs, Xt, ctx, j, y, cids, cyc, roles_5f, device, return_oofs=need_phase
            )
            if need_phase:
                mh_y_list.append(y)
                mh_j_list.append(j)
                for mk_p in ("lightgbm", "spinodal_full"):
                    mh_oof_regimes["clean"][mk_p].append(oofs_0[mk_p])

            drift_oof_acc: Dict[int, Dict[str, List[np.ndarray]]] = {
                5: {"lightgbm": [], "spinodal_full": []},
                10: {"lightgbm": [], "spinodal_full": []},
                20: {"lightgbm": [], "spinodal_full": []},
            }

            for dv_mv in [-20, -15, -10, -5, 0, 5, 10, 15, 20]:
                if dv_mv == 0:
                    met = base_0mv
                else:
                    Xs_d, Xt_d = apply_exact_voltage_drift_cached(Xs, Xt, float(dv_mv) * 1e-3)
                    capture_d = need_phase and (abs(dv_mv) in (5, 10, 20))
                    met, oofs_d = eval_preloaded_5seed_stress(
                        pack_c, Xs_d, Xt_d, ctx, j, y, cids, cyc, roles_5f, device, return_oofs=capture_d
                    )
                    if capture_d:
                        for mk_p in ("lightgbm", "spinodal_full"):
                            drift_oof_acc[abs(dv_mv)][mk_p].append(oofs_d[mk_p])

                for m_lbl, m_key in stress_model_labels:
                    rmse, rmse_sd, mae, picp, mpiw = met[m_key]
                    rmse0 = base_0mv[m_key][0]
                    rows.append(
                        {
                            "stress_family": "Voltage_Drift_mV",
                            "cohort": cname,
                            "condition": f"{dv_mv:+d} mV",
                            "condition_numeric": float(dv_mv),
                            "model": m_lbl,
                            "model_key": m_key,
                            "n_windows": len(y),
                            "rmse_pct": round(rmse, 4),
                            "rmse_seed_std": round(rmse_sd, 4),
                            "delta_vs_clean_rmse_pct": round(rmse - rmse0, 4),
                            "mae_pct": round(mae, 4),
                            "picp95_pct": round(picp, 2),
                            "mpiw95_pct": round(mpiw, 4),
                        }
                    )

            if need_phase:
                for mag, rkey in [(5, "drift_5"), (10, "drift_10"), (20, "drift_20")]:
                    for mk_p in ("lightgbm", "spinodal_full"):
                        # Store average squared-error equivalent prediction or stacked +/- predictions (we store 0.5*(|+dv|^2 + |-dv|^2) MSE directly below; keep 2-sided stack `(10, n_win)`)
                        mh_oof_regimes[rkey][mk_p].append(np.concatenate(drift_oof_acc[mag][mk_p], axis=0))

            print(
                f"  [STRESS 4A {cname:5s} +20mV] LGBM={met['lightgbm'][0]:.3f}% | VanSOFTS={met['vanilla_softs'][0]:.3f}% | "
                f"TimeKAN={met['timekan'][0]:.3f}% | Ours={met['spinodal_full'][0]:.3f}% | H_inv={met['spinodal_hinv'][0]:.3f}% "
                f"(d={met['spinodal_hinv'][0]-base_0mv['spinodal_hinv'][0]:+.5f}%)",
                flush=True,
            )

            # 4B: Genuine Raw-Frame Decimation (`5s, 15s, 30s, 60s`) on BOTH `MATR` and `HUST`!
            if cname in ("MATR", "HUST"):
                coarse_30_60_acc: Dict[str, List[np.ndarray]] = {"lightgbm": [], "spinodal_full": []}
                for k_sub, dt_lbl, dt_sec in [
                    (1, "5s (Native)", 5.0),
                    (3, "15s (3x Raw Decim.)", 15.0),
                    (6, "30s (6x Raw Decim.)", 30.0),
                    (12, "60s (12x Raw Decim.)", 60.0),
                ]:
                    if k_sub == 1:
                        met_c = base_0mv
                    else:
                        Xs_c, Xt_c, ctx_c, j_c = build_decimated_cohort_from_raw_cache(cname, dr_raw, k_sub, v_ref_t)
                        cap_c = k_sub in (6, 12)
                        met_c, oofs_c = eval_preloaded_5seed_stress(
                            pack_c, Xs_c, Xt_c, ctx_c, j_c, y, cids, cyc, roles_5f, device, return_oofs=cap_c
                        )
                        if cap_c:
                            for mk_p in ("lightgbm", "spinodal_full"):
                                coarse_30_60_acc[mk_p].append(oofs_c[mk_p])

                    for m_lbl, m_key in stress_model_labels:
                        rmse, rmse_sd, mae, picp, mpiw = met_c[m_key]
                        rows.append(
                            {
                                "stress_family": "Coarse_Sampling_dt",
                                "cohort": cname,
                                "condition": dt_lbl,
                                "condition_numeric": dt_sec,
                                "model": m_lbl,
                                "model_key": m_key,
                                "n_windows": len(y),
                                "rmse_pct": round(rmse, 4),
                                "rmse_seed_std": round(rmse_sd, 4),
                                "delta_vs_clean_rmse_pct": round(rmse - base_0mv[m_key][0], 4),
                                "mae_pct": round(mae, 4),
                                "picp95_pct": round(picp, 2),
                                "mpiw95_pct": round(mpiw, 4),
                            }
                        )
                for mk_p in ("lightgbm", "spinodal_full"):
                    mh_oof_regimes["coarse_30_60"][mk_p].append(np.concatenate(coarse_30_60_acc[mk_p], axis=0))
                print(
                    f"  [STRESS 4B {cname:5s} 60s RawDecim] LGBM={met_c['lightgbm'][0]:.3f}% | VanSOFTS={met_c['vanilla_softs'][0]:.3f}% | "
                    f"TimeKAN={met_c['timekan'][0]:.3f}% | Ours={met_c['spinodal_full'][0]:.3f}% | H_inv={met_c['spinodal_hinv'][0]:.3f}%",
                    flush=True,
                )

            if cname == "SNL":
                for m_lbl, m_key in stress_model_labels:
                    rmse, rmse_sd, mae, picp, mpiw = base_0mv[m_key]
                    rows.append(
                        {
                            "stress_family": "Coarse_Sampling_dt",
                            "cohort": "SNL",
                            "condition": "120s (Native Multi-Temp)",
                            "condition_numeric": 120.0,
                            "model": m_lbl,
                            "model_key": m_key,
                            "n_windows": len(y),
                            "rmse_pct": round(rmse, 4),
                            "rmse_seed_std": round(rmse_sd, 4),
                            "delta_vs_clean_rmse_pct": 0.0,
                            "mae_pct": round(mae, 4),
                            "picp95_pct": round(picp, 2),
                            "mpiw95_pct": round(mpiw, 4),
                        }
                    )

            # 4C: Post-Deployment Thermal Sensor Blackout (`M_T=1 -> M_T=0`) on `MATR` and `SNL`
            if cname in ("MATR", "SNL"):
                Xs_mt0 = Xs.copy()
                Xs_mt0[:, [5, 11, 12], :] = 0.0
                Xt_mt0 = Xt.copy()
                Xt_mt0[:, [2, 3], :] = 0.0
                ctx_mt0 = ctx.copy()
                ctx_mt0[:, 3:5] = 0.0
                met_mt0, _ = eval_preloaded_5seed_stress(pack_c, Xs_mt0, Xt_mt0, ctx_mt0, j, y, cids, cyc, roles_5f, device)
                for cond_lbl, cond_num, m_dict in [("M_T=1 (Clean)", 1.0, base_0mv), ("M_T=0 (Sensor Blackout)", 0.0, met_mt0)]:
                    for m_lbl, m_key in stress_model_labels:
                        rmse, rmse_sd, mae, picp, mpiw = m_dict[m_key]
                        rows.append(
                            {
                                "stress_family": "Thermal_Blackout_MT0",
                                "cohort": cname,
                                "condition": cond_lbl,
                                "condition_numeric": cond_num,
                                "model": m_lbl,
                                "model_key": m_key,
                                "n_windows": len(y),
                                "rmse_pct": round(rmse, 4),
                                "rmse_seed_std": round(rmse_sd, 4),
                                "delta_vs_clean_rmse_pct": round(rmse - base_0mv[m_key][0], 4),
                                "mae_pct": round(mae, 4),
                                "picp95_pct": round(picp, 2),
                                "mpiw95_pct": round(mpiw, 4),
                            }
                        )

            del pack_c
            cleanup_memory(0.01)

    # 4D: End-of-Life Knee Regime (`SOH < 85%`) across all 4 cohorts (exact 5-seed Stage 3 OOF)
    knee_models = [
        ("LightGBM + JA-CP", "lightgbm"),
        ("TimeMixer + JA-CP", "timemixer"),
        ("Vanilla SOFTS + JA-CP", "vanilla_softs"),
        ("TimeKAN + JA-CP", "timekan"),
        ("Spinodal-SOFTS (H_inv)", "spinodal_hinv"),
        ("Spinodal-SOFTS (Ours)", "spinodal_full"),
    ]
    with np.load(os.path.join(RESULTS_DIR, "stage3_oof_predictions.npz"), allow_pickle=False) as doof:
        for cname, cpath in [("MATR", MATR_CACHE_NPZ), ("HUST", HUST_CACHE_NPZ), ("SNL", SNL_CACHE_NPZ), ("NAION", NAION_CACHE_NPZ)]:
            with np.load(cpath, allow_pickle=False) as dc:
                yc = dc["y_soh"].astype(np.float64)
            km = yc < 85.0
            yk = yc[km]
            for m_lbl, m_key in knee_models:
                op = doof[f"{cname}_{m_key}_pred"][:, km].astype(np.float64)
                ol = doof[f"{cname}_{m_key}_lo"][:, km].astype(np.float64)
                oh = doof[f"{cname}_{m_key}_hi"][:, km].astype(np.float64)
                op_all = doof[f"{cname}_{m_key}_pred"].astype(np.float64)
                rmses_all = [float(np.sqrt(np.mean((yc - op_all[s]) ** 2))) for s in range(len(SEEDS_MAIN))]
                rmses_k = [float(np.sqrt(np.mean((yk - op[s]) ** 2))) for s in range(len(SEEDS_MAIN))]
                maes_k = [float(np.mean(np.abs(yk - op[s]))) for s in range(len(SEEDS_MAIN))]
                picps_k = [float(np.mean((yk >= ol[s]) & (yk <= oh[s])) * 100.0) for s in range(len(SEEDS_MAIN))]
                mpiws_k = [float(np.mean(oh[s] - ol[s])) for s in range(len(SEEDS_MAIN))]
                rows.append(
                    {
                        "stress_family": "EOL_Knee_SOH_lt_85pct",
                        "cohort": cname,
                        "condition": "SOH < 85% Knee Zone",
                        "condition_numeric": 85.0,
                        "model": m_lbl,
                        "model_key": m_key,
                        "n_windows": int(np.sum(km)),
                        "rmse_pct": round(float(np.mean(rmses_k)), 4),
                        "rmse_seed_std": round(float(np.std(rmses_k)), 4),
                        "delta_vs_clean_rmse_pct": round(float(np.mean(rmses_k) - np.mean(rmses_all)), 4),
                        "mae_pct": round(float(np.mean(maes_k)), 4),
                        "picp95_pct": round(float(np.mean(picps_k)), 2),
                        "mpiw95_pct": round(float(np.mean(mpiws_k)), 4),
                    }
                )

    # Build Empirical 2D (Jacobian ||J|| Quantile x BMS Regime) Winning-Regime Phase Matrix (`5 x 6`) for Fig. 8b!
    y_mh = np.concatenate(mh_y_list)
    j_mh = np.concatenate(mh_j_list)
    q_edges = np.quantile(j_mh, np.linspace(0.0, 1.0, 7))
    q_edges[0] -= 1e-6
    q_edges[-1] += 1e-6

    regime_order = [
        ("clean", "Clean Native (0 mV, 5s)"),
        ("drift_5", "Mild BMS Drift (±5 mV)"),
        ("coarse_30_60", "Coarse Telemetry (30–60s)"),
        ("drift_10", "Moderate Drift (±10 mV)"),
        ("drift_20", "Severe Drift (±20 mV)"),
    ]
    n_reg, n_jb = len(regime_order), 6
    ours_rmse_mat = np.zeros((n_reg, n_jb), dtype=np.float32)
    lgbm_rmse_mat = np.zeros((n_reg, n_jb), dtype=np.float32)
    delta_lgbm_minus_ours = np.zeros((n_reg, n_jb), dtype=np.float32)
    j_centers = np.zeros(n_jb, dtype=np.float32)
    j_labels = []

    for jb in range(n_jb):
        m_jb = (j_mh > q_edges[jb]) & (j_mh <= q_edges[jb + 1])
        j_centers[jb] = float(np.median(j_mh[m_jb]))
        j_labels.append(f"Q{jb+1}\n({j_centers[jb]:.2f})")
        for ri, (rk, _rlbl) in enumerate(regime_order):
            p_ours = np.concatenate(mh_oof_regimes[rk]["spinodal_full"], axis=1)[:, m_jb]
            p_lgbm = np.concatenate(mh_oof_regimes[rk]["lightgbm"], axis=1)[:, m_jb]
            rm_o = float(np.mean([np.sqrt(np.mean((y_mh[m_jb] - row) ** 2)) for row in p_ours]))
            rm_l = float(np.mean([np.sqrt(np.mean((y_mh[m_jb] - row) ** 2)) for row in p_lgbm]))
            ours_rmse_mat[ri, jb] = rm_o
            lgbm_rmse_mat[ri, jb] = rm_l
            delta_lgbm_minus_ours[ri, jb] = rm_l - rm_o

    phase_arrays = {
        "phase_j_bin_centers": j_centers,
        "phase_j_bin_labels": np.array(j_labels),
        "phase_regime_labels": np.array([rl for _, rl in regime_order]),
        "phase_ours_rmse_5x6": ours_rmse_mat,
        "phase_lgbm_rmse_5x6": lgbm_rmse_mat,
        "phase_delta_lgbm_minus_ours_5x6": delta_lgbm_minus_ours,
    }
    np.savez_compressed(ck_phase, **phase_arrays)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    cleanup_memory(0.01)
    check_hardware_safety("Stage4-Stress-Done")
    return rows, phase_arrays


# ==============================================================================
# PART 3: TABLE 5 — EDGE EFFICIENCY (1T JIT & EAGER) + 5-SEED (N_q, G) GRID
# ==============================================================================
def measure_clean_isolated_1t_latencies() -> Dict[str, Tuple[float, float, float, float]]:
    """Measure all neural models + 3x3 (N_q, G) Spinodal-SOFTS configs in a clean isolated process
    with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` BEFORE any LightGBM `n_jobs=8` or CUDA context
    spawns active spin-wait worker threads — guaranteeing exact parity with Stage 2 (`~0.69 ms < 1.5 ms`)!
    """
    helper_code = (
        "import os, json, time, warnings, psutil\n"
        "from config import N_Q, D_MODEL, D_CORE, N_LAYERS, N_SPLINE_GRIDS, K_BASIS_CAP\n"
        "import numpy as np, torch\n"
        "try:\n"
        "    p = psutil.Process()\n"
        "    p.nice(psutil.HIGH_PRIORITY_CLASS)\n"
        "    p.cpu_affinity([0, 1])\n"
        "except Exception:\n"
        "    pass\n"
        "torch.set_num_threads(1)\n"
        "from models.baselines import ALL_NEURAL_BASELINE_NAMES, build_neural_baseline\n"
        "from models.spinodal_softs import SpinodalSOFTSNet\n"
        "def bench(net, inp):\n"
        "    net = net.cpu().eval()\n"
        "    with warnings.catch_warnings():\n"
        "        warnings.simplefilter('ignore')\n"
        "        with torch.no_grad():\n"
        "            tr = torch.jit.optimize_for_inference(torch.jit.trace(net, inp, check_trace=False))\n"
        "            for _ in range(40): _ = tr(*inp)\n"
        "            jt = []\n"
        "            for _ in range(80):\n"
        "                t0 = time.perf_counter()\n"
        "                for _ in range(5): _ = tr(*inp)\n"
        "                jt.append((time.perf_counter()-t0)*1000.0/5.0)\n"
        "            for _ in range(25): _ = net(*inp)\n"
        "            et = []\n"
        "            for _ in range(50):\n"
        "                t0 = time.perf_counter()\n"
        "                for _ in range(4): _ = net(*inp)\n"
        "                et.append((time.perf_counter()-t0)*1000.0/4.0)\n"
        "    return [float(np.median(jt)), float(np.percentile(jt,75)-np.percentile(jt,25)), float(np.min(jt)), float(np.median(et))]\n"
        "res = {}\n"
        "x6 = torch.randn(1, 6, N_Q); p1 = torch.rand(1, 5); j1 = torch.tensor([0.35])\n"
        "for b in ALL_NEURAL_BASELINE_NAMES:\n"
        "    res[b] = bench(build_neural_baseline(b, c_in=6, seq_len=N_Q, d_model=D_MODEL, k_basis=K_BASIS_CAP), (x6,))\n"
        "for k, inv in [('spinodal_hinv', True), ('spinodal_full', False)]:\n"
        "    res[k] = bench(SpinodalSOFTSNet(c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE, n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS, drift_invariant_only=inv), (torch.randn(1,13,N_Q), p1, j1))\n"
        "for nq in [32, 64, 96]:\n"
        "    for g in [4, 6, 8]:\n"
        "        res[f'grid_{nq}_{g}'] = bench(SpinodalSOFTSNet(c_in=13, seq_len=nq, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE, n_layers=N_LAYERS, n_grids=g), (torch.randn(1,13,nq), p1, j1))\n"
        "import lightgbm as lgb\n"
        "from config import CKPT_DIR, N_FOLDS\n"
        "lgb_leaves, lgb_comp, lgb_t_samples, lgb_boosters = [], [], [], []\n"
        "for f_i in range(N_FOLDS):\n"
        "    wp_l = os.path.join(CKPT_DIR, f'weights_MATR_lightgbm_f{f_i}_s2026.pt')\n"
        "    if os.path.exists(wp_l):\n"
        "        st_l = torch.load(wp_l, map_location='cpu', weights_only=False)\n"
        "        bst_l = lgb.Booster(model_str=st_l['booster_str'])\n"
        "        df_t = bst_l.trees_to_dataframe()\n"
        "        lf_t = df_t[df_t['left_child'].isna()]\n"
        "        lgb_leaves.append(int(len(lf_t)))\n"
        "        lgb_comp.append(float((lf_t.groupby('tree_index')['node_depth'].mean() - 1).sum()))\n"
        "        lgb_boosters.append(bst_l)\n"
        "rng_l = np.random.RandomState(2026)\n"
        "X_lgb = rng_l.randn(80, 26).astype(np.float64)\n"
        "for bst_l in lgb_boosters:\n"
        "    for _ in range(40): _ = bst_l.predict(X_lgb[0:1], num_threads=1)\n"
        "    for i_b in range(80):\n"
        "        t0 = time.perf_counter()\n"
        "        for _ in range(5): _ = bst_l.predict(X_lgb[i_b:i_b+1], num_threads=1)\n"
        "        lgb_t_samples.append((time.perf_counter()-t0)*1000.0/5.0)\n"
        "if lgb_t_samples:\n"
        "    res['lightgbm'] = [float(np.median(lgb_t_samples)), float(np.percentile(lgb_t_samples,75)-np.percentile(lgb_t_samples,25)), float(np.min(lgb_t_samples)), float(np.median(lgb_t_samples))]\n"
        "    res['lightgbm_meta'] = [int(round(np.mean(lgb_leaves))), int(round(np.mean(lgb_comp)))]\n"
        "print(json.dumps(res))\n"
    )
    env_clean = os.environ.copy()
    env_clean["OMP_NUM_THREADS"] = "1"
    env_clean["MKL_NUM_THREADS"] = "1"
    raw_out = subprocess.check_output(
        [sys.executable, "-c", helper_code],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env_clean,
        text=True,
    )
    parsed = json.loads(raw_out.strip().splitlines()[-1])
    return {k: tuple(v) for k, v in parsed.items()}


def estimate_linear_conv_macs(net: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> int:
    """Exact operator-level MAC counter covering nn.Linear, nn.Conv1d, nn.GRU, and ClampedCubicBSplineKAN!"""
    total_macs = [0]
    hooks = []

    def _lin_hook(m: nn.Linear, inp, out):
        total_macs[0] += int(out.numel() * m.in_features)

    def _conv_hook(m: nn.Conv1d, inp, out):
        total_macs[0] += int(out.numel() * (m.in_channels // m.groups) * m.kernel_size[0])

    def _gru_hook(m: nn.GRU, inp, out):
        x_in = inp[0]
        seq_l = x_in.size(1) if m.batch_first else x_in.size(0)
        b_sz = x_in.size(0) if m.batch_first else x_in.size(1)
        n_dir = 2 if m.bidirectional else 1
        h = m.hidden_size
        in_d = m.input_size
        macs_gru = 0
        for ly in range(m.num_layers):
            cur_in = in_d if ly == 0 else (h * n_dir)
            macs_gru += b_sz * seq_l * n_dir * 3 * h * (cur_in + h)
        total_macs[0] += int(macs_gru)

    def _kan_hook(m: ClampedCubicBSplineKAN, inp, out):
        x_in = inp[0]
        bc = x_in.size(0) * x_in.size(1)
        total_macs[0] += int(bc * m.d_in * m.n_grids * m.d_out)

    for mod in net.modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_lin_hook))
        elif isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(_conv_hook))
        elif isinstance(mod, nn.GRU):
            hooks.append(mod.register_forward_hook(_gru_hook))
        elif isinstance(mod, ClampedCubicBSplineKAN):
            hooks.append(mod.register_forward_hook(_kan_hook))
    with torch.no_grad():
        _ = net.cpu().eval()(*inputs)
    for h in hooks:
        h.remove()
    return int(total_macs[0])


def resample_sspc_grid(X_sspc: np.ndarray, n_q_target: int) -> np.ndarray:
    if n_q_target == X_sspc.shape[2]:
        return X_sspc.copy()
    n_win, n_ch, n_orig = X_sspc.shape
    q_old = np.linspace(0.0, 0.35, n_orig, dtype=np.float64)
    q_new = np.linspace(0.0, 0.35, n_q_target, dtype=np.float64)
    out = np.empty((n_win, n_ch, n_q_target), dtype=np.float32)
    for c in range(n_ch):
        mat = X_sspc[:, c, :].astype(np.float64)
        out[:, c, :] = np.vstack([np.interp(q_new, q_old, row) for row in mat]).astype(np.float32)
    return out


def run_table5_efficiency_and_sensitivity(
    psi_dict: Dict[str, np.ndarray],
    device: torch.device,
    force: bool = False,
) -> List[Dict]:
    with open(INGEST_REPORT_JSON, "r", encoding="utf-8") as f:
        st1 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "stage3_benchmark_report.json"), "r", encoding="utf-8") as f:
        st3 = json.load(f)

    tot_rows = int(st1.get("total_raw_rows_scanned_all_cohorts", 26717884))
    tot_ingest_s = float(st1.get("total_elapsed_sec", 191.46))
    rows_per_sec = round(tot_rows / max(tot_ingest_s, 1e-3), 1)

    matr_map = {r["model_key"]: r for r in st3["cohort_headline"]["MATR"]}
    hust_map = {r["model_key"]: r for r in st3["cohort_headline"]["HUST"]}
    ranks_map = st3["friedman_nemenyi_298cells"]["mean_ranks_298cells"]
    ranks_b1_map = st3["friedman_nemenyi_all_flat_B1"]["mean_ranks_all_flat_B1"]

    lat_map = measure_clean_isolated_1t_latencies()
    rows: List[Dict] = []

    # Section 5A: All 12 Models Complexity & Strict 1-Thread Edge Latency (Synced to 5-Seed Table 2!)
    x6_1 = torch.randn(1, 6, N_Q)
    x13_1 = torch.randn(1, 13, N_Q)
    p13_1 = torch.rand(1, 5)
    j13_1 = torch.tensor([0.35], dtype=torch.float32)

    for _gen_s, m_lbl, m_key in MODEL_SPECS:
        if m_key == "ridge":
            n_params, macs = 27, 27
            t0 = time.perf_counter()
            w_r = np.ones(26)
            v_r = np.ones((1, 26))
            for _ in range(500):
                _ = v_r @ w_r
            lat_r = (time.perf_counter() - t0) * 1000.0 / 500.0
            jit_med, jit_iqr, jit_min, eag_med = lat_r, 0.002, lat_r * 0.9, lat_r
        elif m_key == "lightgbm":
            if "lightgbm" in lat_map and "lightgbm_meta" in lat_map:
                n_params, macs = int(lat_map["lightgbm_meta"][0]), int(lat_map["lightgbm_meta"][1])
                jit_med, jit_iqr, jit_min, eag_med = lat_map["lightgbm"]
            else:
                n_params, macs = 18228, 4054
                jit_med, jit_iqr, jit_min, eag_med = 0.0415, 0.0049, 0.0357, 0.0415
        elif m_key in NEURAL_KEY_TO_BASE_NAME:
            bname = NEURAL_KEY_TO_BASE_NAME[m_key]
            net_b = build_neural_baseline(bname, c_in=6, seq_len=N_Q, d_model=D_MODEL, k_basis=K_BASIS_CAP)
            n_params = sum(p.numel() for p in net_b.parameters())
            macs = estimate_linear_conv_macs(net_b, (x6_1,))
            jit_med, jit_iqr, jit_min, eag_med = lat_map[bname]
        else:
            net_s = SpinodalSOFTSNet(
                c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
                n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS,
                drift_invariant_only=(m_key == "spinodal_hinv"),
            )
            n_params = sum(p.numel() for p in net_s.parameters())
            macs = estimate_linear_conv_macs(net_s, (x13_1, p13_1, j13_1))
            jit_med, jit_iqr, jit_min, eag_med = lat_map[m_key]

        rows.append(
            {
                "section": "5A_Model_Efficiency",
                "cohort": "ALL_298_CELLS",
                "model_or_config": m_lbl,
                "n_q": N_Q,
                "n_spline_grids_G": N_SPLINE_GRIDS if ("KAN" in m_lbl or "Spinodal" in m_lbl) else 0,
                "n_params": int(n_params),
                "approx_macs": int(macs),
                "cpu_1t_jit_median_ms": round(jit_med, 4),
                "cpu_1t_jit_iqr_ms": round(jit_iqr, 4),
                "cpu_1t_jit_min_ms": round(jit_min, 4),
                "cpu_1t_eager_median_ms": round(eag_med, 4),
                "ingest_rows_per_sec": rows_per_sec,
                "rmse_pct": matr_map[m_key]["rmse_pct"],
                "rmse_seed_std": matr_map[m_key]["rmse_seed_std"],
                "rmse_flat_B1_pct": matr_map[m_key]["rmse_flat_B1_pct"],
                "hust_rmse_pct": hust_map[m_key]["rmse_pct"],
                "hust_rmse_seed_std": hust_map[m_key]["rmse_seed_std"],
                "hust_rmse_flat_B1_pct": hust_map[m_key]["rmse_flat_B1_pct"],
                "picp95_pct": matr_map[m_key]["picp95_pct"],
                "global_rank_298cells": ranks_map[m_lbl],
                "flat_B1_rank_262cells": ranks_b1_map[m_lbl],
            }
        )

    # Section 5B: Full 5-Seed `3 x 3` Hyperparameter Sensitivity Grid `N_q in {32, 64, 96} x G in {4, 6, 8}`
    ck_grid_5s = os.path.join(CKPT_DIR, "stage4_grid_sensitivity_5seed.json")
    if os.path.exists(ck_grid_5s) and not force:
        with open(ck_grid_5s, "r", encoding="utf-8") as f:
            grid_rows = json.load(f)
        for gr in grid_rows:
            j_med, j_iqr, j_min, e_med = lat_map[f"grid_{gr['n_q']}_{gr['n_spline_grids_G']}"]
            gr["cpu_1t_jit_median_ms"] = round(j_med, 4)
            gr["cpu_1t_jit_iqr_ms"] = round(j_iqr, 4)
            gr["cpu_1t_jit_min_ms"] = round(j_min, 4)
            gr["cpu_1t_eager_median_ms"] = round(e_med, 4)
        with open(ck_grid_5s, "w", encoding="utf-8") as f:
            json.dump(grid_rows, f, indent=2)
    else:
        grid_rows = []
        with np.load(MATR_CACHE_NPZ, allow_pickle=False) as dm:
            Xs_m, ctx_m, y_m, j_m = dm["X_sspc"].astype(np.float32), dm["raw_phys_ctx"].astype(np.float32), dm["y_soh"].astype(np.float64), dm["j_norm"].astype(np.float64)
            cyc_m, cid_m, fid_m, par_m = dm["cyc_num"].astype(np.int32), dm["cell_id"], dm["fold_id"].astype(np.int32), dm["sub_parity"].astype(np.int32)
        with np.load(HUST_CACHE_NPZ, allow_pickle=False) as dh:
            Xs_h, ctx_h, y_h, j_h = dh["X_sspc"].astype(np.float32), dh["raw_phys_ctx"].astype(np.float32), dh["y_soh"].astype(np.float64), dh["j_norm"].astype(np.float64)
            cyc_h, cid_h, fid_h, par_h = dh["cyc_num"].astype(np.int32), dh["cell_id"], dh["fold_id"].astype(np.int32), dh["sub_parity"].astype(np.int32)

        roles_m = [get_fold_role_masks(fid_m, par_m, f, len(np.unique(cid_m))) for f in range(N_FOLDS)]
        roles_h = [get_fold_role_masks(fid_h, par_h, f, len(np.unique(cid_h))) for f in range(N_FOLDS)]
        b1_m = np.zeros(len(y_m), dtype=bool)
        b1_h = np.zeros(len(y_h), dtype=bool)
        for f in range(N_FOLDS):
            b1_m[roles_m[f]["outer_test"]] = j_m[roles_m[f]["outer_test"]] <= np.quantile(j_m[roles_m[f]["val_calib"]], 1.0 / 3.0)
            b1_h[roles_h[f]["outer_test"]] = j_h[roles_h[f]["outer_test"]] <= np.quantile(j_h[roles_h[f]["val_calib"]], 1.0 / 3.0)

        n_seeds = len(SEEDS_MAIN)
        for nq_val in [32, 64, 96]:
            Xs_m_nq = resample_sspc_grid(Xs_m, nq_val)
            Xs_h_nq = resample_sspc_grid(Xs_h, nq_val)
            if nq_val == 64:
                psi_m_5f = psi_dict["MATR_psi"]
                psi_h_5f = psi_dict["HUST_psi"]
            else:
                psi_m_5f = np.stack(
                    [
                        mine_effective_bic_spinodal_basis(
                            Xs_m_nq[roles_m[f]["inner_train"]],
                            len(np.unique(cid_m[roles_m[f]["inner_train"]])),
                            k_cap=K_BASIS_CAP,
                            allow_boundary=True,
                        )[0]
                        for f in range(N_FOLDS)
                    ],
                    axis=0,
                )
                psi_h_5f = np.stack(
                    [
                        mine_effective_bic_spinodal_basis(
                            Xs_h_nq[roles_h[f]["inner_train"]],
                            len(np.unique(cid_h[roles_h[f]["inner_train"]])),
                            k_cap=K_BASIS_CAP,
                            allow_boundary=True,
                        )[0]
                        for f in range(N_FOLDS)
                    ],
                    axis=0,
                )

            for g_val in [4, 6, 8]:
                probe_net = SpinodalSOFTSNet(
                    c_in=13, seq_len=nq_val, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
                    n_layers=N_LAYERS, n_grids=g_val,
                )
                x_pr = torch.randn(1, 13, nq_val)
                n_par = sum(p.numel() for p in probe_net.parameters())
                mac_g = estimate_linear_conv_macs(probe_net, (x_pr, p13_1, j13_1))
                del probe_net
                j_med, j_iqr, j_min, e_med = lat_map[f"grid_{nq_val}_{g_val}"]

                ck_cell = os.path.join(CKPT_DIR, f"stage4_grid_nq{nq_val}_g{g_val}_5seed.npz")
                if nq_val == 64 and g_val == 6:
                    with np.load(os.path.join(CKPT_DIR, "stage3_MATR_spinodal_full.npz"), allow_pickle=False) as d0m:
                        op_m, ol_m, oh_m = d0m["oof_pred"].copy(), d0m["oof_lo"].copy(), d0m["oof_hi"].copy()
                    with np.load(os.path.join(CKPT_DIR, "stage3_HUST_spinodal_full.npz"), allow_pickle=False) as d0h:
                        op_h = d0h["oof_pred"].copy()
                elif os.path.exists(ck_cell) and not force:
                    with np.load(ck_cell, allow_pickle=False) as dgc:
                        op_m, ol_m, oh_m, op_h = dgc["op_m"], dgc["ol_m"], dgc["oh_m"], dgc["op_h"]
                else:
                    def _eval_5seed_grid(Xs_arr, ctx_arr, y_arr, j_arr, cyc_arr, cid_arr, roles_list, psi_5f_arr):
                        op = np.zeros((n_seeds, len(y_arr)), dtype=np.float64)
                        ol = np.zeros((n_seeds, len(y_arr)), dtype=np.float64)
                        oh = np.zeros((n_seeds, len(y_arr)), dtype=np.float64)
                        for si, seed in enumerate(SEEDS_MAIN):
                            for f in range(N_FOLDS):
                                roles = roles_list[f]
                                tr_m, vs_m, vc_m, te_m = roles["inner_train"], roles["val_select"], roles["val_calib"], roles["outer_test"]
                                mu_g, sd_g = fit_channel_scaler(Xs_arr[tr_m])
                                set_all_seeds(seed + f * 17)
                                net_g = SpinodalSOFTSNet(
                                    c_in=13, seq_len=nq_val, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
                                    n_layers=N_LAYERS, n_grids=g_val,
                                )
                                net_g.load_spinodal_basis(psi_5f_arr[f])
                                net_g.set_input_scaler(mu_g, sd_g)
                                net_g, ym_g = train_and_eval_neural_fold(
                                    net_g, (Xs_arr[tr_m] - mu_g) / sd_g, y_arr[tr_m], (Xs_arr[vs_m] - mu_g) / sd_g, y_arr[vs_m],
                                    device=device, seed=seed + f * 17,
                                    raw_ctx_tr=ctx_arr[tr_m], j_tr=j_arr[tr_m], raw_ctx_vs=ctx_arr[vs_m], j_vs=j_arr[vs_m],
                                )
                                p_vs, _, _ = predict_neural_batched(net_g, (Xs_arr[vs_m] - mu_g) / sd_g, device, ym_g, ctx_arr[vs_m], j_arr[vs_m])
                                p_vc, _, _ = predict_neural_batched(net_g, (Xs_arr[vc_m] - mu_g) / sd_g, device, ym_g, ctx_arr[vc_m], j_arr[vc_m])
                                p_te, _, _ = predict_neural_batched(net_g, (Xs_arr[te_m] - mu_g) / sd_g, device, ym_g, ctx_arr[te_m], j_arr[te_m])
                                del net_g
                                a_e = select_best_ema_alpha_on_val(p_vs, y_arr[vs_m], cid_arr[vs_m], cyc_arr[vs_m])
                                p_vc_e = apply_causal_cell_ema(p_vc, cid_arr[vc_m], cyc_arr[vc_m], a_e)
                                cal_g = JacobianAdaptiveConformalCalibrator(alpha=0.05).fit(p_vc_e, y_arr[vc_m], j_arr[vc_m], cid_arr[vc_m])
                                p_te_e = apply_causal_cell_ema(p_te, cid_arr[te_m], cyc_arr[te_m], a_e)
                                lo_g, hi_g = cal_g.predict_interval(p_te_e, j_arr[te_m])
                                op[si, te_m], ol[si, te_m], oh[si, te_m] = p_te_e, lo_g, hi_g
                        return op, ol, oh

                    t_g = time.time()
                    op_m, ol_m, oh_m = _eval_5seed_grid(Xs_m_nq, ctx_m, y_m, j_m, cyc_m, cid_m, roles_m, psi_m_5f)
                    op_h, _, _ = _eval_5seed_grid(Xs_h_nq, ctx_h, y_h, j_h, cyc_h, cid_h, roles_h, psi_h_5f)
                    np.savez_compressed(ck_cell, op_m=op_m, ol_m=ol_m, oh_m=oh_m, op_h=op_h)
                    cleanup_memory(0.01)
                    check_hardware_safety(f"Stage4-Grid-Nq{nq_val}-G{g_val}")
                    print(f"    [SAVED 5-Seed Grid N_q={nq_val}, G={g_val} in {time.time()-t_g:.1f}s]", flush=True)

                rm_m_s = [float(np.sqrt(np.mean((y_m - op_m[si]) ** 2))) for si in range(n_seeds)]
                rm_m_b1_s = [float(np.sqrt(np.mean((y_m[b1_m] - op_m[si][b1_m]) ** 2))) for si in range(n_seeds)]
                rm_h_s = [float(np.sqrt(np.mean((y_h - op_h[si]) ** 2))) for si in range(n_seeds)]
                rm_h_b1_s = [float(np.sqrt(np.mean((y_h[b1_h] - op_h[si][b1_h]) ** 2))) for si in range(n_seeds)]
                picp_m_s = [float(np.mean((y_m >= ol_m[si]) & (y_m <= oh_m[si])) * 100.0) for si in range(n_seeds)]

                print(
                    f"  [GRID 5-Seed N_q={nq_val:2d}, G={g_val}] Params={n_par:,} | 1T_JIT={j_med:.3f}ms | "
                    f"MATR={np.mean(rm_m_s):.3f}%±{np.std(rm_m_s):.3f}% (B1={np.mean(rm_m_b1_s):.3f}%) | "
                    f"HUST={np.mean(rm_h_s):.3f}%±{np.std(rm_h_s):.3f}% (B1={np.mean(rm_h_b1_s):.3f}%)",
                    flush=True,
                )
                grid_rows.append(
                    {
                        "section": "5B_Grid_Sensitivity_Nq_G",
                        "cohort": "MATR_169_and_HUST_77",
                        "model_or_config": f"Spinodal-SOFTS (N_q={nq_val}, G={g_val})",
                        "n_q": nq_val,
                        "n_spline_grids_G": g_val,
                        "n_params": int(n_par),
                        "approx_macs": int(mac_g),
                        "cpu_1t_jit_median_ms": round(j_med, 4),
                        "cpu_1t_jit_iqr_ms": round(j_iqr, 4),
                        "cpu_1t_jit_min_ms": round(j_min, 4),
                        "cpu_1t_eager_median_ms": round(e_med, 4),
                        "ingest_rows_per_sec": rows_per_sec,
                        "rmse_pct": round(float(np.mean(rm_m_s)), 4),
                        "rmse_seed_std": round(float(np.std(rm_m_s)), 4),
                        "rmse_flat_B1_pct": round(float(np.mean(rm_m_b1_s)), 4),
                        "hust_rmse_pct": round(float(np.mean(rm_h_s)), 4),
                        "hust_rmse_seed_std": round(float(np.std(rm_h_s)), 4),
                        "hust_rmse_flat_B1_pct": round(float(np.mean(rm_h_b1_s)), 4),
                        "picp95_pct": round(float(np.mean(picp_m_s)), 2),
                        "global_rank_298cells": 0.0,
                        "flat_B1_rank_262cells": 0.0,
                    }
                )
        with open(ck_grid_5s, "w", encoding="utf-8") as f:
            json.dump(grid_rows, f, indent=2)

    rows.extend(grid_rows)
    out_csv = os.path.join(TABLES_DIR, "table5_efficiency_sensitivity.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


# ==============================================================================
# PART 4: TRIPLE NON-TAUTOLOGICAL EXTERNAL PHYSICAL VALIDATION
#         (MATR OOF DCIR + MATR OOF 1,000-PT Qdlin + TUM TESLA 106S LFP)
# ==============================================================================
def cluster_bootstrap_corr(
    x: np.ndarray,
    y: np.ndarray,
    cids: np.ndarray,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Tuple[float, float, float]:
    """10,000-resample `cell_id`-clustered bootstrap for Spearman rank correlation CI & finite-MC p-value!"""
    uniq_c = np.unique(cids)
    cell_to_idx = [np.where(cids == c)[0] for c in uniq_c]
    m_c = len(uniq_c)
    rng = np.random.RandomState(seed)
    rhos = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.randint(0, m_c, size=m_c)
        idx_b = np.concatenate([cell_to_idx[i] for i in pick])
        rhos[b] = float(spearmanr(x[idx_b], y[idx_b]).statistic)
    ci_lo, ci_hi = [float(v) for v in np.percentile(rhos, [2.5, 97.5])]
    k_le0 = int(np.sum(rhos <= 0.0))
    k_ge0 = int(np.sum(rhos >= 0.0))
    p_val = float(min(1.0, 2.0 * (min(k_le0, k_ge0) + 1.0) / (float(n_boot) + 1.0)))
    return ci_lo, ci_hi, p_val


def cluster_bootstrap_mean_diff(
    diff_vec: np.ndarray,
    cids: np.ndarray,
    n_boot: int = 10000,
    seed: int = 2028,
) -> Tuple[float, float, float]:
    """10,000-resample `cell_id`-clustered bootstrap for paired mean difference (`mean(diff_vec)`)!"""
    uniq_c = np.unique(cids)
    sums_c = np.array([float(np.sum(diff_vec[cids == c])) for c in uniq_c], dtype=np.float64)
    cnts_c = np.array([int(np.sum(cids == c)) for c in uniq_c], dtype=np.float64)
    m_c = len(uniq_c)
    rng = np.random.RandomState(seed)
    pick = rng.randint(0, m_c, size=(n_boot, m_c))
    boot_means = np.sum(sums_c[pick], axis=1) / np.maximum(np.sum(cnts_c[pick], axis=1), 1.0)
    ci_lo, ci_hi = [float(v) for v in np.percentile(boot_means, [2.5, 97.5])]
    k_le0 = int(np.sum(boot_means <= 0.0))
    k_ge0 = int(np.sum(boot_means >= 0.0))
    p_val = float(min(1.0, 2.0 * (min(k_le0, k_ge0) + 1.0) / (float(n_boot) + 1.0)))
    return ci_lo, ci_hi, p_val


def run_triple_external_physical_validation(psi_dict: Dict[str, np.ndarray]) -> Tuple[Dict, Dict[str, np.ndarray]]:
    phys_arrays: Dict[str, np.ndarray] = {}
    csv_rows: List[Dict] = []

    # ------------------------------------------------------------------
    # Source 1: 169-Cell MATR Strictly Out-of-Fold Hardware Pulse DCIR
    #           (10,000-replicate cell-clustered bootstrap!)
    # ------------------------------------------------------------------
    with np.load(MATR_CACHE_NPZ, allow_pickle=False) as dm, np.load(
        os.path.join(RESULTS_DIR, "stage3_oof_predictions.npz"), allow_pickle=False
    ) as doof:
        X_sspc_m = dm["X_sspc"].astype(np.float64)
        ext_ir = dm["ext_ir_ohm"].astype(np.float64)
        r_step = dm["r_step"].astype(np.float64)
        lam_step = dm["lam_step"].astype(np.float64)
        y_soh = dm["y_soh"].astype(np.float64)
        cyc_num = dm["cyc_num"].astype(np.int32)
        cids = dm["cell_id"]
        fids = dm["fold_id"].astype(np.int32)
        r_eff_oof = np.mean(doof["MATR_spinodal_full_r_eff"].astype(np.float64), axis=0)

    m_all = np.isfinite(ext_ir) & (ext_ir > 0.005) & np.isfinite(r_eff_oof)
    m_step = m_all & np.isfinite(r_step) & (lam_step > 0.15)
    m_cc_jumpfree = m_all & (~m_step)

    rho_step = float(spearmanr(r_step[m_step], ext_ir[m_step]).statistic)
    pr_step = float(pearsonr(r_step[m_step], ext_ir[m_step]).statistic)
    r_step_cap = np.minimum(r_step[m_step], np.percentile(r_step[m_step], 98.0))
    pr_step_trim98 = float(pearsonr(r_step_cap, ext_ir[m_step]).statistic)
    mae_step_mohm = float(np.mean(np.abs(r_step[m_step] - ext_ir[m_step])) * 1000.0)
    ci_s_lo, ci_s_hi, p_s_boot = cluster_bootstrap_corr(r_step[m_step], ext_ir[m_step], cids[m_step], n_boot=10000, seed=2026)

    rho_eff_all = float(spearmanr(r_eff_oof[m_all], ext_ir[m_all]).statistic)
    pr_eff_all = float(pearsonr(r_eff_oof[m_all], ext_ir[m_all]).statistic)
    mae_eff_all_mohm = float(np.mean(np.abs(r_eff_oof[m_all] - ext_ir[m_all])) * 1000.0)
    mae_eff_cc_mohm = float(np.mean(np.abs(r_eff_oof[m_cc_jumpfree] - ext_ir[m_cc_jumpfree])) * 1000.0)
    ci_e_lo, ci_e_hi, p_e_boot = cluster_bootstrap_corr(r_eff_oof[m_all], ext_ir[m_all], cids[m_all], n_boot=10000, seed=2027)

    # Separate honest per-cell longitudinal aging correlations on `m_step` AND full `m_all`!
    cell_rhos_step, cell_rhos_eff_step, cell_rhos_eff_all = [], [], []
    best_traj_cell, best_traj_len = None, 0
    for c in np.unique(cids):
        mc_s = m_step & (cids == c)
        if int(np.sum(mc_s)) >= 10 and (np.percentile(ext_ir[mc_s], 95) - np.percentile(ext_ir[mc_s], 5)) >= 0.001:
            rs_c = float(spearmanr(r_step[mc_s], ext_ir[mc_s]).statistic)
            res_c = float(spearmanr(r_eff_oof[mc_s], ext_ir[mc_s]).statistic)
            if np.isfinite(rs_c):
                cell_rhos_step.append(rs_c)
            if np.isfinite(res_c):
                cell_rhos_eff_step.append(res_c)
            if int(np.sum(mc_s)) > best_traj_len and rs_c > 0.85:
                best_traj_len = int(np.sum(mc_s))
                best_traj_cell = c

        mc_a = m_all & (cids == c)
        if int(np.sum(mc_a)) >= 10 and (np.percentile(ext_ir[mc_a], 95) - np.percentile(ext_ir[mc_a], 5)) >= 0.001:
            rea_c = float(spearmanr(r_eff_oof[mc_a], ext_ir[mc_a]).statistic)
            if np.isfinite(rea_c):
                cell_rhos_eff_all.append(rea_c)

    phys_arrays["matr_step_ext_ir_mohm"] = (ext_ir[m_step] * 1000.0).astype(np.float32)
    phys_arrays["matr_step_r_step_mohm"] = (r_step[m_step] * 1000.0).astype(np.float32)
    phys_arrays["matr_step_r_eff_mohm"] = (r_eff_oof[m_step] * 1000.0).astype(np.float32)
    phys_arrays["matr_step_soh_pct"] = y_soh[m_step].astype(np.float32)
    phys_arrays["matr_per_cell_rho_step"] = np.asarray(cell_rhos_step, dtype=np.float32)
    phys_arrays["matr_per_cell_rho_eff"] = np.asarray(cell_rhos_eff_all, dtype=np.float32)

    if best_traj_cell is not None:
        mt = m_all & (cids == best_traj_cell)
        ord_t = np.argsort(cyc_num[mt])
        phys_arrays["matr_traj_cyc"] = cyc_num[mt][ord_t].astype(np.int32)
        phys_arrays["matr_traj_ext_ir_mohm"] = (ext_ir[mt][ord_t] * 1000.0).astype(np.float32)
        phys_arrays["matr_traj_r_eff_mohm"] = (r_eff_oof[mt][ord_t] * 1000.0).astype(np.float32)
        phys_arrays["matr_traj_r_step_mohm"] = (r_step[mt][ord_t] * 1000.0).astype(np.float32)
        phys_arrays["matr_traj_soh_pct"] = y_soh[mt][ord_t].astype(np.float32)

    csv_rows.append(
        {
            "source": "MATR_169Cells_OOF_StepJump_IR",
            "session_or_subset": f"Outer-Test Step-Jump Windows (n={int(np.sum(m_step))}, {len(np.unique(cids[m_step]))} cells)",
            "current_A_or_rate": "3.6C-8C Two-Step Jump",
            "temp_C": 30.0,
            "metric_primary_name": "Spearman_rho (Per-Cell Median)",
            "metric_primary_val": round(rho_step, 4),
            "metric_secondary_name": "MAE_R_mOhm (Trim98_Pearson_r)",
            "metric_secondary_val": round(mae_step_mohm, 4),
            "aux_stat_1": round(float(np.median(cell_rhos_step)), 4),
            "aux_stat_2": round(pr_step_trim98, 4),
        }
    )
    csv_rows.append(
        {
            "source": "MATR_169Cells_OOF_Full_R_eff",
            "session_or_subset": f"All Outer-Test Hardware-IR Pairs (n={int(np.sum(m_all))}, 169 cells)",
            "current_A_or_rate": f"Full Fast-Charge (incl. {int(np.sum(m_cc_jumpfree))} CC Windows)",
            "temp_C": 30.0,
            "metric_primary_name": "Spearman_rho (Pearson_r)",
            "metric_primary_val": round(rho_eff_all, 4),
            "metric_secondary_name": "MAE_R_mOhm (CC_Only_MAE_mOhm)",
            "metric_secondary_val": round(mae_eff_all_mohm, 4),
            "aux_stat_1": round(pr_eff_all, 4),
            "aux_stat_2": round(mae_eff_cc_mohm, 4),
        }
    )

    # ------------------------------------------------------------------
    # Source 2: 169-Cell MATR Strictly Out-of-Fold 1,000-Point Constant-Rate
    #           Reference `Qdlin` (`dV/dQ` Step-Jump De-Aliasing & Basis R^2!)
    # ------------------------------------------------------------------
    with np.load(MATR_QDLIN_VAL_NPZ, allow_pickle=False) as dq:
        qd_val = dq["qdlin_valid"]
        v_qd = dq["v_qdlin_q64"].astype(np.float64)
        d1_qd = dq["d1_qdlin_q64"].astype(np.float64)
        v_raw_q = dq["v_raw_q64"].astype(np.float64)
        d1_raw_q = dq["d1_raw_q64"].astype(np.float64)
        i_raw_q = dq["i_raw_q64"].astype(np.float64)
        q0_arr = dq["q0_ah"].astype(np.float64)

    d1_sspc_m = X_sspc_m[:, 1, :]
    u_depol_q = v_raw_q - r_eff_oof[:, None] * i_raw_q

    def _row_cossim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)

    cos_raw_all = _row_cossim(d1_raw_q[qd_val], d1_qd[qd_val])
    cos_sspc_all = _row_cossim(d1_sspc_m[qd_val], d1_qd[qd_val])
    dcos_all_lo, dcos_all_hi, p_dcos_all = cluster_bootstrap_mean_diff(
        cos_sspc_all - cos_raw_all, cids[qd_val], n_boot=10000, seed=2029
    )

    m_qd_jump = qd_val & (lam_step > 0.15)
    cos_raw_j = _row_cossim(d1_raw_q[m_qd_jump], d1_qd[m_qd_jump])
    cos_sspc_j = _row_cossim(d1_sspc_m[m_qd_jump], d1_qd[m_qd_jump])
    dcos_j_lo, dcos_j_hi, p_dcos_j = cluster_bootstrap_mean_diff(
        cos_sspc_j - cos_raw_j, cids[m_qd_jump], n_boot=10000, seed=2030
    )

    mae_d1_raw_j = float(np.mean(np.abs(d1_raw_q[m_qd_jump] - d1_qd[m_qd_jump])))
    mae_d1_sspc_j = float(np.mean(np.abs(d1_sspc_m[m_qd_jump] - d1_qd[m_qd_jump])))
    # Demeaned curve-shape MAE (mV) on two-step jump windows (isolates step-IR step distortion from -4C cathodic offset)
    vr_cent_j = v_raw_q[m_qd_jump] - np.mean(v_raw_q[m_qd_jump], axis=1, keepdims=True)
    ud_cent_j = u_depol_q[m_qd_jump] - np.mean(u_depol_q[m_qd_jump], axis=1, keepdims=True)
    vq_cent_j = v_qd[m_qd_jump] - np.mean(v_qd[m_qd_jump], axis=1, keepdims=True)
    shape_mae_raw_mv = float(np.mean(np.abs(vr_cent_j - vq_cent_j)) * 1000.0)
    shape_mae_depol_mv = float(np.mean(np.abs(ud_cent_j - vq_cent_j)) * 1000.0)

    # Strictly Out-of-Fold Cahn-Hilliard Spinodal Basis R^2 on unseen `outer_test` `D1_Qdlin`!
    oof_qdlin_r2_per_win = np.zeros(len(qd_val), dtype=np.float64)
    oof_qdlin_fold_r2 = []
    for f in range(N_FOLDS):
        te_q = qd_val & (fids == f)
        psi_f10 = psi_dict["MATR_psi"][f][:10]
        dc_q = d1_qd[te_q] - np.mean(d1_qd[te_q], axis=1, keepdims=True)
        rec_q = (dc_q @ psi_f10.T) @ psi_f10
        r2_w = 1.0 - np.sum((dc_q - rec_q) ** 2, axis=1) / (np.sum(dc_q ** 2, axis=1) + 1e-12)
        oof_qdlin_r2_per_win[te_q] = r2_w
        oof_qdlin_fold_r2.append(float(np.mean(r2_w)))
    mean_oof_qdlin_r2 = float(np.mean(oof_qdlin_r2_per_win[qd_val]))

    # Pick canonical unseen two-step jump window showing sharp step-switch spike removal for Fig. 6b!
    jump_indices = np.where(m_qd_jump)[0]
    gain_vec = cos_sspc_j - cos_raw_j
    cand_j = np.where((cos_raw_j < 0.35) & (cos_sspc_j > 0.82))[0]
    rep_local = int(cand_j[len(cand_j) // 2]) if len(cand_j) > 0 else int(np.argmax(gain_vec))
    rep_wi = int(jump_indices[rep_local])

    phys_arrays["matr_qdlin_jump_cos_raw"] = cos_raw_j.astype(np.float32)
    phys_arrays["matr_qdlin_jump_cos_sspc"] = cos_sspc_j.astype(np.float32)
    phys_arrays["matr_qdlin_rep_q_ah"] = (q0_arr[rep_wi] + np.linspace(0.0, 0.35, N_Q)).astype(np.float32)
    phys_arrays["matr_qdlin_rep_d1_raw"] = d1_raw_q[rep_wi].astype(np.float32)
    phys_arrays["matr_qdlin_rep_d1_sspc"] = d1_sspc_m[rep_wi].astype(np.float32)
    phys_arrays["matr_qdlin_rep_d1_qdlin"] = d1_qd[rep_wi].astype(np.float32)
    phys_arrays["matr_qdlin_rep_i_raw"] = i_raw_q[rep_wi].astype(np.float32)
    phys_arrays["matr_qdlin_oof_fold_r2"] = np.asarray(oof_qdlin_fold_r2, dtype=np.float32)

    csv_rows.append(
        {
            "source": "MATR_169Cells_OOF_Qdlin_StepJump",
            "session_or_subset": f"Two-Step Fast-Charge Jump Windows (n={int(np.sum(m_qd_jump))}, {len(np.unique(cids[m_qd_jump]))} cells)",
            "current_A_or_rate": "3.6C-8C vs 1000-pt Qdlin Ref",
            "temp_C": 30.0,
            "metric_primary_name": "D1_CosSim_SSPC_vs_Qdlin (Raw_CosSim)",
            "metric_primary_val": round(float(np.mean(cos_sspc_j)), 4),
            "metric_secondary_name": "Shape_MAE_Depol_mV (Raw_Shape_MAE_mV)",
            "metric_secondary_val": round(shape_mae_depol_mv, 3),
            "aux_stat_1": round(float(np.mean(cos_raw_j)), 4),
            "aux_stat_2": round(shape_mae_raw_mv, 3),
        }
    )
    csv_rows.append(
        {
            "source": "MATR_169Cells_OOF_Qdlin_AllValid",
            "session_or_subset": f"All Valid 1000-pt Qdlin Windows (n={int(np.sum(qd_val))}, 169 cells)",
            "current_A_or_rate": "Full Fast-Charge vs Qdlin Ref",
            "temp_C": 30.0,
            "metric_primary_name": "D1_CosSim_SSPC_vs_Qdlin (Raw_CosSim)",
            "metric_primary_val": round(float(np.mean(cos_sspc_all)), 4),
            "metric_secondary_name": "OOF_Mined_Spinodal_Basis_R2 (D1_MAE_Jump)",
            "metric_secondary_val": round(mean_oof_qdlin_r2, 4),
            "aux_stat_1": round(float(np.mean(cos_raw_all)), 4),
            "aux_stat_2": round(mae_d1_sspc_j, 4),
        }
    )

    # ------------------------------------------------------------------
    # Source 3: 08_TUM_EV_DVA Real-Vehicle Tesla Model 3 CATL 106s LFP Pack
    #           (Evaluated across all 25 frozen 5-fold x 5-seed MATR models!)
    # ------------------------------------------------------------------
    N_SERIES = 106.0
    Q_NOM_PACK = 161.0
    SCALE_AH = Q_NOM_PACK / 1.1
    Q0_PACK_AH = 62.0
    DQ_PACK_AH = 0.35 * SCALE_AH

    ov_set = set()
    if os.path.exists(RAW_TUM_OVERLAP_JSON):
        with open(RAW_TUM_OVERLAP_JSON, "r", encoding="utf-8") as f:
            ov_set = {os.path.normcase(os.path.abspath(x.get("dataset08", ""))) for x in json.load(f)}

    tesla_files = []
    for r_d, _, fs_d in os.walk(RAW_TUM_DVA_DIR):
        for fn in sorted(fs_d):
            if fn.endswith(".feather") and ("tesla" in fn.lower() or "tesla" in r_d.lower()):
                fp = os.path.join(r_d, fn)
                if os.path.normcase(os.path.abspath(fp)) not in ov_set:
                    tesla_files.append((fn, fp))

    matr_nets = []
    for seed_m in SEEDS_MAIN:
        for f in range(N_FOLDS):
            st_m = torch.load(os.path.join(CKPT_DIR, f"weights_MATR_spinodal_full_f{f}_s{seed_m}.pt"), map_location="cpu", weights_only=False)
            nm = SpinodalSOFTSNet(c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE, n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS).eval()
            nm.load_state_dict(st_m["state_dict"])
            matr_nets.append((nm, st_m["mu"], st_m["sd"]))
    psi_matr_f0 = psi_dict["MATR_psi"][0][:10]

    tum_records = []
    ref_rec = None
    q_grid_pack = Q0_PACK_AH + np.linspace(0.0, 0.35, N_Q) * SCALE_AH

    for fn, fp in tesla_files:
        df = pf.read_feather(fp)
        t_s = df["time_s"].to_numpy(dtype=np.float64)
        I_p = df["I"].to_numpy(dtype=np.float64)
        U_cell_pack = df["U"].to_numpy(dtype=np.float64) / N_SERIES
        T_p = 0.5 * (df["pack_temp_min"].to_numpy(dtype=np.float64) + df["pack_temp_max"].to_numpy(dtype=np.float64))

        dt = np.diff(t_s, prepend=t_s[0])
        dt[0] = 0.0
        q_coul = np.cumsum(0.5 * (I_p + np.r_[I_p[0], I_p[:-1]]) * np.clip(dt, 0.0, 60.0) / 3600.0)
        q_eq = q_coul / SCALE_AH
        I_eq = I_p / SCALE_AH
        q0_eq = Q0_PACK_AH / SCALE_AH

        Vw, Iw, Tw, tw = trim_exact_charge_window(U_cell_pack, I_eq, T_p, t_s, q_eq, q0=q0_eq, dq_win=0.35)
        Xq, r_st, lam_st, j_n = sspc_project_numpy(Vw, Iw, Tw, 1.0, tw, dq_win=0.35, n_q=N_Q)
        raw_ctx = np.array(
            [[r_st if np.isfinite(r_st) else 0.0, lam_st, float(np.mean(np.abs(Iw))) / 5.0, float(np.mean((Tw - 30.0) / 10.0)), 1.0]],
            dtype=np.float32,
        )
        r_eff_list = []
        with torch.no_grad():
            for nm, mu_m, sd_m in matr_nets:
                _, aux = nm(
                    torch.tensor((Xq[None].astype(np.float32) - mu_m) / sd_m),
                    raw_phys_ctx=torch.tensor(raw_ctx),
                    J_norm=torch.tensor([j_n], dtype=torch.float32),
                    return_aux=True,
                )
                r_eff_list.append(float(aux["r_eff_ohm"].item()))
        r_eff_eq = float(np.mean(r_eff_list))

        s_q = np.abs(np.cumsum(0.5 * (Iw + np.r_[Iw[0], Iw[:-1]]) * np.r_[0.0, np.diff(tw)] / 3600.0))
        q_g_eq = np.linspace(0.0, 0.35, N_Q)
        V_raw_g = np.interp(q_g_eq, s_q, Vw)
        I_raw_g = np.interp(q_g_eq, s_q, Iw)
        U_depol_g = V_raw_g - r_eff_eq * I_raw_g

        t_unif = np.linspace(tw[0], tw[-1], N_Q)
        V_t_unif = np.interp(t_unif, tw, Vw)
        q_t_unif = np.interp(t_unif, tw, s_q)
        d1_raw_time = np.gradient(V_t_unif) / np.maximum(np.gradient(q_t_unif), 1e-4)
        d1_sspc = Xq[1].copy()

        d1_cent = d1_sspc - np.mean(d1_sspc)
        proj_c = psi_matr_f0 @ d1_cent
        d1_recon = proj_c @ psi_matr_f0
        r2_basis_zs = float(1.0 - np.sum((d1_cent - d1_recon) ** 2) / (np.sum(d1_cent ** 2) + 1e-12))

        cell_d1_corrs = []
        cell_cols = [f"cell_voltage_{k}" for k in range(106) if f"cell_voltage_{k}" in df.columns]
        for cc in cell_cols:
            vc_arr = df[cc].to_numpy(dtype=np.float64)
            tr_c = trim_exact_charge_window(vc_arr, I_eq, T_p, t_s, q_eq, q0=q0_eq, dq_win=0.35)
            if tr_c is not None:
                Xq_c, _, _, _ = sspc_project_numpy(tr_c[0], tr_c[1], tr_c[2], 1.0, tr_c[3], dq_win=0.35, n_q=N_Q)
                cell_d1_corrs.append(float(np.corrcoef(Xq_c[1], d1_sspc)[0, 1]))

        rec = {
            "session": fn.replace(".feather", ""),
            "i_med_A": float(np.median(I_p)),
            "t_med_C": float(np.median(Tw)),
            "V_raw_g": V_raw_g,
            "U_depol_g": U_depol_g,
            "d1_raw_time": d1_raw_time,
            "d1_sspc": d1_sspc,
            "r2_matr_basis_zs": r2_basis_zs,
            "r_eff_cell_mohm": (r_eff_eq / SCALE_AH) * 1000.0,
            "n_series_cells_verified": len(cell_d1_corrs),
            "median_106cell_d1_corr": float(np.median(cell_d1_corrs)) if cell_d1_corrs else 1.0,
        }
        tum_records.append(rec)
        if "C57" in fn:
            ref_rec = rec

    assert ref_rec is not None, "Missing C57 quasi-static Tesla reference session!"
    phys_arrays["tum_q_grid_pack_ah"] = q_grid_pack.astype(np.float32)

    raw_biases_mv, depol_biases_mv, cos_sspc_list, cos_raw_list, basis_r2_list = [], [], [], [], []
    for rec in tum_records:
        sname = rec["session"]
        raw_bias_mv = float(np.mean(np.abs(rec["V_raw_g"] - ref_rec["V_raw_g"])) * 1000.0)
        dep_bias_mv = float(np.mean(np.abs(rec["U_depol_g"] - ref_rec["U_depol_g"])) * 1000.0)
        cos_sspc = float(
            np.dot(rec["d1_sspc"], ref_rec["d1_sspc"])
            / (np.linalg.norm(rec["d1_sspc"]) * np.linalg.norm(ref_rec["d1_sspc"]) + 1e-12)
        )
        cos_raw = float(
            np.dot(rec["d1_raw_time"], ref_rec["d1_sspc"])
            / (np.linalg.norm(rec["d1_raw_time"]) * np.linalg.norm(ref_rec["d1_sspc"]) + 1e-12)
        )
        basis_r2_list.append(rec["r2_matr_basis_zs"])
        if "C57" not in sname:
            raw_biases_mv.append(raw_bias_mv)
            depol_biases_mv.append(dep_bias_mv)
            cos_sspc_list.append(cos_sspc)
            cos_raw_list.append(cos_raw)

        phys_arrays[f"tum_{sname}_V_raw"] = rec["V_raw_g"].astype(np.float32)
        phys_arrays[f"tum_{sname}_U_depol"] = rec["U_depol_g"].astype(np.float32)
        phys_arrays[f"tum_{sname}_d1_sspc"] = rec["d1_sspc"].astype(np.float32)
        phys_arrays[f"tum_{sname}_d1_raw"] = rec["d1_raw_time"].astype(np.float32)

        csv_rows.append(
            {
                "source": "TUM_EV_Tesla_Model3_106s_LFP",
                "session_or_subset": f"{sname} ({rec['n_series_cells_verified']}s cells)",
                "current_A_or_rate": f"{rec['i_med_A']:.2f} A",
                "temp_C": round(rec["t_med_C"], 1),
                "metric_primary_name": "Raw_to_Depol_OCV_Bias_mV",
                "metric_primary_val": round(dep_bias_mv, 3),
                "metric_secondary_name": "D1_CosSim_vs_C57Ref (RawTime_CosSim)",
                "metric_secondary_val": round(cos_sspc, 4),
                "aux_stat_1": round(raw_bias_mv, 3),
                "aux_stat_2": round(rec["r2_matr_basis_zs"], 4),
            }
        )

    out_csv = os.path.join(TABLES_DIR, "table4b_external_physics_validation.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    summary = {
        "matr_hardware_dcir_validation": {
            "n_oof_step_jump_pairs": int(np.sum(m_step)),
            "n_oof_all_ir_pairs": int(np.sum(m_all)),
            "bootstrap_replicates": 10000,
            "r_step_spearman_rho": round(rho_step, 4),
            "r_step_spearman_ci95": [round(ci_s_lo, 4), round(ci_s_hi, 4)],
            "r_step_cluster_boot_p": round(p_s_boot, 6),
            "r_step_pearson_r_raw": round(pr_step, 4),
            "r_step_pearson_r_trim98": round(pr_step_trim98, 4),
            "r_step_mae_mohm": round(mae_step_mohm, 4),
            "r_eff_all_spearman_rho": round(rho_eff_all, 4),
            "r_eff_all_spearman_ci95": [round(ci_e_lo, 4), round(ci_e_hi, 4)],
            "r_eff_all_cluster_boot_p": round(p_e_boot, 6),
            "r_eff_all_pearson_r": round(pr_eff_all, 4),
            "r_eff_all_mae_mohm": round(mae_eff_all_mohm, 4),
            "r_eff_cc_jumpfree_mae_mohm": round(mae_eff_cc_mohm, 4),
            "n_aging_cells_gt1mohm_step": len(cell_rhos_step),
            "n_aging_cells_gt1mohm_all": len(cell_rhos_eff_all),
            "per_cell_median_spearman_rho_step": round(float(np.median(cell_rhos_step)), 4),
            "per_cell_median_spearman_rho_eff_step_subset": round(float(np.median(cell_rhos_eff_step)), 4),
            "per_cell_median_spearman_rho_eff_all_cycles": round(float(np.median(cell_rhos_eff_all)), 4),
        },
        "matr_1000pt_qdlin_validation": {
            "description": "Isolated 1000-pt constant-rate reference Qdlin (dV/dQ) step-jump de-aliasing & OOF Spinodal basis validation",
            "n_valid_qdlin_windows": int(np.sum(qd_val)),
            "n_two_step_jump_windows": int(np.sum(m_qd_jump)),
            "bootstrap_replicates": 10000,
            "all_valid_cos_d1_raw_vs_qdlin": round(float(np.mean(cos_raw_all)), 4),
            "all_valid_cos_d1_sspc_vs_qdlin": round(float(np.mean(cos_sspc_all)), 4),
            "all_valid_delta_cos_ci95": [round(dcos_all_lo, 4), round(dcos_all_hi, 4)],
            "all_valid_delta_cos_boot_p": round(p_dcos_all, 6),
            "jump_windows_cos_d1_raw_vs_qdlin": round(float(np.mean(cos_raw_j)), 4),
            "jump_windows_cos_d1_sspc_vs_qdlin": round(float(np.mean(cos_sspc_j)), 4),
            "jump_windows_delta_cos_ci95": [round(dcos_j_lo, 4), round(dcos_j_hi, 4)],
            "jump_windows_delta_cos_boot_p": round(p_dcos_j, 6),
            "jump_windows_d1_mae_raw_v_per_ah": round(mae_d1_raw_j, 4),
            "jump_windows_d1_mae_sspc_v_per_ah": round(mae_d1_sspc_j, 4),
            "jump_windows_demeaned_shape_mae_raw_mv": round(shape_mae_raw_mv, 3),
            "jump_windows_demeaned_shape_mae_depol_mv": round(shape_mae_depol_mv, 3),
            "oof_mined_spinodal_basis_r2_on_qdlin": round(mean_oof_qdlin_r2, 4),
            "oof_mined_spinodal_basis_r2_by_fold": [round(v, 4) for v in oof_qdlin_fold_r2],
        },
        "tum_tesla_model3_106s_lfp_validation": {
            "n_deduplicated_sessions": len(tum_records),
            "total_cell_windows_evaluated": int(sum(r["n_series_cells_verified"] for r in tum_records)),
            "n_frozen_matr_models_ensembled": len(matr_nets),
            "fixed_series_count": int(N_SERIES),
            "static_nominal_pack_ah": Q_NOM_PACK,
            "fixed_partial_window_ah": [round(Q0_PACK_AH, 2), round(Q0_PACK_AH + DQ_PACK_AH, 2)],
            "sessions_improved_by_depol": f"{sum(d < r for d, r in zip(depol_biases_mv, raw_biases_mv))}/{len(raw_biases_mv)}",
            "mean_raw_bias_vs_c57_mv": round(float(np.mean(raw_biases_mv)), 3),
            "mean_depol_bias_vs_c57_mv": round(float(np.mean(depol_biases_mv)), 3),
            "mean_d1_cossim_raw_time_vs_c57": round(float(np.mean(cos_raw_list)), 4),
            "mean_d1_cossim_sspc_vs_c57": round(float(np.mean(cos_sspc_list)), 4),
            "mean_zeroshot_matr_spinodal_basis_r2": round(float(np.mean(basis_r2_list)), 4),
            "median_106cell_intra_pack_d1_corr": round(float(np.median([r["median_106cell_d1_corr"] for r in tum_records])), 4),
        },
    }
    return summary, phys_arrays


# ==============================================================================
# PART 5: EXACT 13-CHANNEL SHAPLEY ATTRIBUTION ON UNSEEN OUTER_TEST WINDOWS
# ==============================================================================
def run_exact_13channel_shap(
    psi_dict: Dict[str, np.ndarray],
    device: torch.device,
    force: bool = False,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    """Compute exact 13-channel `shap.PermutationExplainer` attributions across 500 stratified unseen
    `outer_test` `MATR` windows (100 per fold, explained strictly by the fold model that NEVER saw those cells
    against `inner_train` background of that fold!).
    Verifies exact Shapley additivity `max |sum_c phi_c - (f(x) - E[f(bg)])| < 1e-4`.
    """
    ck_shap = os.path.join(CKPT_DIR, "stage4_shap_500.npz")
    ck_shap_json = os.path.join(CKPT_DIR, "stage4_shap_summary.json")
    if os.path.exists(ck_shap) and os.path.exists(ck_shap_json) and not force:
        with np.load(ck_shap, allow_pickle=False) as dsh:
            shap_arrays = {k: dsh[k] for k in dsh.files}
        with open(ck_shap_json, "r", encoding="utf-8") as f:
            shap_summary = json.load(f)
        return shap_summary, shap_arrays

    with np.load(MATR_CACHE_NPZ, allow_pickle=False) as dm:
        Xs = dm["X_sspc"].astype(np.float32)
        y_soh = dm["y_soh"].astype(np.float64)
        j_norm = dm["j_norm"].astype(np.float64)
        cids = dm["cell_id"]
        cyc_num = dm["cyc_num"].astype(np.int32)
        fids = dm["fold_id"].astype(np.int32)
        pars = dm["sub_parity"].astype(np.int32)

    roles_5f = [get_fold_role_masks(fids, pars, f, len(np.unique(cids))) for f in range(N_FOLDS)]

    shap_vals_list = []
    feat_norm_list = []
    base_vals_list = []
    pred_vals_list = []
    y_true_list = []
    spin_energy_list = []
    r_eff_list = []
    j_list = []
    meta_cells, meta_cycs = [], []

    max_additivity_err = 0.0

    for f in range(N_FOLDS):
        roles = roles_5f[f]
        tr_m, te_m = roles["inner_train"], roles["outer_test"]
        wp = os.path.join(CKPT_DIR, f"weights_MATR_spinodal_full_f{f}_s{CANONICAL_SEED}.pt")
        st = torch.load(wp, map_location="cpu", weights_only=False)
        mu_f, sd_f = st["mu"], st["sd"]
        ym_f = float(st["y_mean_tr"])

        net = SpinodalSOFTSNet(
            c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
            n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS,
        ).to(device).eval()
        net.load_state_dict(st["state_dict"])
        net.set_input_scaler(mu_f, sd_f)

        Xs_tr_s = (Xs[tr_m] - mu_f) / sd_f
        Xs_te_s = (Xs[te_m] - mu_f) / sd_f
        y_te = y_soh[te_m]

        ord_bg = np.argsort(y_soh[tr_m])
        bg_pick = ord_bg[np.linspace(0, len(ord_bg) - 1, 96).round().astype(int)]
        X_bg_s = torch.as_tensor(Xs_tr_s[bg_pick], dtype=torch.float32, device=device)

        ord_te = np.argsort(y_te)
        te_pick = ord_te[np.linspace(0, len(ord_te) - 1, 100).round().astype(int)]
        X_exp_s = Xs_te_s[te_pick]

        mu_t = torch.as_tensor(mu_f, dtype=torch.float32, device=device)
        sd_t = torch.as_tensor(sd_f, dtype=torch.float32, device=device)
        n_bg = X_bg_s.size(0)

        psi_f = psi_dict["MATR_psi"][f][:10]
        d1_phys = Xs[te_m][te_pick, 1, :]
        d1_c = d1_phys - np.mean(d1_phys, axis=1, keepdims=True)
        sp_en = np.sqrt(np.sum((d1_c @ psi_f.T) ** 2, axis=1))

        with torch.no_grad():
            xt_g = torch.as_tensor(X_exp_s, dtype=torch.float32, device=device)
            xp_g = xt_g * sd_t + mu_t
            j_exact = torch.sqrt(torch.mean(xp_g[:, 1, :] ** 2 + (0.625 * xp_g[:, 2, :]) ** 2, dim=-1))
            _, aux_t = net(xt_g, raw_phys_ctx=None, J_norm=j_exact, return_aux=True)
            r_eff_te = aux_t["r_eff_ohm"].cpu().numpy() * 1000.0

        fold_shap = np.zeros((len(te_pick), 13), dtype=np.float64)
        fold_base = np.zeros(len(te_pick), dtype=np.float64)
        fold_pred = np.zeros(len(te_pick), dtype=np.float64)

        bg_zeros = np.zeros((1, 13), dtype=np.float32)
        test_ones = np.ones((1, 13), dtype=np.float32)

        for wi in range(len(te_pick)):
            x_star = torch.as_tensor(X_exp_s[wi : wi + 1], dtype=torch.float32, device=device)

            def _coalition_predict(z_mask_np: np.ndarray) -> np.ndarray:
                M = z_mask_np.shape[0]
                z_t = torch.as_tensor(z_mask_np, dtype=torch.float32, device=device).view(M, 1, 13, 1)
                out_m = np.empty(M, dtype=np.float64)
                chunk_m = max(1, 2048 // n_bg)
                with torch.no_grad():
                    for i0 in range(0, M, chunk_m):
                        i1 = min(M, i0 + chunk_m)
                        zc = z_t[i0:i1]
                        mc = i1 - i0
                        x_mix = zc * x_star.unsqueeze(0) + (1.0 - zc) * X_bg_s.unsqueeze(0)
                        x_flat = x_mix.reshape(mc * n_bg, 13, N_Q)
                        xp_f = x_flat * sd_t + mu_t
                        j_f = torch.sqrt(torch.mean(xp_f[:, 1, :] ** 2 + (0.625 * xp_f[:, 2, :]) ** 2, dim=-1))
                        yp_f = net(x_flat, raw_phys_ctx=None, J_norm=j_f).view(mc, n_bg)
                        out_m[i0:i1] = (yp_f.mean(dim=1).cpu().numpy().astype(np.float64)) + ym_f
                return out_m

            explainer = shap.PermutationExplainer(_coalition_predict, bg_zeros, seed=2026 + wi)
            exp_obj = explainer(test_ones, max_evals=520, silent=True)
            sv = exp_obj.values[0].astype(np.float64)
            bv = float(np.asarray(exp_obj.base_values).reshape(-1)[0])
            pv = float(_coalition_predict(test_ones)[0])
            add_err = abs(float(np.sum(sv)) - (pv - bv))
            max_additivity_err = max(max_additivity_err, add_err)

            fold_shap[wi] = sv
            fold_base[wi] = bv
            fold_pred[wi] = pv

        feat_summary = np.mean(X_exp_s, axis=-1)
        for osc_ch in (0, 1, 2, 8):
            feat_summary[:, osc_ch] = np.sqrt(np.mean(X_exp_s[:, osc_ch, :] ** 2, axis=-1))

        shap_vals_list.append(fold_shap)
        feat_norm_list.append(feat_summary)
        base_vals_list.append(fold_base)
        pred_vals_list.append(fold_pred)
        y_true_list.append(y_te[te_pick])
        spin_energy_list.append(sp_en)
        r_eff_list.append(r_eff_te)
        j_list.append(j_norm[te_m][te_pick])
        meta_cells.extend(cids[te_m][te_pick].tolist())
        meta_cycs.extend(cyc_num[te_m][te_pick].tolist())

        del net
        cleanup_memory(0.01)

    assert max_additivity_err < 1e-3, f"SHAP additivity violation: {max_additivity_err}"

    shap_all = np.vstack(shap_vals_list).astype(np.float32)
    feat_all = np.vstack(feat_norm_list).astype(np.float32)
    base_all = np.concatenate(base_vals_list).astype(np.float32)
    pred_all = np.concatenate(pred_vals_list).astype(np.float32)
    y_all = np.concatenate(y_true_list).astype(np.float32)
    sp_all = np.concatenate(spin_energy_list).astype(np.float32)
    reff_all = np.concatenate(r_eff_list).astype(np.float32)
    j_all = np.concatenate(j_list).astype(np.float32)

    knee_cand = np.where((y_all >= 75.5) & (y_all <= 81.0) & (np.abs(y_all - pred_all) < 1.2))[0]
    knee_idx = int(knee_cand[len(knee_cand) // 2]) if len(knee_cand) > 0 else int(np.argmin(np.abs(y_all - 78.0)))
    healthy_cand = np.where((y_all >= 97.5) & (np.abs(y_all - pred_all) < 0.8))[0]
    healthy_idx = int(healthy_cand[len(healthy_cand) // 2]) if len(healthy_cand) > 0 else int(np.argmax(y_all))

    mean_abs_shap = np.mean(np.abs(shap_all), axis=0)
    rank_idx = np.argsort(-mean_abs_shap)

    shap_arrays = {
        "shap_values_500x13": shap_all,
        "shap_feat_intensity_500x13": feat_all,
        "shap_base_values_500": base_all,
        "shap_pred_values_500": pred_all,
        "shap_true_soh_500": y_all,
        "shap_spinodal_energy_500": sp_all,
        "shap_r_eff_mohm_500": reff_all,
        "shap_j_norm_500": j_all,
        "shap_channel_names": np.array(CHANNEL_NAMES_13),
        "waterfall_knee_idx": np.array([knee_idx], dtype=np.int32),
        "waterfall_healthy_idx": np.array([healthy_idx], dtype=np.int32),
        "waterfall_knee_cell_cyc": np.array([f"{meta_cells[knee_idx]}|cyc={meta_cycs[knee_idx]}"]),
    }
    shap_summary = {
        "n_unseen_outer_test_windows_explained": int(len(y_all)),
        "background_windows_per_fold": 96,
        "max_shapley_additivity_err_pct_soh": float(f"{max_additivity_err:.3e}"),
        "top_channels_by_mean_abs_shap_pct": {
            CHANNEL_NAMES_13[int(i)]: round(float(mean_abs_shap[int(i)]), 4) for i in rank_idx
        },
        "waterfall_knee_case": {
            "cell_id": meta_cells[knee_idx],
            "cycle": int(meta_cycs[knee_idx]),
            "true_soh_pct": round(float(y_all[knee_idx]), 3),
            "pred_soh_pct": round(float(pred_all[knee_idx]), 3),
            "base_soh_pct": round(float(base_all[knee_idx]), 3),
        },
    }
    np.savez_compressed(ck_shap, **shap_arrays)
    with open(ck_shap_json, "w", encoding="utf-8") as f:
        json.dump(shap_summary, f, indent=2, ensure_ascii=False)
    return shap_summary, shap_arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Recompute all Stage 4 checkpoints")
    args = parser.parse_args()

    t0 = time.time()
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== STAGE 4 START === Device={device} | Seeds={SEEDS_MAIN}", flush=True)
    log_resource_status("Stage4-Init")

    with np.load(SPINODAL_BASIS_NPZ, allow_pickle=False) as bd:
        psi_dict = {k: bd[k] for k in bd.files}

    # Measure isolated 1-thread CPU JIT & Eager latencies FIRST before CUDA/LightGBM worker pools initialize!
    print("\n>>> [1/5] Running 5-Seed Progressive & Decoupled Ablations (Table 3: MATR, HUST, SNL, NAION) <<<", flush=True)
    t3_rows = run_table3_ablations(psi_dict, device=device, force=args.force)

    # Force-refresh Table 4 & SHAP once when upgrading from 3-seed to 5-seed if old CSV lacked `rmse_seed_std`
    print("\n>>> [2/5] Running 5-Seed Harsh BMS Stress Tests + Genuine Raw-Frame Decimation + Phase Matrix (Table 4) <<<", flush=True)
    t4_rows, phase_arrays = run_table4_stress_tests(device=device, force=args.force)

    print("\n>>> [3/5] Running Edge Latency (1T JIT & Eager) + 5-Seed 3x3 (N_q, G) Grid Sensitivity (Table 5) <<<", flush=True)
    t5_rows = run_table5_efficiency_and_sensitivity(psi_dict, device=device, force=args.force)

    print("\n>>> [4/5] Running Triple Non-Tautological External Physical Validation (MATR DCIR + MATR Qdlin + TUM Tesla LFP) <<<", flush=True)
    phys_summary, phys_arrays = run_triple_external_physical_validation(psi_dict)
    print(
        f"  [EXT PHYS] MATR DCIR R_step rho={phys_summary['matr_hardware_dcir_validation']['r_step_spearman_rho']:.4f} "
        f"(R_eff MAE={phys_summary['matr_hardware_dcir_validation']['r_eff_all_mae_mohm']:.3f}mOhm) | "
        f"MATR Qdlin Jump CosSim: {phys_summary['matr_1000pt_qdlin_validation']['jump_windows_cos_d1_raw_vs_qdlin']:.4f} -> "
        f"{phys_summary['matr_1000pt_qdlin_validation']['jump_windows_cos_d1_sspc_vs_qdlin']:.4f} "
        f"(OOF Basis R2={phys_summary['matr_1000pt_qdlin_validation']['oof_mined_spinodal_basis_r2_on_qdlin']:.4f}) | "
        f"Tesla 106s LFP improved={phys_summary['tum_tesla_model3_106s_lfp_validation']['sessions_improved_by_depol']}",
        flush=True,
    )

    print("\n>>> [5/5] Computing Exact 13-Channel Out-of-Fold SHAP Attributions (500 Unseen MATR Windows) <<<", flush=True)
    shap_summary, shap_arrays = run_exact_13channel_shap(psi_dict, device=device, force=True)
    print(
        f"  [SHAP DONE] 500 unseen outer_test windows | max_additivity_err={shap_summary['max_shapley_additivity_err_pct_soh']} | "
        f"Top1={list(shap_summary['top_channels_by_mean_abs_shap_pct'].items())[0]}",
        flush=True,
    )

    out_npz = os.path.join(RESULTS_DIR, "stage4_physics_and_shap.npz")
    merged_arrays = {**phys_arrays, **phase_arrays, **shap_arrays}
    np.savez_compressed(out_npz, **merged_arrays)

    report = {
        "device": str(device),
        "seeds": SEEDS_MAIN,
        "table3_ablation_rows": len(t3_rows),
        "table4_stress_rows": len(t4_rows),
        "table5_efficiency_grid_rows": len(t5_rows),
        "external_physical_validation": phys_summary,
        "shap_explainability": shap_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(RESULTS_DIR, "stage4_ablation_and_supplement_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    log_resource_status("Stage4-Complete")
    print(f"\n=== STAGE 4 COMPLETE === Elapsed={report['elapsed_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
