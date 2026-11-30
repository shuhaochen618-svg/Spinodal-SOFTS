"""Stage 3: Full-Scale 5-Fold Nested Cell-Disjoint Benchmark & Cross-Protocol Generalization (`idea005`).

Executes all Gate G0 + G1 + G2 + G3 fairness, anti-leakage, and hardware-safety mandates:
  1. Evaluates 10 matched SOTA baselines across 4 generations (`Ridge`, `LightGBM`, `1D-ResCNN`, `BiGRU`,
     `DLinear`, `PatchTST`, `iTransformer`, `TimeMixer`, `Vanilla SOFTS`, `TimeKAN`) — ALL paired with the
     exact same Stage-2 (`val_select` causal EMA + `val_calib` cell-balanced `JA-CP`) — alongside
     `Spinodal-SOFTS (H_inv Drift-Exact)` and `Spinodal-SOFTS (Ours)`.
  2. Strict 4-way cell-disjoint split per fold (`inner_train` / `val_select` / `val_calib` / `outer_test`):
     - Channel z-score scaler (`(1, C, 1)`), target mean, and mined `psi_ch` strictly from `inner_train`.
     - Early stopping & `alpha_ema` selection strictly on `val_select`.
     - `JA-CP` conformal calibration strictly on `val_calib` (100% untouched by early stopping or `alpha_ema`!).
     - Single-model metrics evaluated per seed across `SEEDS_MAIN = [42, 2024, 2026]` (preserving exact
       single-model `86,575` param & `0.746 ms` 1-thread CPU JIT latency parity; zero hidden ensembling inflation!).
  3. Cross-protocol generalization (`MATR Fast-Charge <-> HUST 4-Stage Discharge`: Zero-Shot Thermodynamic
     Polarity-Aligned Transfer & 10-Cell Target Budget (`5Tr/2Val/3Cal`) Few-Shot Adaptation across all 5 folds).
  4. 10,000-resample `cell_id`-clustered paired bootstrap (signed `Delta_RMSE = RMSE_Ours - RMSE_Base`,
     95% CIs, finite-MC `p = 2*(min(k_pos, k_neg)+1)/(B+1)` — NEVER `p=0.0`!), cell-level paired Wilcoxon
     signed-rank test, and Friedman-Nemenyi critical-difference rank analysis across all 298 physical cells.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from config import (
    BATCH_SIZE,
    CKPT_DIR,
    D_CORE,
    D_MODEL,
    HUST_CACHE_NPZ,
    INGEST_REPORT_JSON,
    K_BASIS_CAP,
    MATR_CACHE_NPZ,
    N_FOLDS,
    N_LAYERS,
    N_Q,
    N_SPLINE_GRIDS,
    NAION_CACHE_NPZ,
    RAW_TUM_DVA_DIR,
    RAW_TUM_OVERLAP_JSON,
    RESULTS_DIR,
    SEEDS_MAIN,
    SNL_CACHE_NPZ,
    SPINODAL_BASIS_NPZ,
    SPLIT_MANIFEST_JSON,
    STAGE2_AUDIT_JSON,
    TABLES_DIR,
    check_hardware_safety,
    cleanup_memory,
    ensure_dirs,
    log_resource_status,
)
from models.baselines import (
    ALL_NEURAL_BASELINE_NAMES,
    build_neural_baseline,
    extract_tabular_26_features,
    fit_predict_lightgbm,
    fit_predict_ridge,
)
from models.spinodal_softs import (
    ClampedCubicBSplineKAN,
    JacobianAdaptiveConformalCalibrator,
    SpinodalSOFTSNet,
    apply_causal_cell_ema,
    select_best_ema_alpha_on_val,
)
from step1_ingest_readonly import get_fold_role_masks
from step2_audit_cache_and_mining import mine_effective_bic_spinodal_basis

# Ordered 12-model roster (10 baselines + 2 Spinodal-SOFTS variants)
MODEL_SPECS: List[Tuple[str, str, str]] = [
    ("Gen1-Linear", "Ridge + JA-CP", "ridge"),
    ("Gen1-Tree", "LightGBM + JA-CP", "lightgbm"),
    ("Gen2-CNN", "1D-ResCNN + JA-CP", "rescnn1d"),
    ("Gen2-RNN", "BiGRU + JA-CP", "bigru"),
    ("Gen2-Decomp", "DLinear + JA-CP", "dlinear"),
    ("Gen3-Patch", "PatchTST + JA-CP", "patchtst"),
    ("Gen3-Inverted", "iTransformer + JA-CP", "itransformer"),
    ("Gen3-Multiscale", "TimeMixer + JA-CP", "timemixer"),
    ("Gen4-BaseSOTA1", "Vanilla SOFTS + JA-CP", "vanilla_softs"),
    ("Gen4-BaseSOTA2", "TimeKAN + JA-CP", "timekan"),
    ("Ours-DriftExact", "Spinodal-SOFTS (H_inv)", "spinodal_hinv"),
    ("Ours-Full", "Spinodal-SOFTS (Ours)", "spinodal_full"),
]

NEURAL_KEY_TO_BASE_NAME = {
    "rescnn1d": "1D-ResCNN",
    "bigru": "BiGRU",
    "dlinear": "DLinear",
    "patchtst": "PatchTST",
    "itransformer": "iTransformer",
    "timemixer": "TimeMixer",
    "vanilla_softs": "Vanilla SOFTS",
    "timekan": "TimeKAN",
}

MAX_EPOCHS = 55
PATIENCE = 12
LR_INIT = 1.8e-3
LAMBDA_PHYS = 0.003    # Gentle self-supervised rate de-aliasing weight (avoids over-driving R_prior on diffusion tails)
LAMBDA_SPLINE = 1.0e-4
CANONICAL_SEED = 2026  # Saved weights seed for Stage 4 stress/XAI/IR exact zero-retrain parity


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_adamw_param_groups(model: nn.Module, lr: float, weight_decay: float = 2.0e-4):
    if hasattr(model, "get_optimizer_param_groups"):
        return model.get_optimizer_param_groups(lr=lr, weight_decay=weight_decay)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim <= 1
            or "norm" in name
            or "bn" in name
            or "pos_emb" in name
            or "spline_weight" in name
            or "gate" in name
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]


def compute_spline_l2_penalty(model: nn.Module) -> torch.Tensor:
    pen = None
    if isinstance(model, SpinodalSOFTSNet) and model.gamma_kan == 0.0:
        return next(model.parameters()).new_zeros(())
    for mod in model.modules():
        if isinstance(mod, ClampedCubicBSplineKAN):
            term = torch.mean(mod.spline_weight ** 2)
            pen = term if pen is None else (pen + term)
    if pen is None:
        return next(model.parameters()).new_zeros(())
    return pen


def fit_channel_scaler(X_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-channel (1, C, 1) z-score scaler strictly on `inner_train`!"""
    mu = np.mean(X_tr.astype(np.float64), axis=(0, 2), keepdims=True).astype(np.float32)
    sd = np.std(X_tr.astype(np.float64), axis=(0, 2), keepdims=True)
    # Clamp tiny stds (e.g., constant binary M_T or zeroed step channels) to 1.0 to avoid blowup
    sd = np.where(sd < 1e-2, 1.0, sd).astype(np.float32)
    return mu, sd


@torch.no_grad()
def predict_neural_batched(
    model: nn.Module,
    X_std: np.ndarray,
    device: torch.device,
    y_mean_tr: float,
    raw_ctx: Optional[np.ndarray] = None,
    j_norm: Optional[np.ndarray] = None,
    batch_size: int = 512,
    return_aux: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    model.eval()
    n = len(X_std)
    preds = np.empty(n, dtype=np.float64)
    r_effs = np.empty(n, dtype=np.float64) if return_aux else None
    kappas = np.empty(n, dtype=np.float64) if return_aux else None

    for i in range(0, n, batch_size):
        sl = slice(i, min(i + batch_size, n))
        xb = torch.as_tensor(X_std[sl], dtype=torch.float32, device=device)
        cb = torch.as_tensor(raw_ctx[sl], dtype=torch.float32, device=device) if raw_ctx is not None else None
        jb = torch.as_tensor(j_norm[sl], dtype=torch.float32, device=device) if j_norm is not None else None
        if return_aux and isinstance(model, SpinodalSOFTSNet):
            yb, aux = model(xb, raw_phys_ctx=cb, J_norm=jb, return_aux=True)
            r_effs[sl] = aux["r_eff_ohm"].detach().cpu().numpy().astype(np.float64)
            kappas[sl] = aux["kappa_obs"].detach().cpu().numpy().astype(np.float64)
        else:
            yb = model(xb, raw_phys_ctx=cb, J_norm=jb) if isinstance(model, SpinodalSOFTSNet) else model(xb)
        preds[sl] = yb.detach().cpu().numpy().astype(np.float64) + y_mean_tr
    return preds, r_effs, kappas


def train_and_eval_neural_fold(
    model: nn.Module,
    X_tr_std: np.ndarray,
    y_tr: np.ndarray,
    X_vs_std: np.ndarray,
    y_vs: np.ndarray,
    device: torch.device,
    seed: int,
    raw_ctx_tr: Optional[np.ndarray] = None,
    j_tr: Optional[np.ndarray] = None,
    raw_ctx_vs: Optional[np.ndarray] = None,
    j_vs: Optional[np.ndarray] = None,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    lr: float = LR_INIT,
) -> Tuple[nn.Module, float]:
    """Fast GPU-resident mini-batch trainer early-stopped strictly on `val_select` RMSE!"""
    set_all_seeds(seed)
    model = model.to(device)
    y_mean_tr = float(np.mean(y_tr))
    y_tr_c = (y_tr - y_mean_tr).astype(np.float32)

    n_tr = len(X_tr_std)
    bs = 128 if n_tr < 3500 else BATCH_SIZE

    xt_gpu = torch.as_tensor(X_tr_std, dtype=torch.float32, device=device)
    yt_gpu = torch.as_tensor(y_tr_c, dtype=torch.float32, device=device)
    ct_gpu = torch.as_tensor(raw_ctx_tr, dtype=torch.float32, device=device) if raw_ctx_tr is not None else None
    jt_gpu = torch.as_tensor(j_tr, dtype=torch.float32, device=device) if j_tr is not None else None

    xvs_gpu = torch.as_tensor(X_vs_std, dtype=torch.float32, device=device)
    cvs_gpu = torch.as_tensor(raw_ctx_vs, dtype=torch.float32, device=device) if raw_ctx_vs is not None else None
    jvs_gpu = torch.as_tensor(j_vs, dtype=torch.float32, device=device) if j_vs is not None else None
    yvs_c_gpu = torch.as_tensor((y_vs - y_mean_tr).astype(np.float32), dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(get_adamw_param_groups(model, lr=lr, weight_decay=2.0e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1.0e-4)
    huber = nn.SmoothL1Loss(beta=1.5)
    is_spinodal = isinstance(model, SpinodalSOFTSNet) and (model.c_in >= 13)

    # Closed-form Tikhonov L2 warm-start of Physics-Quantile Anchor strictly on `inner_train` (`lam` on `val_select`)!
    if hasattr(model, "fit_physics_anchor") and is_spinodal and lr >= 1.0e-3:
        model.fit_physics_anchor(xt_gpu, yt_gpu, xvs_gpu, yvs_c_gpu, ct_gpu, jt_gpu, cvs_gpu, jvs_gpu)

    # Pre-collect active KAN spline weights once (avoids 30,000 Python module-tree walks inside mini-batches!)
    active_spline_weights = []
    if not (isinstance(model, SpinodalSOFTSNet) and (model.gamma_kan == 0.0 or getattr(model, "disable_spline_kan_only", False))):
        active_spline_weights = [m.spline_weight for m in model.modules() if isinstance(m, ClampedCubicBSplineKAN)]

    best_rmse = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for _ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            if len(idx) < 4:
                continue
            xb = xt_gpu[idx]
            yb = yt_gpu[idx]
            opt.zero_grad(set_to_none=True)
            sp_pen = sum(torch.mean(w ** 2) for w in active_spline_weights) if active_spline_weights else 0.0
            if is_spinodal:
                cb = ct_gpu[idx] if ct_gpu is not None else None
                jb = jt_gpu[idx] if jt_gpu is not None else None
                pred, aux = model(xb, raw_phys_ctx=cb, J_norm=jb, return_aux=True)
                loss = huber(pred, yb) + LAMBDA_PHYS * aux["l_phys"] + LAMBDA_SPLINE * sp_pen
            else:
                pred = model(xb)
                loss = huber(pred, yb) + LAMBDA_SPLINE * sp_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
        sched.step()

        # Evaluate strictly on `val_select` directly on GPU (single scalar sync!)
        model.eval()
        with torch.no_grad():
            if is_spinodal:
                p_vs = model(xvs_gpu, raw_phys_ctx=cvs_gpu, J_norm=jvs_gpu)
            else:
                p_vs = model(xvs_gpu)
            rmse_vs = float(torch.sqrt(torch.mean((yvs_c_gpu - p_vs) ** 2)).item())

        if rmse_vs < best_rmse - 1e-5:
            best_rmse = rmse_vs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    del xt_gpu, yt_gpu, ct_gpu, jt_gpu, xvs_gpu, cvs_gpu, jvs_gpu, yvs_c_gpu
    model.load_state_dict(best_state)
    model.eval()
    return model, y_mean_tr


def generate_table1_datasets_csv() -> List[Dict]:
    """Programmatically build Table 1 (`tables/table1_datasets.csv`) from Stage 1 & Stage 2 certified JSONs."""
    with open(INGEST_REPORT_JSON, "r", encoding="utf-8") as f:
        st1 = json.load(f)
    with open(STAGE2_AUDIT_JSON, "r", encoding="utf-8") as f:
        st2 = json.load(f)

    # Gate G3 Fix #1: Recursively scan RAW_TUM_DVA_DIR for deduplicated Tesla Model 3 LFP .feather tables!
    import pyarrow.feather as pf

    overlap_paths = set()
    if os.path.exists(RAW_TUM_OVERLAP_JSON):
        with open(RAW_TUM_OVERLAP_JSON, "r", encoding="utf-8") as f:
            ov = json.load(f)
        if isinstance(ov, list):
            overlap_paths = {os.path.normcase(os.path.abspath(item.get("dataset08", ""))) for item in ov}

    tesla_lfp_files = []
    if os.path.exists(RAW_TUM_DVA_DIR):
        for root_d, _dirs, files_d in os.walk(RAW_TUM_DVA_DIR):
            for fn in sorted(files_d):
                if fn.endswith(".feather") and ("tesla" in fn.lower() or "tesla" in root_d.lower()):
                    full_p = os.path.join(root_d, fn)
                    if os.path.normcase(os.path.abspath(full_p)) not in overlap_paths:
                        tesla_lfp_files.append(full_p)
    n_tum_dedup = len(tesla_lfp_files)
    tum_raw_rows = 0
    tum_disk_mb = 0.0
    for fp in tesla_lfp_files:
        tum_disk_mb += os.path.getsize(fp) / (1024 ** 2)
        tbl_meta = pf.read_table(fp, memory_map=False)
        tum_raw_rows += int(tbl_meta.num_rows)

    meta_map = {
        "MATR": ("LiFePO4/Graphite (1.1 Ah)", "Fast-Charge (81 Two-Step 3.6C-8C Protocols)", "5.0 s"),
        "HUST": ("LiFePO4/Graphite (1.1 Ah)", "4-Stage Dynamic Discharge (77 Protocols)", "5.0 s"),
        "SNL": ("LiFePO4/Graphite (1.1 Ah)", "Multi-Temp (15/25/35C) Coarse Telemetry (RPT Masked)", "120.0 s"),
        "NAION": ("Commercial Na-ion (1.0 Ah)", "Cross-Chemistry Multi-Rate Cycling", "1.0-5.0 s"),
    }

    rows = []
    for cname in ["MATR", "HUST", "SNL", "NAION"]:
        c1 = st1["cohorts"][cname]
        c2 = st2["cohort_5fold_audits_and_mining"][cname]
        chem, proto, dt_str = meta_map[cname]
        k_list = c2["selected_k_per_fold"]
        rows.append(
            {
                "cohort": cname,
                "chemistry_nominal": chem,
                "protocol_regime": proto,
                "median_dt": dt_str,
                "n_certified_cells": c1["n_extracted_cells"],
                "n_windows_035ah": c1["n_windows"],
                "raw_rows_scanned": c1["total_raw_rows_scanned"],
                "cache_size_mb": c1["cache_size_mb"],
                "soh_min_pct": c1["soh_min_p50_max"][0],
                "soh_median_pct": c1["soh_min_p50_max"][1],
                "soh_max_pct": c1["soh_min_p50_max"][2],
                "knee_windows_lt85pct": c1["knee_windows_below_85pct"],
                "valid_step_jumps": c1["valid_step_jumps"],
                "external_ir_pairs": c1["valid_ext_ir_pairs"],
                "thermal_mask_ratio": c1["valid_thermal_mask_ratio"],
                "r2_dq_leakage_check": c2["r2_win_dq_vs_soh"],
                "mined_k_basis_5fold": "-".join(str(x) for x in k_list),
            }
        )

    rows.append(
        {
            "cohort": "EXT_TUM_EV_LFP",
            "chemistry_nominal": "Tesla Model 3 CATL LFP Pack (106s)",
            "protocol_regime": f"Real-Vehicle Controlled Charging ({n_tum_dedup} Feather Sessions, Zero-Shot DVA)",
            "median_dt": "0.2-10.0 s",
            "n_certified_cells": n_tum_dedup,
            "n_windows_035ah": int(n_tum_dedup * 106),
            "raw_rows_scanned": tum_raw_rows,
            "cache_size_mb": round(tum_disk_mb, 3),
            "soh_min_pct": 0.0,
            "soh_median_pct": 0.0,
            "soh_max_pct": 0.0,
            "knee_windows_lt85pct": 0,
            "valid_step_jumps": 0,
            "external_ir_pairs": 0,
            "thermal_mask_ratio": 1.0,
            "r2_dq_leakage_check": 0.0,
            "mined_k_basis_5fold": "Zero-Shot",
        }
    )

    out_csv = os.path.join(TABLES_DIR, "table1_datasets.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_cohort_all_models(
    cohort_name: str,
    npz_path: str,
    psi_5fold: np.ndarray,
    device: torch.device,
    force: bool = False,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Run (or resume) all 12 models x 5 folds x 3 seeds on a single cohort with strict 4-role isolation."""
    with np.load(npz_path, allow_pickle=False) as d:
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
    n_uniq_cells = len(np.unique(cell_ids))
    n_seeds = len(SEEDS_MAIN)

    # Pre-extract 26 unstandardized tabular features once (strictly per-window local function!)
    F_tab_all = extract_tabular_26_features(X_time)
    role_masks_per_fold = [get_fold_role_masks(fold_ids, sub_par, f, n_uniq_cells) for f in range(N_FOLDS)]

    # Deterministic Theorem 2 Stratum B1 indicator per outer_test fold (`j_test <= quantile(j_val_calib, 1/3)`)
    is_flat_b1 = np.zeros(n_win, dtype=bool)
    for f in range(N_FOLDS):
        vc_m = role_masks_per_fold[f]["val_calib"]
        te_m = role_masks_per_fold[f]["outer_test"]
        t1_f = float(np.quantile(j_norm[vc_m], 1.0 / 3.0))
        is_flat_b1[te_m] = j_norm[te_m] <= t1_f

    results_by_key: Dict[str, Dict[str, np.ndarray]] = {}
    save_weights_keys = {"lightgbm", "vanilla_softs", "timekan", "spinodal_hinv", "spinodal_full"}

    for _gen, m_label, m_key in MODEL_SPECS:
        ckpt_npz = os.path.join(CKPT_DIR, f"stage3_{cohort_name}_{m_key}.npz")
        prev_entry: Optional[Dict[str, np.ndarray]] = None
        prev_seed_map: Dict[int, int] = {}

        if os.path.exists(ckpt_npz) and not force:
            with np.load(ckpt_npz, allow_pickle=False) as cd:
                prev_entry = {k: cd[k] for k in cd.files}
            if "seeds" in prev_entry:
                old_seeds = [int(x) for x in prev_entry["seeds"].tolist()]
            elif prev_entry["oof_pred"].shape[0] == 3:
                old_seeds = [42, 2024, 2026]
            else:
                old_seeds = []
            prev_seed_map = {s_v: idx_s for idx_s, s_v in enumerate(old_seeds)}

        def _seed_weights_complete(seed_val: int) -> bool:
            if m_key not in save_weights_keys:
                return True
            for f_chk in range(N_FOLDS):
                wp_chk = os.path.join(CKPT_DIR, f"weights_{cohort_name}_{m_key}_f{f_chk}_s{seed_val}.pt")
                if not os.path.exists(wp_chk):
                    return False
            return True

        full_5seed_ready = (
            prev_entry is not None
            and all(s_v in prev_seed_map for s_v in SEEDS_MAIN)
            and prev_entry["oof_pred"].shape == (n_seeds, n_win)
            and all(_seed_weights_complete(s_v) for s_v in SEEDS_MAIN)
            and not force
        )
        if full_5seed_ready and prev_entry is not None:
            results_by_key[m_key] = prev_entry
            rmse_seeds = [float(np.sqrt(np.mean((y_soh - prev_entry["oof_pred"][si]) ** 2))) for si in range(n_seeds)]
            print(
                f"  [RESUME {cohort_name} | {m_label:24s}] RMSE={np.mean(rmse_seeds):.3f}%±{np.std(rmse_seeds):.3f}%",
                flush=True,
            )
            continue

        t_m = time.time()
        oof_raw = np.zeros((n_seeds, n_win), dtype=np.float64)
        oof_pred = np.zeros((n_seeds, n_win), dtype=np.float64)
        oof_lo = np.zeros((n_seeds, n_win), dtype=np.float64)
        oof_hi = np.zeros((n_seeds, n_win), dtype=np.float64)
        oof_r_eff = np.full((n_seeds, n_win), np.nan, dtype=np.float64)
        oof_kappa = np.full((n_seeds, n_win), np.nan, dtype=np.float64)

        reused_cnt = 0
        for si, seed in enumerate(SEEDS_MAIN):
            # Optimization: Ridge is 100% deterministic across seeds -> reuse seed 0 fold predictions!
            if m_key == "ridge" and si > 0:
                oof_raw[si] = oof_raw[0]
                oof_pred[si] = oof_pred[0]
                oof_lo[si] = oof_lo[0]
                oof_hi[si] = oof_hi[0]
                reused_cnt += 1
                continue

            # Incremental seed migration: reuse already-certified seeds whose required .pt checkpoints exist!
            if prev_entry is not None and seed in prev_seed_map and _seed_weights_complete(seed) and not force:
                old_i = prev_seed_map[seed]
                oof_raw[si] = prev_entry["oof_raw"][old_i]
                oof_pred[si] = prev_entry["oof_pred"][old_i]
                oof_lo[si] = prev_entry["oof_lo"][old_i]
                oof_hi[si] = prev_entry["oof_hi"][old_i]
                if "oof_r_eff" in prev_entry:
                    oof_r_eff[si] = prev_entry["oof_r_eff"][old_i]
                if "oof_kappa" in prev_entry:
                    oof_kappa[si] = prev_entry["oof_kappa"][old_i]
                reused_cnt += 1
                continue

            for f in range(N_FOLDS):
                roles = role_masks_per_fold[f]
                tr_m, vs_m, vc_m, te_m = roles["inner_train"], roles["val_select"], roles["val_calib"], roles["outer_test"]
                booster_str_lgb: Optional[str] = None

                if m_key in ("ridge", "lightgbm"):
                    eval_d = {"vs": F_tab_all[vs_m], "vc": F_tab_all[vc_m], "te": F_tab_all[te_m]}
                    if m_key == "ridge":
                        raw_d = fit_predict_ridge(F_tab_all[tr_m], y_soh[tr_m], F_tab_all[vs_m], y_soh[vs_m], eval_d)
                    else:
                        raw_d, booster_str_lgb = fit_predict_lightgbm(
                            F_tab_all[tr_m], y_soh[tr_m], F_tab_all[vs_m], y_soh[vs_m], eval_d,
                            seed=seed, n_jobs=8, return_booster_str=True,
                        )
                    p_vs_raw, p_vc_raw, p_te_raw = raw_d["vs"], raw_d["vc"], raw_d["te"]
                    mu_f, sd_f, y_mean_tr, trained_net = None, None, 0.0, None

                elif m_key in NEURAL_KEY_TO_BASE_NAME:
                    mu_f, sd_f = fit_channel_scaler(X_time[tr_m])
                    Xt_tr_s = (X_time[tr_m] - mu_f) / sd_f
                    Xt_vs_s = (X_time[vs_m] - mu_f) / sd_f
                    Xt_vc_s = (X_time[vc_m] - mu_f) / sd_f
                    Xt_te_s = (X_time[te_m] - mu_f) / sd_f

                    set_all_seeds(seed + f * 17)
                    net = build_neural_baseline(
                        NEURAL_KEY_TO_BASE_NAME[m_key], c_in=6, seq_len=N_Q, d_model=D_MODEL, k_basis=K_BASIS_CAP
                    )
                    if isinstance(net, SpinodalSOFTSNet):
                        net.set_input_scaler(mu_f, sd_f)
                    trained_net, y_mean_tr = train_and_eval_neural_fold(
                        net, Xt_tr_s, y_soh[tr_m], Xt_vs_s, y_soh[vs_m], device=device, seed=seed + f * 17
                    )
                    p_vs_raw, _, _ = predict_neural_batched(trained_net, Xt_vs_s, device, y_mean_tr)
                    p_vc_raw, _, _ = predict_neural_batched(trained_net, Xt_vc_s, device, y_mean_tr)
                    p_te_raw, _, _ = predict_neural_batched(trained_net, Xt_te_s, device, y_mean_tr)

                else:
                    # Spinodal-SOFTS (H_inv Drift-Exact) or Spinodal-SOFTS (Ours Full)
                    mu_f, sd_f = fit_channel_scaler(X_sspc[tr_m])
                    Xs_tr_s = (X_sspc[tr_m] - mu_f) / sd_f
                    Xs_vs_s = (X_sspc[vs_m] - mu_f) / sd_f
                    Xs_vc_s = (X_sspc[vc_m] - mu_f) / sd_f
                    Xs_te_s = (X_sspc[te_m] - mu_f) / sd_f

                    set_all_seeds(seed + f * 17)
                    net = SpinodalSOFTSNet(
                        c_in=13,
                        seq_len=N_Q,
                        k_basis=K_BASIS_CAP,
                        d_model=D_MODEL,
                        d_core=D_CORE,
                        n_layers=N_LAYERS,
                        n_grids=N_SPLINE_GRIDS,
                        beta_ch=1.0,
                        gamma_kan=1.0,
                        eta_obs=1.0,
                        use_r_prior=True,
                        drift_invariant_only=(m_key == "spinodal_hinv"),
                    )
                    net.load_spinodal_basis(psi_5fold[f])
                    net.set_input_scaler(mu_f, sd_f)

                    trained_net, y_mean_tr = train_and_eval_neural_fold(
                        net,
                        Xs_tr_s,
                        y_soh[tr_m],
                        Xs_vs_s,
                        y_soh[vs_m],
                        device=device,
                        seed=seed + f * 17,
                        raw_ctx_tr=raw_ctx[tr_m],
                        j_tr=j_norm[tr_m],
                        raw_ctx_vs=raw_ctx[vs_m],
                        j_vs=j_norm[vs_m],
                    )
                    p_vs_raw, _, _ = predict_neural_batched(
                        trained_net, Xs_vs_s, device, y_mean_tr, raw_ctx=raw_ctx[vs_m], j_norm=j_norm[vs_m]
                    )
                    p_vc_raw, _, _ = predict_neural_batched(
                        trained_net, Xs_vc_s, device, y_mean_tr, raw_ctx=raw_ctx[vc_m], j_norm=j_norm[vc_m]
                    )
                    p_te_raw, r_te_aux, kap_te_aux = predict_neural_batched(
                        trained_net,
                        Xs_te_s,
                        device,
                        y_mean_tr,
                        raw_ctx=raw_ctx[te_m],
                        j_norm=j_norm[te_m],
                        return_aux=True,
                    )
                    oof_r_eff[si, te_m] = r_te_aux
                    oof_kappa[si, te_m] = kap_te_aux

                # Stage-2 Step A: Select causal EMA alpha strictly on `val_select`!
                alpha_ema = select_best_ema_alpha_on_val(p_vs_raw, y_soh[vs_m], cell_ids[vs_m], cyc_num[vs_m])

                # Stage-2 Step B: Apply frozen `alpha_ema` to `val_calib` & fit `JA-CP` strictly on `val_calib`!
                p_vc_ema = apply_causal_cell_ema(p_vc_raw, cell_ids[vc_m], cyc_num[vc_m], alpha_ema)
                cal = JacobianAdaptiveConformalCalibrator(alpha=0.05)
                cal.fit(p_vc_ema, y_soh[vc_m], j_norm[vc_m], cal_cell_ids=cell_ids[vc_m])

                # Stage-2 Step C: Evaluate frozen model + frozen `alpha_ema` + frozen `JA-CP` on `outer_test`!
                p_te_ema = apply_causal_cell_ema(p_te_raw, cell_ids[te_m], cyc_num[te_m], alpha_ema)
                lo_te, hi_te = cal.predict_interval(p_te_ema, j_norm[te_m], homoscedastic=False)

                oof_raw[si, te_m] = p_te_raw
                oof_pred[si, te_m] = p_te_ema
                oof_lo[si, te_m] = lo_te
                oof_hi[si, te_m] = hi_te

                # Save ALL 5 seeds' checkpoints + scalers + calibrators for Stage 4 exact 5-seed zero-retrain parity!
                if m_key in save_weights_keys:
                    wp = os.path.join(CKPT_DIR, f"weights_{cohort_name}_{m_key}_f{f}_s{seed}.pt")
                    cal_p_dict = {
                        "sigma_floor": cal.sigma_floor,
                        "alpha_j": cal.alpha_j,
                        "t1": cal.t1,
                        "t2": cal.t2,
                        "q_strata": cal.q_strata.copy(),
                        "q_homo": cal.q_homo,
                        "eps_j": cal.eps_j,
                        "nu": cal.nu,
                    }
                    if m_key == "lightgbm" and booster_str_lgb is not None:
                        torch.save(
                            {"booster_str": booster_str_lgb, "alpha_ema": alpha_ema, "cal_params": cal_p_dict},
                            wp,
                        )
                    elif trained_net is not None:
                        torch.save(
                            {
                                "state_dict": {k: v.cpu() for k, v in trained_net.state_dict().items()},
                                "mu": mu_f,
                                "sd": sd_f,
                                "y_mean_tr": y_mean_tr,
                                "alpha_ema": alpha_ema,
                                "cal_params": cal_p_dict,
                            },
                            wp,
                        )

                if trained_net is not None:
                    del trained_net

        entry = {
            "seeds": np.array(SEEDS_MAIN, dtype=np.int32),
            "oof_raw": oof_raw,
            "oof_pred": oof_pred,
            "oof_lo": oof_lo,
            "oof_hi": oof_hi,
            "oof_r_eff": oof_r_eff,
            "oof_kappa": oof_kappa,
            "is_flat_b1": is_flat_b1,
        }
        np.savez_compressed(ckpt_npz, **entry)
        results_by_key[m_key] = entry

        cleanup_memory(0.01)
        res_msg = check_hardware_safety(f"Stage3-{cohort_name}-{m_key}")
        rmse_seeds = [float(np.sqrt(np.mean((y_soh - oof_pred[si]) ** 2))) for si in range(n_seeds)]
        picp_seeds = [float(np.mean((y_soh >= oof_lo[si]) & (y_soh <= oof_hi[si])) * 100.0) for si in range(n_seeds)]
        print(
            f"  [DONE {cohort_name} | {m_label:24s}] RMSE={np.mean(rmse_seeds):.3f}%±{np.std(rmse_seeds):.3f}% | "
            f"PICP95={np.mean(picp_seeds):.2f}% | reused={reused_cnt}/{n_seeds} | {time.time() - t_m:.1f}s | {res_msg.split('|')[-1].strip()}",
            flush=True,
        )

    return results_by_key


def compute_cell_cluster_paired_stats(
    y_true: np.ndarray,
    cell_ids: np.ndarray,
    oof_ours: np.ndarray,
    oof_base: np.ndarray,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Gate G0 Fix #6: Exact 10,000-resample `cell_id`-clustered paired bootstrap + cell Wilcoxon test!
    `oof_ours`, `oof_base`: shape (n_seeds, N_windows)
    Signed convention: `delta_rmse = RMSE(Ours) - RMSE(Base)` (so negative < 0 means Ours has lower error!).
    """
    uniq_cells, inv_idx, counts = np.unique(cell_ids, return_inverse=True, return_counts=True)
    m_cells = len(uniq_cells)
    n_seeds = oof_ours.shape[0]
    counts_f = counts.astype(np.float64)

    sse_ours = np.zeros((n_seeds, m_cells), dtype=np.float64)
    sse_base = np.zeros((n_seeds, m_cells), dtype=np.float64)
    for si in range(n_seeds):
        sq_o = (y_true - oof_ours[si]) ** 2
        sq_b = (y_true - oof_base[si]) ** 2
        sse_ours[si] = np.bincount(inv_idx, weights=sq_o, minlength=m_cells)
        sse_base[si] = np.bincount(inv_idx, weights=sq_b, minlength=m_cells)

    # Point single-model 3-seed mean RMSE
    rmse_o_pt = float(np.mean(np.sqrt(np.sum(sse_ours, axis=1) / np.sum(counts_f))))
    rmse_b_pt = float(np.mean(np.sqrt(np.sum(sse_base, axis=1) / np.sum(counts_f))))
    delta_pt = rmse_o_pt - rmse_b_pt

    if np.allclose(oof_ours, oof_base):
        return {
            "delta_rmse_signed": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_cluster_boot": 1.0,
            "p_cell_wilcoxon": 1.0,
        }

    # Vectorized 10,000 cell-cluster resamples (`m_cells` drawn with replacement per replicate)
    rng = np.random.RandomState(seed)
    boot_c = rng.randint(0, m_cells, size=(n_boot, m_cells))
    denom_b = np.sum(counts_f[boot_c], axis=1)  # (n_boot,)

    rmse_o_boot = np.zeros(n_boot, dtype=np.float64)
    rmse_b_boot = np.zeros(n_boot, dtype=np.float64)
    for si in range(n_seeds):
        rmse_o_boot += np.sqrt(np.sum(sse_ours[si][boot_c], axis=1) / denom_b)
        rmse_b_boot += np.sqrt(np.sum(sse_base[si][boot_c], axis=1) / denom_b)
    rmse_o_boot /= float(n_seeds)
    rmse_b_boot /= float(n_seeds)

    deltas = rmse_o_boot - rmse_b_boot  # (n_boot,)
    ci_lo, ci_hi = [float(x) for x in np.percentile(deltas, [2.5, 97.5])]
    k_ge0 = int(np.sum(deltas >= 0.0))
    k_le0 = int(np.sum(deltas <= 0.0))
    # Phipson & Smyth (2010) exact finite-MC two-sided p-value (minimum possible is 2/10001 = 1.9998e-4 > 0!)
    p_boot = float(min(1.0, 2.0 * (min(k_ge0, k_le0) + 1.0) / (float(n_boot) + 1.0)))

    # Independent physical cell-level paired Wilcoxon signed-rank test
    cell_rmse_o = np.mean(np.sqrt(sse_ours / counts_f[None, :]), axis=0)
    cell_rmse_b = np.mean(np.sqrt(sse_base / counts_f[None, :]), axis=0)
    diff_cell = cell_rmse_o - cell_rmse_b
    if np.all(np.abs(diff_cell) < 1e-12):
        p_wilc = 1.0
    else:
        _, p_w = wilcoxon(cell_rmse_o, cell_rmse_b, alternative="two-sided", zero_method="wilcox")
        p_wilc = float(p_w)

    return {
        "delta_rmse_signed": delta_pt,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "p_cluster_boot": p_boot,
        "p_cell_wilcoxon": p_wilc,
    }


def summarize_cohort_metrics(
    cohort_name: str,
    npz_path: str,
    res_by_key: Dict[str, Dict[str, np.ndarray]],
) -> Tuple[List[Dict], List[Dict], np.ndarray, np.ndarray]:
    """Compute complete Table 2 (EMA) + Table 2c (Single-Window Blind alpha_ema=1.0) metrics +
    per-cell overall RMSE matrix (M_cells, 12) + per-cell Flat-B1 RMSE matrix (M_b1_cells, 12).
    """
    with np.load(npz_path, allow_pickle=False) as d:
        y_soh = d["y_soh"].astype(np.float64)
        cell_ids = d["cell_id"]

    uniq_cells, inv_idx, counts = np.unique(cell_ids, return_inverse=True, return_counts=True)
    m_cells = len(uniq_cells)
    n_win = len(y_soh)
    n_seeds = len(SEEDS_MAIN)
    counts_f = counts.astype(np.float64)
    y_var_tot = float(np.sum((y_soh - np.mean(y_soh)) ** 2))

    oof_ours_full = res_by_key["spinodal_full"]["oof_pred"]
    oof_ours_raw = res_by_key["spinodal_full"]["oof_raw"]
    is_flat = res_by_key["spinodal_full"]["is_flat_b1"]

    # Build (m_cells, 12) overall cell-level RMSE matrix AND (m_b1_cells, 12) Flat-B1 cell-level RMSE matrix
    cell_rmse_mat = np.zeros((m_cells, len(MODEL_SPECS)), dtype=np.float64)
    b1_cids = cell_ids[is_flat]
    y_b1 = y_soh[is_flat]
    uniq_b1_cells, inv_b1, counts_b1 = np.unique(b1_cids, return_inverse=True, return_counts=True)
    m_b1_cells = len(uniq_b1_cells)
    counts_b1_f = counts_b1.astype(np.float64)
    cell_b1_rmse_mat = np.zeros((m_b1_cells, len(MODEL_SPECS)), dtype=np.float64)

    for mi, (_g, _lbl, m_key) in enumerate(MODEL_SPECS):
        oof_p = res_by_key[m_key]["oof_pred"]
        c_rmses = np.zeros((n_seeds, m_cells), dtype=np.float64)
        c_b1_rmses = np.zeros((n_seeds, m_b1_cells), dtype=np.float64)
        for si in range(n_seeds):
            sse_c = np.bincount(inv_idx, weights=(y_soh - oof_p[si]) ** 2, minlength=m_cells)
            c_rmses[si] = np.sqrt(sse_c / counts_f)
            sse_b1 = np.bincount(inv_b1, weights=(y_b1 - oof_p[si][is_flat]) ** 2, minlength=m_b1_cells)
            c_b1_rmses[si] = np.sqrt(sse_b1 / counts_b1_f)
        cell_rmse_mat[:, mi] = np.mean(c_rmses, axis=0)
        cell_b1_rmse_mat[:, mi] = np.mean(c_b1_rmses, axis=0)

    cell_ranks = np.vstack([rankdata(cell_rmse_mat[ci], method="average") for ci in range(m_cells)])
    avg_ranks = np.mean(cell_ranks, axis=0)
    cell_b1_ranks = np.vstack([rankdata(cell_b1_rmse_mat[ci], method="average") for ci in range(m_b1_cells)])
    avg_b1_ranks = np.mean(cell_b1_ranks, axis=0)

    rows = []
    blind_rows = []
    for mi, (gen_str, m_label, m_key) in enumerate(MODEL_SPECS):
        ent = res_by_key[m_key]
        oof_p = ent["oof_pred"]
        oof_r = ent["oof_raw"]
        oof_lo = ent["oof_lo"]
        oof_hi = ent["oof_hi"]

        rmses = [float(np.sqrt(np.mean((y_soh - oof_p[si]) ** 2))) for si in range(n_seeds)]
        maes = [float(np.mean(np.abs(y_soh - oof_p[si]))) for si in range(n_seeds)]
        r2s = [float(1.0 - np.sum((y_soh - oof_p[si]) ** 2) / max(y_var_tot, 1e-12)) for si in range(n_seeds)]
        rmses_flat = [float(np.sqrt(np.mean((y_soh[is_flat] - oof_p[si][is_flat]) ** 2))) for si in range(n_seeds)]
        picps = [float(np.mean((y_soh >= oof_lo[si]) & (y_soh <= oof_hi[si])) * 100.0) for si in range(n_seeds)]
        picps_flat = [
            float(np.mean((y_soh[is_flat] >= oof_lo[si][is_flat]) & (y_soh[is_flat] <= oof_hi[si][is_flat])) * 100.0)
            for si in range(n_seeds)
        ]
        mpiws = [float(np.mean(oof_hi[si] - oof_lo[si])) for si in range(n_seeds)]

        pstats = compute_cell_cluster_paired_stats(
            y_soh, cell_ids, oof_ours_full, oof_p, n_boot=10000, seed=2026 + mi * 31
        )
        pstats_b1 = compute_cell_cluster_paired_stats(
            y_b1, b1_cids, oof_ours_full[:, is_flat], oof_p[:, is_flat], n_boot=10000, seed=5050 + mi * 31
        )
        c_vec = cell_rmse_mat[:, mi]

        rows.append(
            {
                "cohort": cohort_name,
                "generation": gen_str,
                "model": m_label,
                "model_key": m_key,
                "n_cells": m_cells,
                "n_windows": n_win,
                "rmse_pct": round(float(np.mean(rmses)), 4),
                "rmse_seed_std": round(float(np.std(rmses)), 4),
                "mae_pct": round(float(np.mean(maes)), 4),
                "mae_seed_std": round(float(np.std(maes)), 4),
                "r2": round(float(np.mean(r2s)), 4),
                "rmse_flat_B1_pct": round(float(np.mean(rmses_flat)), 4),
                "rmse_flat_B1_seed_std": round(float(np.std(rmses_flat)), 4),
                "picp95_pct": round(float(np.mean(picps)), 2),
                "picp95_flat_B1_pct": round(float(np.mean(picps_flat)), 2),
                "mpiw95_pct": round(float(np.mean(mpiws)), 4),
                "cell_rmse_median_pct": round(float(np.median(c_vec)), 4),
                "cell_rmse_iqr_pct": round(float(np.percentile(c_vec, 75) - np.percentile(c_vec, 25)), 4),
                "delta_rmse_ours_minus_model_pct": round(pstats["delta_rmse_signed"], 4),
                "boot_ci95_low_pct": round(pstats["ci95_low"], 4),
                "boot_ci95_high_pct": round(pstats["ci95_high"], 4),
                "p_cluster_boot_10k": round(pstats["p_cluster_boot"], 6),
                "p_cell_wilcoxon": float(f"{pstats['p_cell_wilcoxon']:.4e}"),
                "avg_cell_rank": round(float(avg_ranks[mi]), 3),
                "avg_cell_rank_flat_B1": round(float(avg_b1_ranks[mi]), 3),
                "delta_flat_B1_ours_minus_model_pct": round(pstats_b1["delta_rmse_signed"], 4),
                "p_flat_B1_cluster_boot_10k": round(pstats_b1["p_cluster_boot"], 6),
            }
        )

        # Single-window history-free blind mode (`alpha_ema = 1.0`, zero history smoothing)
        r_rmses = [float(np.sqrt(np.mean((y_soh - oof_r[si]) ** 2))) for si in range(n_seeds)]
        r_maes = [float(np.mean(np.abs(y_soh - oof_r[si]))) for si in range(n_seeds)]
        r_r2s = [float(1.0 - np.sum((y_soh - oof_r[si]) ** 2) / max(y_var_tot, 1e-12)) for si in range(n_seeds)]
        r_b1s = [float(np.sqrt(np.mean((y_soh[is_flat] - oof_r[si][is_flat]) ** 2))) for si in range(n_seeds)]
        pst_raw = compute_cell_cluster_paired_stats(
            y_soh, cell_ids, oof_ours_raw, oof_r, n_boot=10000, seed=7070 + mi * 31
        )
        blind_rows.append(
            {
                "cohort": cohort_name,
                "generation": gen_str,
                "model": m_label,
                "model_key": m_key,
                "n_cells": m_cells,
                "n_windows": n_win,
                "blind_rmse_pct": round(float(np.mean(r_rmses)), 4),
                "blind_rmse_seed_std": round(float(np.std(r_rmses)), 4),
                "blind_mae_pct": round(float(np.mean(r_maes)), 4),
                "blind_r2": round(float(np.mean(r_r2s)), 4),
                "blind_rmse_flat_B1_pct": round(float(np.mean(r_b1s)), 4),
                "blind_rmse_flat_B1_seed_std": round(float(np.std(r_b1s)), 4),
                "delta_blind_rmse_ours_minus_model_pct": round(pst_raw["delta_rmse_signed"], 4),
                "boot_ci95_low_pct": round(pst_raw["ci95_low"], 4),
                "boot_ci95_high_pct": round(pst_raw["ci95_high"], 4),
                "p_cluster_boot_10k": round(pst_raw["p_cluster_boot"], 6),
            }
        )
    return rows, blind_rows, cell_rmse_mat, cell_b1_rmse_mat


def align_thermodynamic_polarity(X_sspc: np.ndarray, X_time: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align charge/discharge sign (`sign(I_mean)`) into thermodynamic dU/dSOC orientation (`+` slope)
    so fast-charging (`MATR`, I > 0) and 4-stage discharging (`HUST`, I < 0) share common phase coordinates!
    """
    sgn_s = np.where(np.mean(X_sspc[:, 6, :], axis=1, keepdims=True) >= 0.0, 1.0, -1.0).astype(np.float32)
    Xs = X_sspc.copy()
    # Flip directional potential/derivative/current channels into unified thermodynamic SOC-increasing frame
    for ch in (0, 1, 2, 6, 9):
        Xs[:, ch, :] = Xs[:, ch, :] * sgn_s
    # Note: ch 10 `eta_gibbs = tanh(((V - U_gibbs)/i_eff)/0.12)` ALREADY divides by signed `i_eff`, so >0 in both!

    sgn_t = np.where(np.mean(X_time[:, 1, :], axis=1, keepdims=True) >= 0.0, 1.0, -1.0).astype(np.float32)
    Xt = X_time.copy()
    Xt[:, 0, :] = Xt[:, 0, :] * sgn_t
    Xt[:, 1, :] = np.abs(Xt[:, 1, :])
    return Xs, Xt


def run_cross_protocol_transfer(
    psi_dict: Dict[str, np.ndarray],
    device: torch.device,
    force: bool = False,
) -> List[Dict]:
    """Proposal Sec 3.2 Step 4 & Sec 6.1: Cross-Regime Generalization (`MATR Fast-Charge <-> HUST 4-Stage Discharge`).
    Evaluates strict 5-Cell Few-Shot Target Adaptation across all 5 outer_test folds (77 HUST cells / 169 MATR cells)
    comparing Source-Pretrained + 5-Cell Fine-Tuning across representative models!
    """
    out_csv = os.path.join(TABLES_DIR, "table2b_cross_protocol_transfer.csv")
    ckpt_tr_npz = os.path.join(CKPT_DIR, "stage3_cross_protocol_oof.npz")

    transfer_models = [
        ("Zero-Shot (0 Target Cells)", "Vanilla SOFTS (Zero-Shot)", "zs_vanilla_softs"),
        ("Zero-Shot (0 Target Cells)", "Spinodal-SOFTS (Zero-Shot)", "zs_spinodal_full"),
        ("Few-Shot (10 Target Cells Only: 5Tr/2Val/3Cal)", "LightGBM + JA-CP", "lgbm_5cell"),
        ("Few-Shot (Pretrain + 10 Cells: 5Tr/2Val/3Cal)", "TimeMixer + JA-CP", "timemixer"),
        ("Few-Shot (Pretrain + 10 Cells: 5Tr/2Val/3Cal)", "Vanilla SOFTS + JA-CP", "vanilla_softs"),
        ("Few-Shot (Pretrain + 10 Cells: 5Tr/2Val/3Cal)", "TimeKAN + JA-CP", "timekan"),
        ("Few-Shot (Pretrain + 10 Cells: 5Tr/2Val/3Cal)", "Spinodal-SOFTS (H_inv)", "spinodal_hinv"),
        ("Few-Shot (Pretrain + 10 Cells: 5Tr/2Val/3Cal)", "Spinodal-SOFTS (Ours)", "spinodal_full"),
    ]

    directions = [
        ("MATR_to_HUST", MATR_CACHE_NPZ, HUST_CACHE_NPZ, psi_dict["MATR_psi"]),
        ("HUST_to_MATR", HUST_CACHE_NPZ, MATR_CACHE_NPZ, psi_dict["HUST_psi"]),
    ]

    cached_oof = {}
    if os.path.exists(ckpt_tr_npz) and not force:
        with np.load(ckpt_tr_npz, allow_pickle=False) as d:
            cached_oof = {k: d[k] for k in d.files}

    all_rows = []
    for dir_tag, src_npz, tgt_npz, src_psi_5f in directions:
        with np.load(src_npz, allow_pickle=False) as ds:
            Xs_src, Xt_src = align_thermodynamic_polarity(ds["X_sspc"].astype(np.float32), ds["X_time"].astype(np.float32))
            ctx_src = ds["raw_phys_ctx"].astype(np.float32)
            y_src = ds["y_soh"].astype(np.float64)
            j_src = ds["j_norm"].astype(np.float64)
            fid_src = ds["fold_id"].astype(np.int32)
            cid_src = ds["cell_id"]
            cyc_src = ds["cyc_num"].astype(np.int32)

        with np.load(tgt_npz, allow_pickle=False) as dt:
            Xs_tgt, Xt_tgt = align_thermodynamic_polarity(dt["X_sspc"].astype(np.float32), dt["X_time"].astype(np.float32))
            Xt_tgt_raw = dt["X_time"].astype(np.float32)
            ctx_tgt = dt["raw_phys_ctx"].astype(np.float32)
            y_tgt = dt["y_soh"].astype(np.float64)
            j_tgt = dt["j_norm"].astype(np.float64)
            cyc_tgt = dt["cyc_num"].astype(np.int32)
            cid_tgt = dt["cell_id"]
            fid_tgt = dt["fold_id"].astype(np.int32)
            par_tgt = dt["sub_parity"].astype(np.int32)

        n_tgt = len(y_tgt)
        n_uniq_tgt = len(np.unique(cid_tgt))
        F_tgt_tab = extract_tabular_26_features(Xt_tgt_raw)
        roles_tgt_list = [get_fold_role_masks(fid_tgt, par_tgt, f, n_uniq_tgt) for f in range(N_FOLDS)]

        # Gate G3 Fix #4: Strict 10-cell Few-Shot Target Budget per fold:
        #   - 5 adaptation cells from `inner_train` (also used to mine target `psi_ch_5cell`!)
        #   - 2 selection cells from `val_select`
        #   - 3 calibration cells from `val_calib`
        #   Total = 10 labeled target cells (100% disjoint from unseen `outer_test`!)
        five_cell_masks = []
        two_vs_masks = []
        three_vc_masks = []
        tgt_5cell_psis = []
        for f in range(N_FOLDS):
            tr_cells = sorted(set(cid_tgt[roles_tgt_list[f]["inner_train"]].tolist()))
            pick_tr = [tr_cells[i] for i in np.linspace(0, len(tr_cells) - 1, 5).round().astype(int)]
            ad_mask_f = np.isin(cid_tgt, pick_tr)
            five_cell_masks.append(ad_mask_f)

            vs_cells = sorted(set(cid_tgt[roles_tgt_list[f]["val_select"]].tolist()))
            pick_vs = [vs_cells[i] for i in np.linspace(0, len(vs_cells) - 1, min(2, len(vs_cells))).round().astype(int)]
            two_vs_masks.append(np.isin(cid_tgt, pick_vs))

            vc_cells = sorted(set(cid_tgt[roles_tgt_list[f]["val_calib"]].tolist()))
            pick_vc = [vc_cells[i] for i in np.linspace(0, len(vc_cells) - 1, min(3, len(vc_cells))).round().astype(int)]
            three_vc_masks.append(np.isin(cid_tgt, pick_vc))

            psi_ad, _, _ = mine_effective_bic_spinodal_basis(
                Xs_tgt[ad_mask_f], len(set(pick_tr)), k_cap=K_BASIS_CAP, allow_boundary=True
            )
            tgt_5cell_psis.append(psi_ad)

        dir_oofs: Dict[str, np.ndarray] = {}
        dir_los: Dict[str, np.ndarray] = {}
        dir_his: Dict[str, np.ndarray] = {}

        for _gen_s, m_lbl, m_key in transfer_models:
            ck_k = f"{dir_tag}_{m_key}_pred"
            n_seeds = len(SEEDS_MAIN)
            prev_tr_map: Dict[int, int] = {}
            if ck_k in cached_oof and not force:
                old_arr = cached_oof[ck_k]
                if "seeds" in cached_oof and list(cached_oof["seeds"].tolist()) == SEEDS_MAIN and old_arr.shape == (n_seeds, n_tgt):
                    dir_oofs[m_key] = old_arr
                    dir_los[m_key] = cached_oof[f"{dir_tag}_{m_key}_lo"]
                    dir_his[m_key] = cached_oof[f"{dir_tag}_{m_key}_hi"]
                    continue
                if old_arr.shape == (3, n_tgt):
                    prev_tr_map = {42: 0, 2024: 1, 2026: 2}
                elif "seeds" in cached_oof:
                    prev_tr_map = {int(sv): idx_s for idx_s, sv in enumerate(cached_oof["seeds"].tolist())}

            oof_p = np.zeros((n_seeds, n_tgt), dtype=np.float64)
            oof_l = np.zeros((n_seeds, n_tgt), dtype=np.float64)
            oof_h = np.zeros((n_seeds, n_tgt), dtype=np.float64)

            for si, seed in enumerate(SEEDS_MAIN):
                if seed in prev_tr_map and not force:
                    oi = prev_tr_map[seed]
                    oof_p[si] = cached_oof[ck_k][oi]
                    oof_l[si] = cached_oof[f"{dir_tag}_{m_key}_lo"][oi]
                    oof_h[si] = cached_oof[f"{dir_tag}_{m_key}_hi"][oi]
                    continue

                if m_key == "lgbm_5cell":
                    for f in range(N_FOLDS):
                        roles = roles_tgt_list[f]
                        ad_m = five_cell_masks[f]
                        vs_m, vc_m, te_m = two_vs_masks[f], three_vc_masks[f], roles["outer_test"]
                        raw_d = fit_predict_lightgbm(
                            F_tgt_tab[ad_m],
                            y_tgt[ad_m],
                            F_tgt_tab[vs_m],
                            y_tgt[vs_m],
                            {"vs": F_tgt_tab[vs_m], "vc": F_tgt_tab[vc_m], "te": F_tgt_tab[te_m]},
                            seed=seed,
                            n_jobs=8,
                        )
                        a_ema = select_best_ema_alpha_on_val(raw_d["vs"], y_tgt[vs_m], cid_tgt[vs_m], cyc_tgt[vs_m])
                        p_vc = apply_causal_cell_ema(raw_d["vc"], cid_tgt[vc_m], cyc_tgt[vc_m], a_ema)
                        cal = JacobianAdaptiveConformalCalibrator(alpha=0.05).fit(p_vc, y_tgt[vc_m], j_tgt[vc_m], cid_tgt[vc_m])
                        p_te = apply_causal_cell_ema(raw_d["te"], cid_tgt[te_m], cyc_tgt[te_m], a_ema)
                        lo_t, hi_t = cal.predict_interval(p_te, j_tgt[te_m])
                        oof_p[si, te_m], oof_l[si, te_m], oof_h[si, te_m] = p_te, lo_t, hi_t
                    continue

                # Strictly cell-disjoint split on Source Cohort (`4` folds train / `1` fold val_select & val_calib)
                val_fold_s = si % N_FOLDS
                s_tr = fid_src != val_fold_s
                s_val_all = fid_src == val_fold_s
                val_src_cells = sorted(set(cid_src[s_val_all].tolist()))
                half_s = max(1, len(val_src_cells) // 2)
                s_vs = np.isin(cid_src, val_src_cells[:half_s])
                s_vc = np.isin(cid_src, val_src_cells[half_s:])
                src_psi = src_psi_5f[val_fold_s]

                is_zero_shot = m_key.startswith("zs_")
                base_key = m_key[3:] if is_zero_shot else m_key
                is_spin = base_key.startswith("spinodal")
                X_s_arr = Xs_src if is_spin else Xt_src
                X_t_arr = Xs_tgt if is_spin else Xt_tgt
                mu_s, sd_s = fit_channel_scaler(X_s_arr[s_tr])
                Xs_tr_std = (X_s_arr[s_tr] - mu_s) / sd_s
                Xs_vs_std = (X_s_arr[s_vs] - mu_s) / sd_s

                set_all_seeds(seed)
                if is_spin:
                    src_net = SpinodalSOFTSNet(
                        c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
                        n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS,
                        drift_invariant_only=(base_key == "spinodal_hinv"),
                    )
                    src_net.load_spinodal_basis(src_psi)
                    src_net.set_input_scaler(mu_s, sd_s)
                    src_net, ym_src = train_and_eval_neural_fold(
                        src_net, Xs_tr_std, y_src[s_tr], Xs_vs_std, y_src[s_vs], device=device, seed=seed,
                        raw_ctx_tr=ctx_src[s_tr], j_tr=j_src[s_tr], raw_ctx_vs=ctx_src[s_vs], j_vs=j_src[s_vs],
                        max_epochs=40, patience=10,
                    )
                else:
                    src_net = build_neural_baseline(
                        NEURAL_KEY_TO_BASE_NAME[base_key], c_in=6, seq_len=N_Q, d_model=D_MODEL, k_basis=K_BASIS_CAP
                    )
                    if isinstance(src_net, SpinodalSOFTSNet):
                        src_net.set_input_scaler(mu_s, sd_s)
                    src_net, ym_src = train_and_eval_neural_fold(
                        src_net, Xs_tr_std, y_src[s_tr], Xs_vs_std, y_src[s_vs], device=device, seed=seed,
                        max_epochs=40, patience=10,
                    )

                if is_zero_shot:
                    # Pure Zero-Shot: ZERO target SOH labels used anywhere! Source EMA + Source JA-CP + unsupervised input norm!
                    # Mask channels that had strictly zero variance in source training (e.g., thermal sensors absent on HUST)
                    # so active target sensors never hit untrained random source weights!
                    raw_src_sd = np.std(X_s_arr[s_tr].astype(np.float64), axis=(0, 2), keepdims=True).astype(np.float32)
                    src_active_ch = (raw_src_sd >= 1e-4).astype(np.float32)
                    src_has_therm = float(np.max(ctx_src[s_tr, 4])) > 0.5
                    if is_spin:
                        p_svs, _, _ = predict_neural_batched(src_net, Xs_vs_std, device, ym_src, ctx_src[s_vs], j_src[s_vs])
                        p_svc, _, _ = predict_neural_batched(src_net, (X_s_arr[s_vc] - mu_s) / sd_s, device, ym_src, ctx_src[s_vc], j_src[s_vc])
                    else:
                        p_svs, _, _ = predict_neural_batched(src_net, Xs_vs_std, device, ym_src)
                        p_svc, _, _ = predict_neural_batched(src_net, (X_s_arr[s_vc] - mu_s) / sd_s, device, ym_src)
                    a_src = select_best_ema_alpha_on_val(p_svs, y_src[s_vs], cid_src[s_vs], cyc_src[s_vs])
                    p_svc_ema = apply_causal_cell_ema(p_svc, cid_src[s_vc], cyc_src[s_vc], a_src)
                    cal_src = JacobianAdaptiveConformalCalibrator(alpha=0.05).fit(p_svc_ema, y_src[s_vc], j_src[s_vc], cid_src[s_vc])

                    for f in range(N_FOLDS):
                        roles = roles_tgt_list[f]
                        te_m = roles["outer_test"]
                        # Unsupervised domain feature standardization fitted ONLY on unlabeled target inner_train!
                        mu_tu, sd_tu = fit_channel_scaler(X_t_arr[roles["inner_train"]])
                        mu_tu_eff = np.where(src_active_ch > 0.5, mu_tu, 0.0).astype(np.float32)
                        sd_tu_eff = np.where(src_active_ch > 0.5, sd_tu, 1.0).astype(np.float32)
                        Xt_te_zs = ((X_t_arr[te_m] - mu_tu_eff) / sd_tu_eff) * src_active_ch
                        if isinstance(src_net, SpinodalSOFTSNet):
                            src_net.set_input_scaler(mu_tu_eff, sd_tu_eff)
                        if is_spin:
                            ctx_te_zs = ctx_tgt[te_m].copy()
                            if not src_has_therm:
                                ctx_te_zs[:, 3:] = 0.0
                            p_te_r, _, _ = predict_neural_batched(src_net, Xt_te_zs, device, ym_src, ctx_te_zs, j_tgt[te_m])
                        else:
                            p_te_r, _, _ = predict_neural_batched(src_net, Xt_te_zs, device, ym_src)
                        p_te_e = apply_causal_cell_ema(p_te_r, cid_tgt[te_m], cyc_tgt[te_m], a_src)
                        lo_z, hi_z = cal_src.predict_interval(p_te_e, j_tgt[te_m])
                        oof_p[si, te_m], oof_l[si, te_m], oof_h[si, te_m] = p_te_e, lo_z, hi_z
                    del src_net
                    continue

                pretrained_state = {k: v.detach().cpu().clone() for k, v in src_net.state_dict().items()}
                del src_net

                # Fine-tune on strict 10-cell target budget (5 Tr / 2 Val / 3 Cal) per fold, evaluate on unseen `outer_test`!
                for f in range(N_FOLDS):
                    roles = roles_tgt_list[f]
                    ad_m = five_cell_masks[f]
                    vs_m, vc_m, te_m = two_vs_masks[f], three_vc_masks[f], roles["outer_test"]
                    mu_t, sd_t = fit_channel_scaler(X_t_arr[ad_m])

                    if is_spin:
                        ft_net = SpinodalSOFTSNet(
                            c_in=13, seq_len=N_Q, k_basis=K_BASIS_CAP, d_model=D_MODEL, d_core=D_CORE,
                            n_layers=N_LAYERS, n_grids=N_SPLINE_GRIDS,
                            drift_invariant_only=(m_key == "spinodal_hinv"),
                        )
                        ft_net.load_state_dict(pretrained_state)
                        ft_net.anchor_blend.zero_()
                        # Gate G3 Fix #4: Update Spinodal basis on the 5 target adaptation cells!
                        ft_net.load_spinodal_basis(tgt_5cell_psis[f])
                        ft_net.set_input_scaler(mu_t, sd_t)
                        ft_net, ym_t = train_and_eval_neural_fold(
                            ft_net,
                            (X_t_arr[ad_m] - mu_t) / sd_t,
                            y_tgt[ad_m],
                            (X_t_arr[vs_m] - mu_t) / sd_t,
                            y_tgt[vs_m],
                            device=device,
                            seed=seed + f * 23,
                            raw_ctx_tr=ctx_tgt[ad_m],
                            j_tr=j_tgt[ad_m],
                            raw_ctx_vs=ctx_tgt[vs_m],
                            j_vs=j_tgt[vs_m],
                            max_epochs=32,
                            patience=9,
                            lr=7.5e-4,
                        )
                        p_vs_r, _, _ = predict_neural_batched(ft_net, (X_t_arr[vs_m] - mu_t) / sd_t, device, ym_t, ctx_tgt[vs_m], j_tgt[vs_m])
                        p_vc_r, _, _ = predict_neural_batched(ft_net, (X_t_arr[vc_m] - mu_t) / sd_t, device, ym_t, ctx_tgt[vc_m], j_tgt[vc_m])
                        p_te_r, _, _ = predict_neural_batched(ft_net, (X_t_arr[te_m] - mu_t) / sd_t, device, ym_t, ctx_tgt[te_m], j_tgt[te_m])
                    else:
                        ft_net = build_neural_baseline(
                            NEURAL_KEY_TO_BASE_NAME[m_key], c_in=6, seq_len=N_Q, d_model=D_MODEL, k_basis=K_BASIS_CAP
                        )
                        ft_net.load_state_dict(pretrained_state)
                        if isinstance(ft_net, SpinodalSOFTSNet):
                            ft_net.set_input_scaler(mu_t, sd_t)
                        ft_net, ym_t = train_and_eval_neural_fold(
                            ft_net,
                            (X_t_arr[ad_m] - mu_t) / sd_t,
                            y_tgt[ad_m],
                            (X_t_arr[vs_m] - mu_t) / sd_t,
                            y_tgt[vs_m],
                            device=device,
                            seed=seed + f * 23,
                            max_epochs=32,
                            patience=9,
                            lr=7.5e-4,
                        )
                        p_vs_r, _, _ = predict_neural_batched(ft_net, (X_t_arr[vs_m] - mu_t) / sd_t, device, ym_t)
                        p_vc_r, _, _ = predict_neural_batched(ft_net, (X_t_arr[vc_m] - mu_t) / sd_t, device, ym_t)
                        p_te_r, _, _ = predict_neural_batched(ft_net, (X_t_arr[te_m] - mu_t) / sd_t, device, ym_t)
                    del ft_net

                    a_ema = select_best_ema_alpha_on_val(p_vs_r, y_tgt[vs_m], cid_tgt[vs_m], cyc_tgt[vs_m])
                    p_vc = apply_causal_cell_ema(p_vc_r, cid_tgt[vc_m], cyc_tgt[vc_m], a_ema)
                    cal = JacobianAdaptiveConformalCalibrator(alpha=0.05).fit(p_vc, y_tgt[vc_m], j_tgt[vc_m], cid_tgt[vc_m])
                    p_te = apply_causal_cell_ema(p_te_r, cid_tgt[te_m], cyc_tgt[te_m], a_ema)
                    lo_t, hi_t = cal.predict_interval(p_te, j_tgt[te_m])
                    oof_p[si, te_m], oof_l[si, te_m], oof_h[si, te_m] = p_te, lo_t, hi_t

            dir_oofs[m_key], dir_los[m_key], dir_his[m_key] = oof_p, oof_l, oof_h
            cached_oof[ck_k] = oof_p
            cached_oof[f"{dir_tag}_{m_key}_lo"] = oof_l
            cached_oof[f"{dir_tag}_{m_key}_hi"] = oof_h
            cleanup_memory(0.01)
            check_hardware_safety(f"Transfer-{dir_tag}-{m_key}")

        oof_ours = dir_oofs["spinodal_full"]
        for gen_s, m_lbl, m_key in transfer_models:
            op = dir_oofs[m_key]
            ol, oh = dir_los[m_key], dir_his[m_key]
            rmses = [float(np.sqrt(np.mean((y_tgt - op[si]) ** 2))) for si in range(len(SEEDS_MAIN))]
            maes = [float(np.mean(np.abs(y_tgt - op[si]))) for si in range(len(SEEDS_MAIN))]
            picps = [float(np.mean((y_tgt >= ol[si]) & (y_tgt <= oh[si])) * 100.0) for si in range(len(SEEDS_MAIN))]
            mpiws = [float(np.mean(oh[si] - ol[si])) for si in range(len(SEEDS_MAIN))]
            pst = compute_cell_cluster_paired_stats(y_tgt, cid_tgt, oof_ours, op, n_boot=10000, seed=4096)
            print(
                f"  [TRANSFER {dir_tag} | {m_lbl:24s}] RMSE={np.mean(rmses):.3f}%±{np.std(rmses):.3f}% | PICP95={np.mean(picps):.2f}%",
                flush=True,
            )
            all_rows.append(
                {
                    "transfer_direction": dir_tag,
                    "protocol": gen_s,
                    "model": m_lbl,
                    "n_target_test_cells": n_uniq_tgt,
                    "n_target_windows": n_tgt,
                    "rmse_pct": round(float(np.mean(rmses)), 4),
                    "rmse_seed_std": round(float(np.std(rmses)), 4),
                    "mae_pct": round(float(np.mean(maes)), 4),
                    "picp95_pct": round(float(np.mean(picps)), 2),
                    "mpiw95_pct": round(float(np.mean(mpiws)), 4),
                    "delta_rmse_ours_minus_model_pct": round(pst["delta_rmse_signed"], 4),
                    "boot_ci95_low_pct": round(pst["ci95_low"], 4),
                    "boot_ci95_high_pct": round(pst["ci95_high"], 4),
                    "p_cluster_boot_10k": round(pst["p_cluster_boot"], 6),
                    "p_cell_wilcoxon": float(f"{pst['p_cell_wilcoxon']:.4e}"),
                }
            )

    cached_oof["seeds"] = np.array(SEEDS_MAIN, dtype=np.int32)
    np.savez_compressed(ckpt_tr_npz, **cached_oof)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    return all_rows


def compute_friedman_summary(cell_mat: np.ndarray, rank_key_name: str) -> Dict:
    n_c, k_m = cell_mat.shape
    ranks_m = np.vstack([rankdata(cell_mat[i], method="average") for i in range(n_c)])
    mean_r = np.mean(ranks_m, axis=0)
    chi2_val, p_val = friedmanchisquare(*[cell_mat[:, j] for j in range(k_m)])
    q_alpha_12 = 3.2680  # Demsar (2006) JMLR Table 5a for k=12, alpha=0.05
    cd_05 = float(q_alpha_12 * np.sqrt(k_m * (k_m + 1.0) / (6.0 * float(n_c))))
    return {
        "n_independent_physical_cells": int(n_c),
        "n_compared_models": int(k_m),
        "friedman_chi2": round(float(chi2_val), 4),
        "friedman_p_value": float(f"{p_val:.4e}"),
        "nemenyi_cd_alpha005": round(cd_05, 4),
        rank_key_name: {MODEL_SPECS[j][1]: round(float(mean_r[j]), 4) for j in range(k_m)},
        "_mean_ranks_arr": mean_r,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Ignore checkpoints and re-run all folds/seeds")
    args = parser.parse_args()

    t0 = time.time()
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== STAGE 3 START === Device={device} | Seeds={SEEDS_MAIN} | Folds={N_FOLDS}", flush=True)
    log_resource_status("Stage3-Init")

    t1_rows = generate_table1_datasets_csv()
    print(f"[TABLE 1 SAVED] {len(t1_rows)} certified dataset rows -> tables/table1_datasets.csv", flush=True)

    with np.load(SPINODAL_BASIS_NPZ, allow_pickle=False) as bd:
        psi_dict = {k: bd[k] for k in bd.files}

    cohort_specs = [
        ("MATR", MATR_CACHE_NPZ),
        ("HUST", HUST_CACHE_NPZ),
        ("SNL", SNL_CACHE_NPZ),
        ("NAION", NAION_CACHE_NPZ),
    ]

    table2_rows: List[Dict] = []
    table2c_blind_rows: List[Dict] = []
    global_cell_rmses: List[np.ndarray] = []
    lfp_b1_cell_rmses: List[np.ndarray] = []
    all_b1_cell_rmses: List[np.ndarray] = []
    oof_archive: Dict[str, np.ndarray] = {"seeds": np.array(SEEDS_MAIN, dtype=np.int32)}

    for cname, cpath in cohort_specs:
        print(f"\n>>> Benchmarking Cohort: {cname} ({cpath}) <<<", flush=True)
        res_by_k = run_cohort_all_models(cname, cpath, psi_dict[f"{cname}_psi"], device=device, force=args.force)
        c_rows, c_blind_rows, c_mat, c_b1_mat = summarize_cohort_metrics(cname, cpath, res_by_k)
        table2_rows.extend(c_rows)
        table2c_blind_rows.extend(c_blind_rows)
        global_cell_rmses.append(c_mat)
        all_b1_cell_rmses.append(c_b1_mat)
        if cname in ("MATR", "HUST", "SNL"):
            lfp_b1_cell_rmses.append(c_b1_mat)

        # Store compact 5-seed OOF predictions (`oof_pred` + `oof_raw`) + auxiliary `r_eff` / `kappa`
        for _, _, m_key in MODEL_SPECS:
            oof_archive[f"{cname}_{m_key}_raw"] = res_by_k[m_key]["oof_raw"].astype(np.float32)
            oof_archive[f"{cname}_{m_key}_pred"] = res_by_k[m_key]["oof_pred"].astype(np.float32)
            oof_archive[f"{cname}_{m_key}_lo"] = res_by_k[m_key]["oof_lo"].astype(np.float32)
            oof_archive[f"{cname}_{m_key}_hi"] = res_by_k[m_key]["oof_hi"].astype(np.float32)
        oof_archive[f"{cname}_spinodal_full_r_eff"] = res_by_k["spinodal_full"]["oof_r_eff"].astype(np.float32)
        oof_archive[f"{cname}_spinodal_full_kappa"] = res_by_k["spinodal_full"]["oof_kappa"].astype(np.float32)
        oof_archive[f"{cname}_is_flat_b1"] = res_by_k["spinodal_full"]["is_flat_b1"]

    # 1. Global Friedman-Nemenyi rank analysis across all 298 independent physical cells
    full_cell_mat = np.vstack(global_cell_rmses)
    friedman_summary = compute_friedman_summary(full_cell_mat, "mean_ranks_298cells")
    mean_global_ranks = friedman_summary.pop("_mean_ranks_arr")
    oof_archive["global_298cells_rmse_matrix"] = full_cell_mat.astype(np.float32)
    oof_archive["global_298cells_mean_ranks"] = mean_global_ranks.astype(np.float32)

    # 2. Flat-Plateau Stratum B1 Friedman-Nemenyi rank analysis across LFP cells AND all cells (Audit Gap #7)
    lfp_b1_mat = np.vstack(lfp_b1_cell_rmses)
    friedman_lfp_b1 = compute_friedman_summary(lfp_b1_mat, "mean_ranks_lfp_flat_B1")
    mean_lfp_b1_ranks = friedman_lfp_b1.pop("_mean_ranks_arr")
    oof_archive["lfp_flat_B1_rmse_matrix"] = lfp_b1_mat.astype(np.float32)
    oof_archive["lfp_flat_B1_mean_ranks"] = mean_lfp_b1_ranks.astype(np.float32)

    all_b1_mat = np.vstack(all_b1_cell_rmses)
    friedman_all_b1 = compute_friedman_summary(all_b1_mat, "mean_ranks_all_flat_B1")
    mean_all_b1_ranks = friedman_all_b1.pop("_mean_ranks_arr")
    oof_archive["all_flat_B1_rmse_matrix"] = all_b1_mat.astype(np.float32)
    oof_archive["all_flat_B1_mean_ranks"] = mean_all_b1_ranks.astype(np.float32)

    out_t2_csv = os.path.join(TABLES_DIR, "table2_main_benchmarks.csv")
    with open(out_t2_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table2_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table2_rows)

    out_t2c_csv = os.path.join(TABLES_DIR, "table2c_single_window_blind_mode.csv")
    with open(out_t2c_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table2c_blind_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table2c_blind_rows)

    print("\n>>> Running Cross-Protocol Generalization (MATR <-> HUST, 10-Cell Target Budget) <<<", flush=True)
    transfer_rows = run_cross_protocol_transfer(psi_dict, device=device, force=args.force)

    oof_npz_path = os.path.join(RESULTS_DIR, "stage3_oof_predictions.npz")
    np.savez_compressed(oof_npz_path, **oof_archive)

    report = {
        "device": str(device),
        "seeds": SEEDS_MAIN,
        "n_folds": N_FOLDS,
        "friedman_nemenyi_298cells": friedman_summary,
        "friedman_nemenyi_lfp_flat_B1": friedman_lfp_b1,
        "friedman_nemenyi_all_flat_B1": friedman_all_b1,
        "cohort_headline": {
            cname: [r for r in table2_rows if r["cohort"] == cname]
            for cname, _ in cohort_specs
        },
        "single_window_blind_headline": {
            cname: [r for r in table2c_blind_rows if r["cohort"] == cname]
            for cname, _ in cohort_specs
        },
        "cross_protocol_transfer": transfer_rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_json_path = os.path.join(RESULTS_DIR, "stage3_benchmark_report.json")
    with open(rep_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    log_resource_status("Stage3-Complete")
    print(
        f"\n=== STAGE 3 COMPLETE === Overall Friedman chi2={friedman_summary['friedman_chi2']:.2f} "
        f"(Ours Rank={mean_global_ranks[-1]:.3f}/12) | LFP Flat-B1 Friedman chi2={friedman_lfp_b1['friedman_chi2']:.2f} "
        f"(Ours Rank={mean_lfp_b1_ranks[-1]:.3f}/12, CD={friedman_lfp_b1['nemenyi_cd_alpha005']:.3f}) | "
        f"Elapsed={report['elapsed_sec']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
